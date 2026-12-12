"""Validate the handed-off adapter or continue its focused GRPO training."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from reward import arithmetic_reward, parse_answer


def build_prompt(profile, expression):
    question = profile["question"].format
    messages = [{"role": "system", "content": profile["system"]}]
    for example, answer in profile["examples"]:
        messages.append({"role": "user", "content": question(expression=example)})
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": question(expression=expression)})
    return messages


def load_model(adapter, trainable):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        from baseline import load_base
        base, tokenizer, _ = load_base()
    elif torch.backends.mps.is_available():
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32, attn_implementation="eager"
        ).to("mps")
    else:
        raise RuntimeError("This run requires Apple MPS or a CUDA GPU.")
    return PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable), tokenizer


def validate(args, profile):
    import torch

    model, tokenizer = load_model(args.adapter, trainable=False)
    model.eval()
    model.config.use_cache = True
    with (ROOT / "validation.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    correct = target_correct = target_total = 0
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            prompts = [tokenizer.apply_chat_template(
                build_prompt(profile, row["expression"]), tokenize=False, add_generation_prompt=True
            ) for row in batch]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                               return_tensors="pt").to(model.device)
            output = model.generate(**inputs, do_sample=False, max_new_tokens=128,
                                    pad_token_id=tokenizer.pad_token_id, use_cache=True)
            responses = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                               skip_special_tokens=True)
            for row, response in zip(batch, responses, strict=True):
                hit = parse_answer(response) == int(row["answer"])
                correct += hit
                if re.fullmatch(r"\d{2} \* \d{2} - \d+", row["expression"]):
                    target_total += 1
                    target_correct += hit
    print(f"Validation: {correct}/{len(rows)} ({correct/len(rows):.2%})")
    print(f"Two-digit products minus an integer: {target_correct}/{target_total}")


def train(args, profile):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.output}")
    set_seed(args.seed)
    model, tokenizer = load_model(args.adapter, trainable=True)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if trainable != 540672:
        raise ValueError(f"Expected the rank-8 handoff adapter, got {trainable} trainable parameters.")

    examples = {expr for expr, _ in profile["examples"]}
    with (ROOT / "train.csv").open(newline="") as stream:
        dataset = Dataset.from_list([
            {"prompt": build_prompt(profile, row["expression"]), "answer": int(row["answer"])}
            for row in csv.DictReader(stream)
            if re.fullmatch(r"\d+\s*\*\s*\d+\s*-\s*\d+", row["expression"].strip())
            and row["expression"] not in examples
        ])
    print(f"Eligible training rows: {len(dataset)}. Trainable parameters: {trainable}.")
    cuda = model.device.type == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
    config = GRPOConfig(
        output_dir=str(args.output), max_steps=args.steps, seed=args.seed,
        per_device_train_batch_size=2, gradient_accumulation_steps=4, num_generations=4,
        num_iterations=1, max_prompt_length=None, max_completion_length=128,
        learning_rate=2e-5, temperature=0.9, top_p=1.0, top_k=None, beta=0.02,
        loss_type="grpo", fp16=cuda and not bf16, bf16=bf16, dataloader_pin_memory=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False, logging_steps=5, save_strategy="no", report_to="none",
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(model=model, args=config, processing_class=tokenizer,
                          reward_funcs=arithmetic_reward, train_dataset=dataset)
    trainer.train()
    trainer.save_model(str(args.output / "adapter"))
    (args.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    validation = modes.add_parser("validate")
    training = modes.add_parser("train")
    for mode in (validation, training):
        mode.add_argument("--adapter", type=Path, default=HERE / "adapter")
        mode.add_argument("--prompt", type=Path, default=HERE / "prompt.json")
    training.add_argument("--steps", type=int, default=24)
    training.add_argument("--seed", type=int, default=44)
    training.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = json.loads(args.prompt.read_text())
    if args.mode == "validate":
        validate(args, profile)
    else:
        train(args, profile)

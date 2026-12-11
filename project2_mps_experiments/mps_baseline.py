"""Apple MPS LoRA and GRPO training with deterministic inference."""

import argparse
import csv
import json
import sys
from pathlib import Path

from mps_memory import MPSMemory
from reward import messages, parse_answer

# The MPS notebooks launch this script from inside the experiment directory.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from grpo_experiment import (
    CAP,
    MODEL,
    check_prediction_paths,
    check_trainable_parameters,
    lora_config,
    plot_rewards,
    prepare_run,
    report_accuracy,
    save_training_config,
)


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("Choose an MPS-enabled Apple Silicon Python kernel.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, attn_implementation="eager"
    ).to("mps")
    return model, tokenizer


def train(args):
    import torch
    from datasets import Dataset
    from peft import get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    from reward import arithmetic_reward

    prepare_run(args, "mps")
    resume = args.resume_from_checkpoint
    set_seed(args.seed)
    model, tokenizer = load_base()

    if args.init_adapter:
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file

        # Load the selected SFT adapter as the starting point of the GRPO experiment.
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        saved = load_file(str(args.init_adapter / "adapter_model.safetensors"))
        actual = get_peft_model_state_dict(model)
        if saved.keys() != actual.keys() or any(
            not torch.equal(actual[name].detach().cpu(), weights)
            for name, weights in saved.items()
        ):
            raise RuntimeError("Adapter weight verification failed.")
        print("Verified starting adapter:", args.init_adapter, flush=True)
    else:
        model = get_peft_model(model, lora_config(args.hybrid, args.rank))
    trainable_count = check_trainable_parameters(model, args.hybrid)

    # Keep the label available to the reward function. Only the prompt is shown to the model.
    with args.data.open(newline="") as source:
        rows = list(csv.DictReader(source))
    dataset = Dataset.from_list(
        [
            {"prompt": messages(row["expression"]), "answer": int(row["answer"])}
            for row in rows
        ]
    )

    # Eight completions per optimizer step form two groups of four.
    config = GRPOConfig(
        output_dir=str(args.output),
        max_steps=args.steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_prompt_length=128,
        max_completion_length=64,
        learning_rate=args.lr,
        temperature=0.9,
        top_p=1.0,
        top_k=None,
        beta=0.02,  # KL penalty against the reference policy.
        loss_type="grpo",
        num_iterations=1,
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_only_model=False,
        save_safetensors=True,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )
    if args.hybrid:
        save_training_config(args.output, model, config)
    trainer = GRPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        reward_funcs=arithmetic_reward,
        train_dataset=dataset,
    )
    assert trainer.accelerator.device.type == "mps", trainer.accelerator.device
    with MPSMemory() as memory:
        # Trainer restores the optimizer, scheduler, step counter, and accumulated logs.
        trainer.train(resume_from_checkpoint=str(resume) if resume is not None else None)
        assert trainer.state.global_step == args.steps
        adapter = args.output / "adapter"
        trainer.save_model(str(adapter))
        tokenizer.save_pretrained(str(adapter))

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {
        "trainable_parameters": trainable_count,
        **memory.stats,
        "gpu": "Apple GPU (MPS)",
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "steps": trainer.state.global_step,
        "seed": args.seed,
    }
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    if args.hybrid:
        plot_rewards(args.output, trainer.state.log_history)


def predict(args):
    import torch
    from peft import PeftModel

    hybrid = check_prediction_paths(args.adapter, args.output)
    model, tokenizer = load_base()
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.config.use_cache = True

    with args.data.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if args.limit:
        rows = rows[: args.limit]

    predictions = []
    traces = []
    with MPSMemory() as memory:
        for start in range(0, len(rows), args.batch):
            batch = rows[start : start + args.batch]
            prompts = [
                tokenizer.apply_chat_template(
                    messages(row["expression"]), tokenize=False, add_generation_prompt=True
                )
                for row in batch
            ]
            inputs = tokenizer(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("mps")
            with torch.inference_mode():
                token_ids = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )

            # generate() returns the padded prompts followed by the new tokens.
            completions = tokenizer.batch_decode(
                token_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            for row, completion in zip(batch, completions):
                prediction = parse_answer(completion)
                predictions.append({"id": row["id"], "answer": prediction})
                traces.append(
                    {"id": row["id"], "completion": completion, "prediction": prediction}
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".memory.json").write_text(json.dumps(memory.stats, indent=2))
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["id", "answer"])
        writer.writeheader()
        writer.writerows(predictions)
    args.output.with_suffix(".jsonl").write_text(
        "".join(json.dumps(trace) + "\n" for trace in traces)
    )

    report_accuracy(rows, predictions, args.output, hybrid)
    print(f"Saved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)

    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("train.csv"))
    training.add_argument("--output", type=Path)
    training.add_argument("--steps", type=int, default=150, help="Total optimizer steps.")
    adapter = training.add_mutually_exclusive_group()
    adapter.add_argument("--rank", type=int, help="Baseline query/value LoRA rank (default 8).")
    adapter.add_argument(
        "--hybrid", action="store_true", help="Rank-2 LoRA on attention and MLP projections."
    )
    training.add_argument("--lr", type=float, default=2e-5)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument(
        "--init-adapter", type=Path, help="Optional SFT adapter for the GRPO warm start."
    )
    training.add_argument(
        "--save-steps", type=int, default=25, help="Optimizer steps between checkpoints."
    )
    training.add_argument(
        "--resume-from-checkpoint", type=Path, help="Path to a complete checkpoint-N."
    )

    inference = commands.add_parser("predict")
    inference.add_argument("--data", type=Path, default=Path("validation.csv"))
    inference.add_argument("--adapter", type=Path)
    inference.add_argument("--output", type=Path, default=Path("predictions.csv"))
    inference.add_argument("--batch", type=int, default=2)
    inference.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()
    (train if args.mode == "train" else predict)(args)

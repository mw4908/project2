"""Apple MPS LoRA and GRPO training with deterministic inference."""

import argparse
import csv
import json
from pathlib import Path

from mps_memory import MPSMemory
from reward import messages, parse_answer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000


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
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    from reward import arithmetic_reward

    if args.save_steps < 1:
        raise ValueError("--save-steps must be a positive integer.")

    resume = args.resume_from_checkpoint
    if resume is None and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Choose an empty output folder; found existing files in {args.output}"
        )
    if resume is not None and not all(
        (resume / name).is_file()
        for name in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "trainer_state.json",
        )
    ):
        raise ValueError(f"Expected a complete Trainer checkpoint in {resume}")
    if resume is not None:
        state = json.loads((resume / "trainer_state.json").read_text())
        if state["global_step"] >= args.steps:
            raise ValueError(
                f"{resume} has already reached step {state['global_step']}. "
                "Set a larger --steps value to continue training."
            )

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
        # Freeze the base weights and add trainable matrices to query/value projections.
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=args.rank,
                lora_alpha=2 * args.rank,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0,
                bias="none",
            ),
        )
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_count:,}")
    assert 0 < trainable_count <= CAP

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


def predict(args):
    import torch
    from peft import PeftModel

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

    # Validation has ground truth. Test rows go straight to the submission CSV.
    if rows and "answer" in rows[0]:
        for level in ("all", "easy", "medium", "hard"):
            pairs = [
                (row, prediction)
                for row, prediction in zip(rows, predictions)
                if level == "all" or row["difficulty"] == level
            ]
            if pairs:
                correct = sum(
                    int(row["answer"]) == prediction["answer"] for row, prediction in pairs
                )
                print(f"{level}: {correct / len(pairs):.2%} (n={len(pairs)})")
    print(f"Saved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)

    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("train.csv"))
    training.add_argument("--output", type=Path, default=Path("run"))
    training.add_argument("--steps", type=int, default=150, help="Total optimizer steps.")
    training.add_argument("--rank", type=int, default=8)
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

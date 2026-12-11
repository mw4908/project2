"""LoRA setup and experiment records shared by the CUDA and MPS scripts."""

import json
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000
HYBRID_TARGETS = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]
HYBRID_PARAMETERS = 964_608


def lora_config(hybrid, rank=None):
    """Use rank 2 to fit attention and all three MLP projections under the cap."""
    from peft import LoraConfig

    if hybrid:
        rank = 2
    elif rank is None:
        rank = 8
    return LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=2 * rank,
        # With no layer filter, PEFT adapts every matching projection in all 24 layers.
        target_modules=HYBRID_TARGETS if hybrid else ["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        use_rslora=False,
    )


def check_trainable_parameters(model, hybrid):
    """Count actual trainable tensors after PEFT has frozen the pretrained weights."""
    count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if hybrid and ".lora_A." not in name and ".lora_B." not in name:
            raise ValueError(f"Unexpected trainable parameter: {name}")
        # FP16 gradient scaling expects the trainable adapter weights in FP32.
        parameter.data = parameter.data.float()
        count += parameter.numel()

    print(f"Trainable parameters: {count:,}")
    if not 0 < count <= CAP:
        raise ValueError(f"Expected between 1 and {CAP:,} trainable parameters.")
    if hybrid and count != HYBRID_PARAMETERS:
        raise ValueError(
            f"Expected {HYBRID_PARAMETERS:,} hybrid LoRA parameters, got {count:,}."
        )
    return count


def prepare_run(args, device):
    """Protect existing results and check that the selected checkpoint can resume."""
    if args.save_steps < 1:
        raise ValueError("--save-steps must be a positive integer.")
    if args.output is None:
        args.output = Path(f"hybrid_{device}" if args.hybrid else "run")
    if args.hybrid:
        if getattr(args, "init_adapter", None):
            raise ValueError("--hybrid starts from the base model and excludes --init-adapter.")
        train_csv = Path(__file__).with_name("train.csv")
        if args.data.read_bytes() != train_csv.read_bytes():
            raise ValueError("Hybrid training requires the provided train.csv.")

    resume = args.resume_from_checkpoint
    if resume is None:
        pattern = "*" if args.hybrid or device == "mps" else "checkpoint-*"
        if any(args.output.glob(pattern)):
            raise FileExistsError(
                f"Choose an empty output folder or resume a checkpoint in {args.output}."
            )
        return

    required = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
    )
    if not all((resume / name).is_file() for name in required):
        raise ValueError(f"Expected a complete Trainer checkpoint in {resume}")
    step = json.loads((resume / "trainer_state.json").read_text())["global_step"]
    if step >= args.steps:
        raise ValueError(
            f"{resume} has already reached step {step}. Set a larger --steps value."
        )

    saved = json.loads((resume / "adapter_config.json").read_text())
    if args.hybrid != (set(saved["target_modules"]) == set(HYBRID_TARGETS)):
        raise ValueError("Checkpoint targets and --hybrid selection disagree.")
    if not args.hybrid:
        return

    expected = lora_config(hybrid=True)
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "use_rslora", "task_type"):
        if saved[key] != getattr(expected, key):
            raise ValueError(f"Incompatible hybrid checkpoint setting: {key}")

    # Rolling back within a run could overwrite later checkpoints or the final export.
    if resume.resolve().parent != args.output.resolve() and any(args.output.glob("*")):
        raise FileExistsError("Choose an empty output folder for a copied checkpoint.")
    for path in args.output.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdigit() and int(suffix) > step:
            raise FileExistsError(f"Choose a new output folder to preserve {path}.")
    for name in ("adapter", "history.json", "stats.json", "training_reward.png"):
        if (args.output / name).exists():
            raise FileExistsError(f"Choose a new output folder to preserve {args.output / name}.")


def save_training_config(output, model, config):
    """Record the actual adapter and Trainer settings before the first update."""
    adapter = model.peft_config["default"]
    settings = {
        "model": MODEL,
        "data": "train.csv",
        "lora": {
            "task_type": adapter.task_type,
            "r": adapter.r,
            "lora_alpha": adapter.lora_alpha,
            "target_modules": sorted(adapter.target_modules),
            "lora_dropout": adapter.lora_dropout,
            "bias": adapter.bias,
            "use_rslora": adapter.use_rslora,
        },
        "grpo": config.to_dict(),
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "training_config.json"
    if path.exists():
        original = json.loads(path.read_text())["grpo"]
        for key in ("seed", "learning_rate", "max_steps", "save_steps", "fp16", "bf16"):
            if original[key] != settings["grpo"][key]:
                raise ValueError(f"Resume with the original {key} setting in {path}.")
        return
    with path.open("x") as stream:
        json.dump(settings, stream, indent=2)


def plot_rewards(output, history):
    """Use logged group rewards, including the history restored by Trainer."""
    from matplotlib.figure import Figure

    points = [(row["step"], row["reward"]) for row in history if "reward" in row]
    if points:
        figure = Figure()
        axis = figure.subplots()
        axis.plot(*zip(*points), marker=".")
        axis.set(xlabel="Optimizer step", ylabel="Mean sampled reward")
        figure.savefig(output / "training_reward.png", dpi=200, bbox_inches="tight")


def check_prediction_paths(adapter, output):
    """Recognize a saved hybrid adapter automatically and protect earlier predictions."""
    if not adapter or not (adapter / "adapter_config.json").is_file():
        return False
    saved = json.loads((adapter / "adapter_config.json").read_text())
    if set(saved["target_modules"]) != set(HYBRID_TARGETS):
        return False
    for path in (
        output,
        output.with_suffix(".jsonl"),
        output.with_suffix(".metrics.json"),
        output.with_suffix(".memory.json"),
    ):
        if path.exists():
            raise FileExistsError(f"Choose a new prediction filename to preserve {path}.")
    return True


def report_accuracy(rows, predictions, output, hybrid):
    """Print labeled-split exact matches and retain the hybrid validation scores."""
    if not rows or "answer" not in rows[0]:
        return
    scores = {}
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
            accuracy = correct / len(pairs)
            print(f"{level}: {accuracy:.2%} (n={len(pairs)})")
            scores["overall" if level == "all" else level] = accuracy
    if hybrid:
        output.with_suffix(".metrics.json").write_text(json.dumps(scores, indent=2))

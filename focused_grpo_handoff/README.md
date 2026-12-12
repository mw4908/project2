# Focused GRPO handoff

Start with `adapter/` and `prompt.json`. This pair scored **279/300 (93.0%)** on the supplied validation set using Qwen2.5-0.5B-Instruct. The prompt contains eight fixed worked examples. Two demonstrate splitting the first factor into tens and ones on a single line.

## Reproduce the result

Run from the repository root with an Apple Silicon MPS or CUDA PyTorch environment. The reference run used Python 3.12, PyTorch 2.7.1, and the versions in the repository's requirements file. The first run needs access to the base Qwen model or its local Hugging Face cache.

```bash
python -m pip install -r requirements.txt
python focused_grpo_handoff/run.py validate
```

The validation command uses the repository's final-answer parser and one greedy completion per row, with batch size 8 and a limit of 128 new tokens. The reference scores below were measured on Apple MPS in FP32. CUDA uses the repository's GPU precision settings and can produce different predictions.

| Validation run | Two-digit `a * b - c` (50) | Other (250) | Total (300) |
|---|---:|---:|---:|
| Before the final 24 steps, same prompt | 25 | 250 | 275 |
| Standard reward, final 24 steps (included adapter) | 29 | 250 | 279 |
| Intermediate partial-product reward, matched 24 steps | 29 | 250 | 279 |
| Included adapter with separate-line multiplication examples | 24 | 248 | 272 |

The two reward variants solved the same 279 questions. The separate-line prompt fixed two answers and lost nine. All 21 misses for the included adapter are in `validation_misses.jsonl`, with the expression, expected answer, prediction, and generated work. In 19, the model used an incorrect product and then subtracted correctly. For a new experiment, track both the 29/50 targeted score and the 250/250 on the remaining problems.

## Continue training

To start a new 24-step GRPO run from the included weights and evaluate the new adapter, use a fresh output directory. This starts a fresh optimizer and scheduler.

```bash
python focused_grpo_handoff/run.py train --seed 45 --output ../focused_grpo_next
python focused_grpo_handoff/run.py validate --adapter ../focused_grpo_next/adapter
```

The included adapter has 540,672 trainable LoRA parameters (rank 8 on Q and V). Its starting point in Git is the SFT-warmed adapter after 150 GRPO steps at `project2_mps_experiments/sft_grpo_m4/adapter`. Two further runs of 24 updates each used the standard project reward. The first used seed 42 and `first_stage_prompt.json`. The second used seed 44 and `prompt.json`. Both drew from 298 eligible multiplication-and-subtraction training rows after excluding the prompt examples. Each update used two questions with four completions each, temperature 0.9, learning rate 2e-5, and KL coefficient 0.02. The final run took 483 seconds and peaked at 3.12 GiB of sampled live MPS tensor allocations. Its training log is in `training_history.json`.

These commands replay the two stages from the earlier checkpoint.

```bash
python focused_grpo_handoff/run.py train --seed 42 --adapter project2_mps_experiments/sft_grpo_m4/adapter --prompt focused_grpo_handoff/first_stage_prompt.json --output ../focused_stage1
python focused_grpo_handoff/run.py train --seed 44 --adapter ../focused_stage1/adapter --output ../focused_stage2
```

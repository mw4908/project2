# Deep Learning Project 2 — Fall 2026

## Colab
Open `baseline_fall26.ipynb` in Google Colab, select Runtime > Change runtime type > GPU, and run it from a checkout of this repository. The notebook can also use an uploaded student ZIP. Use the scripts from this branch for checkpoint support. The notebook installs the pinned libraries, runs each stage in a fresh subprocess, evaluates the base model and trained adapter, and creates `submission.csv` and a reproducibility archive. Use a CUDA-enabled PyTorch installation. The script automatically uses FP16 on V100/T4 and BF16 on A100.

## Local GPU / NYU HPC
Unzip the package and run in its directory, using a single CUDA GPU.

```bash
python -m pip install -r requirements.txt
python reward.py
python baseline.py predict --data validation.csv --output base_validation.csv
python baseline.py train --steps 5 --output smoke
python baseline.py train --steps 150 --output run
python baseline.py predict --adapter run/adapter --data validation.csv --output grpo_validation.csv
python baseline.py predict --adapter run/adapter --data test.csv --output submission.csv
```

The smoke run is optional. A fresh baseline starts from the original base model. The 150-step run uses eight completions per optimizer step (two groups of four), covering 300 training prompts. For evaluation and submission, the model uses a fixed prompt and parser, greedy decoding, and a maximum of 64 new tokens.

## Hybrid attention and MLP LoRA

Run the commands below from the **repository root** on a single GPU. Use a compatible PyTorch build (2.6 or newer for checkpoint recovery). Install the pinned training packages and Matplotlib for the reward plot.

```bash
python -m pip install -r requirements.txt matplotlib
python reward.py
```

The default baseline adapts the query and value projections with rank 8 and alpha 16. Passing `--hybrid` adapts those projections plus the MLP gate, up and down projections in every layer. Rank 2 and alpha 4 keep the standard LoRA scale at 2. Each projection adds `rank × (input width + output width)` weights. The five projections add 40,192 weights per layer, or **964,608** across 24 layers. Training checks the actual trainable parameter names and count before the first update.

Both runs start from frozen Qwen2.5-0.5B-Instruct and use the same prompt, reward, GRPO settings and greedy decoder. The experiment measures the combined effect of changing rank, alpha and target modules. To reproduce the baseline on the same device, omit `--hybrid` and choose a separate, empty output directory.

### NVIDIA CUDA

```bash
# Five-step smoke test
python baseline.py train --hybrid --steps 5 --output hybrid_cuda_smoke

# Fresh 150-step experiment
python baseline.py train --hybrid --steps 150 --output hybrid_cuda

# Validation and Kaggle predictions
python baseline.py predict --adapter hybrid_cuda/adapter --data validation.csv --output hybrid_cuda/validation.csv
python baseline.py predict --adapter hybrid_cuda/adapter --data test.csv --output hybrid_cuda/submission.csv
```

If training stopped after step 75, resume with the following command. Substitute the latest complete checkpoint for your run.

```bash
python baseline.py train --hybrid --steps 150 --output hybrid_cuda --resume-from-checkpoint hybrid_cuda/checkpoint-75
```

### Apple Silicon MPS

```bash
# Five-step smoke test
python project2_mps_experiments/mps_baseline.py train --hybrid --steps 5 --output hybrid_mps_smoke

# Fresh 150-step experiment
python project2_mps_experiments/mps_baseline.py train --hybrid --steps 150 --output hybrid_mps

# Validation and Kaggle predictions
python project2_mps_experiments/mps_baseline.py predict --adapter hybrid_mps/adapter --data validation.csv --output hybrid_mps/validation.csv
python project2_mps_experiments/mps_baseline.py predict --adapter hybrid_mps/adapter --data test.csv --output hybrid_mps/submission.csv
```

If training stopped after step 75, resume from the latest complete MPS checkpoint.

```bash
python project2_mps_experiments/mps_baseline.py train --hybrid --steps 150 --output hybrid_mps --resume-from-checkpoint hybrid_mps/checkpoint-75
```

### Hybrid run files

Use a fresh directory for each run. Keep the complete run directory on persistent storage. The smoke test and the 150-step experiment have independent learning-rate schedules. To resume an interrupted experiment, keep its original settings and total step target. If a later checkpoint was only partially written, resume the last complete checkpoint into a new, empty output directory to preserve both.

| Files | Contents |
| --- | --- |
| `training_config.json`, `checkpoint-N/` | LoRA and GRPO settings, plus full Trainer checkpoints every 25 steps and at the final step |
| `adapter/`, `history.json`, `training_reward.png` | Exported LoRA weights and tokenizer, accumulated training logs, and reward by optimizer step |
| `stats.json` | Trainable count, device, steps, seed, elapsed seconds and peak allocated memory. Timing and peak memory cover the latest invocation. |
| `validation.csv`, `validation.jsonl`, `validation.metrics.json` | Predictions, generated text, and exact-match accuracy overall and by difficulty |
| `submission.csv`, `submission.jsonl` | One `id,answer` row per test question and the corresponding completion trace |

Prediction reads the LoRA configuration from the adapter. Use a new output filename when repeating a hybrid evaluation. MPS also records prediction memory usage in `*.memory.json`.

## Resume training

GRPO saves a full `checkpoint-N` directory every 25 optimizer steps by default and at the final step. Use `--save-steps` to control the interval. The checkpoint contains the adapter, optimizer and scheduler state, and trainer state with the metrics logged so far. The finished run also exports `adapter/`, `history.json`, and `stats.json`.

To continue an interrupted run, add `--resume-from-checkpoint` with the path to the last complete checkpoint. Keep the original data, seed, model settings, and total step target. For example, if a 150-step run reached a checkpoint at step 75:

```bash
python baseline.py train --steps 150 --output run --resume-from-checkpoint run/checkpoint-75
```

Keep the entire checkpoint directory on persistent storage if the runtime can be reset. In Colab, set `RUN_DIR` to a directory on mounted storage before training and set `RESUME_FROM` to a saved checkpoint when restarting. Existing adapters and JSON histories support evaluation and analysis. Resuming the optimizer requires a full checkpoint and PyTorch 2.6 or newer with the pinned Transformers release.

## Apple Silicon experiments

Run the notebooks in `project2_mps_experiments/` from that directory using an MPS-enabled Python kernel. Notebook 01 measures the frozen model and runs a smoke test. Notebook 02 runs GRPO from the base model or a selected SFT adapter. Notebook 03 trains and evaluates the SFT-only warm start. For an interrupted MPS GRPO run, use the same resume flags with `mps_baseline.py` and repeat `--init-adapter` if the original run used it. The pinned Trainer omits the MPS device's random generator state, so post-resume completions can differ from an uninterrupted run. New SFT runs save a Trainer checkpoint at the end of each epoch.

## Data
- `train.csv`: 1,800 labeled rows (the only permitted training data)
- `validation.csv`: 300 labeled rows (evaluation / hyperparameter selection only)
- `test.csv`: 600 unlabeled rows
- `sample_submission.csv`: format only; sentinel `-999999` is an invalid answer

Upload only the generated `submission.csv` to Kaggle. Retain the adapter, inference code, and logs for reproducibility. Do not use any arithmetic solver to generate leaderboard predictions.

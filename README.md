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

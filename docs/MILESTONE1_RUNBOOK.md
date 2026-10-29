# Milestone 1 runbook (deadline 1 Nov): do these in order

Estimated GPU time on a free T4 is rough; check the first epoch and scale.

| # | Step | Command | Output to keep for the report |
|---|---|---|---|
| 0 | Sanity (2 min) | `python -m pytest -q` | all green |
| 1 | EDA | `python -m src.cli eda --config configs/eda.yaml` (~5 min) | `outputs/eda/*.png`, `findings.md`, `stats.json`, `typo_map.json` |
| 2 | **Read `findings.md` and `typo_map.json`** | open them | decide: are the auto-detected typos right? (edit the map or set `eda.fix_typos: false`) |
| 3 | Scratch baseline | `train ... cls_scratch.yaml` (~40-60 min, 80 epochs, early stop) | `outputs/runs/cls_scratch/` (curves, confusion matrix, metrics) |
| 4 | Transfer ResNet-50 | `train ... cls_transfer.yaml` (~25 min) | `outputs/runs/cls_transfer_resnet50/` |
| 5 | Control: ResNet-50 random init | `--set model.pretrained=false experiment=cls_resnet50_random_init` | same |
| 6 | Tuning: grid + random | `tune ... tune_cls.yaml --method both` (16 trials x 8 epochs, ~1.5-2 h) | `outputs/tuning/comparison/` (table + 3 figures) |
| 7 | Final tuned model | `train ... cls_transfer.yaml --set train.lr=<best> train.weight_decay=<best> model.dropout=<best> experiment=cls_transfer_tuned` | `outputs/runs/cls_transfer_tuned/` |
| 8 | Grad-CAM (scratch + best transfer) | `gradcam --checkpoint ...` | `outputs/runs/*/gradcam/test_correct.png`, `test_wrong.png` |
| 9 | Comparison | `compare --runs ... --out outputs/comparison` | `model_comparison.png/csv`, `curves_comparison.png` |
| 10 | W&B screenshots | open the project | runs table, one curves page, group of tuning trials |
| 11 | Package | commit `outputs/**/*.png *.json *.csv *.md`, push, zip, upload to the LMS | |

If time is very short: do steps 1, 3 (`train.epochs=30`), 4, 8, 9 first, then 6 with `tuning.budget_epochs=4`.

## What to write down while you run (for the report, honestly)
* Every run in `docs/EXPERIMENTS.md` (what changed, result, one line why).
* Anything that failed or surprised you in `docs/FAILURES.md`.
* Do not tune on the test split: choose with validation accuracy, report test once at the end.

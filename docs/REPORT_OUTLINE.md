# Report skeleton (PDF, LaTeX recommended): where the evidence for each section lives

| Report section | Evidence in this repo |
|---|---|
| 1 Introduction | brief + why CUB (all three tasks, <2 GB, captions + labels) |
| 2 Data (EDA, cleaning, augmentation) | `outputs/eda/` figures + `findings.md` + `stats.json`; augmentation rationale in `src/data/transforms.py` docstring |
| 3 Models | `src/models/` (Encoder interface, scratch CNN stage table, ResNet-50); draw one diagram per task |
| 4 Experiments | `docs/EXPERIMENTS.md`, `outputs/comparison/` |
| 5 Hyperparameter tuning | `outputs/tuning/comparison/` (grid vs random: best score, trials, time), `configs/tune_cls.yaml` search spaces |
| 6 Experiment tracking | W&B screenshots (runs table, curves, tuning group) + `outputs/runs/*/metrics.jsonl` exports |
| 7 Evaluation | `docs/metrics.md` (what each metric is) + `outputs/runs/*/test_metrics.json` interpretation |
| 8 Explainability | `outputs/runs/*/gradcam/` correct vs wrong; write what the heat-maps show (bird vs background, confusions) |
| 9 Benchmarking | M2: fair comparison table (same split, same metrics) |
| 10 Final selection | pick per task using VALIDATION results; justify |
| 11 Failures and limitations | `docs/FAILURES.md` |
| 12 Team contributions | git history per member (`git shortlog -sn`) + table |
| 13 References | He et al. (ResNet), Selvaraju et al. (Grad-CAM), Wah et al. (CUB-200-2011), Reed et al. (CUB captions), Zhang et al. (colorization), Xu et al. (Show, Attend and Tell), Loshchilov & Hutter (AdamW), Bergstra & Bengio (random search): verify each citation yourself |

Honesty rule from the brief: document what did not work too.

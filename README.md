# From Pixels to Language

CSE 485 / CSE 488 Deep Learning final project (Ain Shams University). One visual encoder, three tasks on
**CUB-200-2011**: (1) classification, (2) colorization, (3) captioning.

| Milestone | Tasks | Status |
|---|---|---|
| 1 (due 1 Nov) | EDA, classification, encoder training, tuning, Grad-CAM | done (scratch 49.6% / ResNet-50 82.4% test acc); open items in `docs/PHASE1_REVIEW.md` |
| 2 (due 18 Dec) | Colorization, captioning | code complete and tested on synthetic data, **needs real runs on a GPU** (`docs/MILESTONE2_RUNBOOK.md`) |

## 1. Setup

```bash
git clone <your-repo-url> && cd pixels-to-language
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
wandb login                                              # optional; or set tracking.backend: none
python -m pytest -q                                      # ~1-2 min, uses synthetic data, no download
```

Python 3.10+ and PyTorch 2.2+. A free Kaggle/Colab T4 GPU is enough (see `docs/KAGGLE.md`).
The dataset (~1.1 GB) is downloaded automatically from Hugging Face on first use:
`Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`.

## 2. Milestone 1: exact commands

```bash
# Task 1.1  EDA, cleaning, splits, augmentation figures  -> outputs/eda/, outputs/splits/
python -m src.cli eda --config configs/eda.yaml

# Task 1.2  train the from-scratch baseline                -> outputs/runs/cls_scratch/
python -m src.cli train --task classification --config configs/cls_scratch.yaml

# Task 1.2  transfer learning (ImageNet ResNet-50)         -> outputs/runs/cls_transfer_resnet50/
python -m src.cli train --task classification --config configs/cls_transfer.yaml

# Control: same ResNet-50 architecture, random init (isolates the effect of pretraining)
python -m src.cli train --task classification --config configs/cls_transfer.yaml \
    --set model.pretrained=false experiment=cls_resnet50_random_init

# Hyperparameter tuning: Grid Search + Random Search (+ comparison)  -> outputs/tuning/
python -m src.cli tune --task classification --config configs/tune_cls.yaml --method both
#   optional Bayesian search:  --method all

# Evaluation (full metric suite) and Grad-CAM (correct + wrong predictions)
python -m src.cli evaluate --task classification --checkpoint outputs/runs/cls_transfer_resnet50/best.pt --split test
python -m src.cli gradcam  --task classification --checkpoint outputs/runs/cls_transfer_resnet50/best.pt
python -m src.cli gradcam  --task classification --checkpoint outputs/runs/cls_scratch/best.pt

# Model comparison table + figures (scratch vs transfer vs control)
python -m src.cli compare --runs outputs/runs/cls_scratch outputs/runs/cls_transfer_resnet50 \
    outputs/runs/cls_resnet50_random_init --out outputs/comparison

# Inference on one image (top-5 species + Grad-CAM overlay)
python -m src.cli predict --task classification --checkpoint outputs/runs/cls_transfer_resnet50/best.pt \
    --image path/to/bird.jpg --gradcam
```

Any config value can be overridden from the command line: `--set train.lr=0.0005 data.batch_size=16`.

## 2b. Milestone 2: exact commands

Needs the Milestone 1 checkpoints at `outputs/runs/cls_transfer_resnet50/best.pt` and `outputs/runs/cls_scratch/best.pt`
(the encoder of Task 1.2 is the backbone of both tasks). Variants and ablations: `docs/MILESTONE2_RUNBOOK.md`.
On Colab, `notebooks/Milestone2_Colab.ipynb` runs all of it (plus the open Milestone 1 items) section by section.

```bash
# Task 2.1  colorization: U-Net on the Task 1.2 encoder, Lab colour space (predict ab from L)
python -m src.cli train    --task colorization --config configs/color_unet_transfer.yaml
python -m src.cli train    --task colorization --config configs/color_unet_scratch.yaml
python -m src.cli evaluate --task colorization --checkpoint outputs/runs/color_unet_transfer/best.pt --split test
python -m src.cli predict  --task colorization --checkpoint outputs/runs/color_unet_transfer/best.pt --image bird.jpg

# Task 2.2  captioning: FROZEN Task 1.2 encoder -> LSTM with attention | Transformer decoder
python -m src.cli train    --task caption --config configs/caption_lstm.yaml
python -m src.cli train    --task caption --config configs/caption_transformer.yaml
python -m src.cli evaluate --task caption --checkpoint outputs/runs/caption_lstm/best.pt --split test --beam-size 3
python -m src.cli predict  --task caption --checkpoint outputs/runs/caption_lstm/best.pt --image bird.jpg --out outputs/attention.png

# comparisons and benchmark
python -m src.cli compare  --task caption --runs outputs/runs/caption_lstm outputs/runs/caption_transformer --out outputs/comparison_caption
python -m src.cli benchmark --task caption --config configs/caption_lstm.yaml --model Salesforce/blip-image-captioning-base
```

## 3. Repository layout

```
configs/        YAML run settings (one file = one experiment)
notebooks/      experiments only; NOT part of the final code
src/
  data/         cub.py (loading, splits), captions.py (cleaning), transforms.py, eda.py, synthetic.py
                captioning.py, vocab.py (M2 captions), colorization.py, color.py (Lab conversion)
  models/       base.py (Encoder interface), registry.py, scratch_cnn.py, pretrained.py, classifier.py,
                loading.py (re-use a Task 1.2 checkpoint), unet.py (colorizer), captioner.py (LSTM/Transformer)
  training/     trainer.py, base_trainer.py (M2 template), tracking.py (W&B / MLflow / JSONL), tuning.py
  evaluation/   metrics.py, evaluate.py, colorization_metrics.py, caption_metrics.py, benchmark.py
  visualization/plots.py, gradcam.py, colorization.py, captioning.py (examples + attention maps)
  tasks/        classification.py, colorization.py, captioning.py (glue used by the CLI)
  cli.py        python -m src.cli <command>
tests/          pytest (unit + end-to-end smoke test on synthetic data)
docs/           metrics, runbook, report outline, experiment log, team workflow, plans
outputs/        figures, logs, small JSON summaries (checkpoints are NOT committed)
```

Design in one line: every model implements `Encoder` (`forward`, `forward_stages`, `gradcam_layer`) and is created
by name from the config through a registry, so swapping encoders, trackers or search strategies never touches the
training loop.

## 4. Reproducibility

* Seeds are fixed (`seed` in every config); the stratified train/val split is saved to `outputs/splits/`.
* The official CUB **test split is only used for final evaluation**, never for tuning or model selection.
* Every run writes `config.json`, `metrics.jsonl`, `history.json`, `summary.json` next to its checkpoint,
  and is also logged to Weights & Biases when enabled.

## 5. Verification status (read before trusting numbers)

* Verified here: `pytest` (31 tests) and every CLI command end to end on **synthetic** data with the CUB schema
  (`configs/smoke_synthetic.yaml`, `configs/smoke_m2_synthetic.yaml`, ~1 min on CPU). On synthetic data both caption
  decoders learn image-conditioned captions (BLEU-4 ~0.99) and the colorizer beats the gray baseline.
* NOT yet verified (needs internet + GPU, run it first on Kaggle/Colab): downloading the real
  `Multimodal-Fatima/CUB_*` datasets (column handling is written from the project brief), ImageNet weight download,
  mixed precision on CUDA, online W&B logging, and every accuracy number. Treat the first real EDA run as the check
  of the data assumptions.

## 6. Trained models

Google Drive link (checkpoints): **TODO: add before submission**

## 7. Results

Filled in after the real runs (see `outputs/comparison/model_comparison.csv`).

| Model | Test acc | Top-5 | Macro-F1 | Params (M) |
|---|---|---|---|---|
| Scratch CNN | TODO | TODO | TODO | TODO |
| ResNet-50 random init | TODO | TODO | TODO | TODO |
| ResNet-50 pretrained (tuned) | TODO | TODO | TODO | TODO |

| Colorization | PSNR | SSIM | MAE_ab | Colourfulness ratio |
|---|---|---|---|---|
| Gray baseline (a=b=0) | TODO | TODO | TODO | 0 |
| U-Net, scratch encoder | TODO | TODO | TODO | TODO |
| U-Net, ResNet-50 encoder | TODO | TODO | TODO | TODO |

| Captioning (test, beam 3) | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D |
|---|---|---|---|---|
| LSTM + attention | TODO | TODO | TODO | TODO |
| Transformer | TODO | TODO | TODO | TODO |
| BLIP base, zero-shot (benchmark) | TODO | TODO | TODO | TODO |

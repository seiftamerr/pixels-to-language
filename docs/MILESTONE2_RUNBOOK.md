# Milestone 2 runbook (Task 2.1 colorization, Task 2.2 captioning)

Prerequisite: the Milestone 1 checkpoints exist locally (they are not in git):
`outputs/runs/cls_transfer_resnet50/best.pt` and `outputs/runs/cls_scratch/best.pt`, plus the saved split
`outputs/splits/split_seed42_val0.15.json` (committed). Both M2 tasks re-use that split, so the encoder never
saw the validation images. On Colab: copy the two `best.pt` files from Drive into those paths first.

Quick dry run, no download, CPU (about 1 minute):
```bash
python -m src.cli train --task colorization --config configs/smoke_m2_synthetic.yaml
python -m src.cli train --task caption      --config configs/smoke_m2_synthetic.yaml
```

## Task 2.1 colorization (T4: roughly 2-3 min/epoch at 224 px)
```bash
# main model: U-Net on the fine-tuned ResNet-50 encoder from Task 1.2
python -m src.cli train --task colorization --config configs/color_unet_transfer.yaml
# baseline: U-Net on the from-scratch encoder from Task 1.2
python -m src.cli train --task colorization --config configs/color_unet_scratch.yaml
# ablations (each is one flag)
python -m src.cli train --task colorization --config configs/color_unet_transfer.yaml \
    --set model.freeze_encoder=true experiment=color_unet_transfer_frozen
python -m src.cli train --task colorization --config configs/color_unet_transfer.yaml \
    --set model.encoder_checkpoint=null model.encoder=resnet50 model.pretrained=true experiment=color_unet_imagenet
python -m src.cli train --task colorization --config configs/color_unet_transfer.yaml \
    --set train.loss=mse experiment=color_unet_transfer_mse

python -m src.cli compare --task colorization --out outputs/comparison_color --runs \
    outputs/runs/color_unet_transfer outputs/runs/color_unet_scratch outputs/runs/color_unet_transfer_frozen
python -m src.cli predict --task colorization --checkpoint outputs/runs/color_unet_transfer/best.pt --image bird.jpg
```
Each run writes `summary.json` (test metrics + the gray baseline), `test_examples.png` (gray | prediction | truth)
and `curves.png`.

## Task 2.2 captioning (frozen encoder; T4: roughly 1-2 min/epoch)
```bash
python -m src.cli train --task caption --config configs/caption_lstm.yaml          # Show, Attend and Tell
python -m src.cli train --task caption --config configs/caption_transformer.yaml   # Transformer decoder
# encoder ablation: same decoder on the from-scratch encoder
python -m src.cli train --task caption --config configs/caption_lstm.yaml \
    --set model.encoder_checkpoint=outputs/runs/cls_scratch/best.pt experiment=caption_lstm_scratch_enc
# decoding ablation: greedy vs beam on the same checkpoint
python -m src.cli evaluate --task caption --checkpoint outputs/runs/caption_lstm/best.pt --beam-size 1
python -m src.cli evaluate --task caption --checkpoint outputs/runs/caption_lstm/best.pt --beam-size 5

python -m src.cli compare --task caption --out outputs/comparison_caption --runs \
    outputs/runs/caption_lstm outputs/runs/caption_transformer outputs/runs/caption_lstm_scratch_enc
python -m src.cli predict --task caption --checkpoint outputs/runs/caption_lstm/best.pt --image bird.jpg \
    --out outputs/attention.png
```
Each run writes `test_captions.json` (every generated caption + references + per-image CIDEr), `test_worst.json`
(failure cases for the report), `test_examples.png`, `curves.png` and, for the LSTM, `attention_test.png`.

## Benchmarking
```bash
pip install transformers
python -m src.cli benchmark --task caption --config configs/caption_lstm.yaml \
    --model Salesforce/blip-image-captioning-base --out outputs/benchmark/blip_base
```
Zero-shot BLIP on the same test images, scored with the same cleaning and metrics. Colorization: the gray baseline
is in every summary; for an external model, run a public colorizer (e.g. Zhang et al. 2016) on the test images
and score its outputs with `src.evaluation.colorization_metrics`. Look up published CUB caption numbers yourself and
state their protocol (split, references, tokenisation) before comparing.

## Tracking
`tracking.backend: mlflow` (default in the M2 configs) logs to `./mlruns`; run `mlflow ui` and take the report
screenshots there. `wandb` and `none` also work; a local `metrics.jsonl` is always written.

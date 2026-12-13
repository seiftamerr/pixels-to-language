# Milestone 2 plan (deadline 18 Dec): how Milestone 1 plugs in

> Status: implemented on the `milestone2` branch. Commands and ablations: `docs/MILESTONE2_RUNBOOK.md`.
> Differences from this plan: the gray input is rendered from L back to RGB (no stem change), SSIM and a
> colourfulness ratio are reported, the caption vocabulary uses min_freq 5 with the typo map OFF, and METEOR is not used.

The Encoder interface already exposes what both tasks need:
`forward_stages(x)` -> 5 maps at strides 2/4/8/16/32 (U-Net skips), `forward_map(x)` -> last map, `forward(x)` -> vector.

## Task 2.1 Colorization
* **Data:** original RGB -> Lab (skimage or a torch implementation). Input = L channel, target = ab channels.
  The encoder expects 3 channels: feed L repeated 3 times (or change the stem; document the choice).
* **Model:** `UNetColorizer(encoder)` in `src/models/unet.py`: decoder with transposed conv/upsample + concat of
  `forward_stages` outputs; output 2 channels (ab) with `tanh` scaled to the ab range.
* **Loss:** L1 on ab (optionally + perceptual loss, or a small GAN loss as a stretch goal).
* **Variants to compare:** encoder from-scratch vs the classification-pretrained one (the point of the project),
  frozen vs fine-tuned encoder, ImageNet ResNet-50.
* **Metrics:** PSNR, MAE (RGB and ab), SSIM; visualise grayscale | prediction | ground truth.
* **Trap:** PSNR rewards desaturated outputs; always show images, and report saturation/colourfulness if possible.

## Task 2.2 Captioning
* **Data:** `outputs/eda/captions_clean_{train,test}.jsonl` (cleaned, aligned with dataset rows). Build the vocabulary
  from TRAIN captions only (min frequency 3-5, `<pad> <sos> <eos> <unk>`). Split by image, 10 captions per image.
* **Model:** frozen encoder -> project (`forward_map` flattened to a grid of vectors, or the pooled vector) ->
  decoder. Start with an LSTM + attention (Show, Attend and Tell); a Transformer decoder is the comparison.
* **Training:** teacher forcing, cross-entropy with `ignore_index=<pad>`, scheduled sampling optional.
* **Decoding:** greedy first, then beam search (k=3-5).
* **Metrics:** BLEU-1..4, ROUGE-L (+ CIDEr/METEOR). Use all 10 references per image.
* **Visualise:** image + generated caption + reference captions; include failure cases.

## CLI additions
`--task colorization` and `--task caption` get the same sub-commands (`train`, `evaluate`, `predict`).
Implement `src/tasks/colorization.py` and `src/tasks/captioning.py` with the same function names as
`classification.py`, add them to `AVAILABLE_TASKS` and dispatch in `_need_task` in `src/cli.py`.

## Benchmarking (5%)
* Classification: compare to published CUB-200-2011 results (pretrained ResNet-50 fine-tuning is the usual baseline)
  and/or run an open-source model (e.g. a torchvision/timm checkpoint) on YOUR split with YOUR metrics.
  Read each paper's protocol first (bounding boxes? image size? train/test split?) and state differences.
* Colorization: compare against a public colorizer (e.g. Zhang et al. 2016) on the same test images.
* Captioning: compare against published BLEU/ROUGE-L on CUB captions where the protocol matches.
* Look every number up yourself and cite it: do not copy numbers from memory.

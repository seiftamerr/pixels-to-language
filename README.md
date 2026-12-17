# From Pixels to Language

**CSE 485 / CSE 488 — Deep Learning Final Project**  
**Ain Shams University**

An end-to-end deep learning project built around the **CUB-200-2011 bird dataset**. The project explores three image-understanding tasks:

1. **Image classification** — predict the bird species.
2. **Image colorization** — generate color information from a grayscale image.
3. **Image captioning** — describe the visual content with natural-language captions.

The repository contains modular training and evaluation code, experiment configurations, notebooks, visualizations, and saved experiment artifacts.

---

## Project status

| Component | Status |
|---|---|
| Classification — from-scratch baseline | Implemented and trained |
| Classification — ResNet-50 transfer learning | Trained and evaluated |
| Classification — Grad-CAM | Implemented; example visualizations generated |
| Classification — hyperparameter search | Search workflow implemented; verify the final comparison against recorded artifacts |
| Colorization — ResNet-50 U-Net | Trained and evaluated on the real test split |
| Colorization — Optuna tuning | 8 trials completed; best configuration used for final training |
| Captioning | Being completed by the project partner; integrate and verify the latest code and results |

**Note:** Classification and colorization results below refer to the completed real-data runs. Captioning metrics are intentionally left out until the partner's implementation and evaluation artifacts have been integrated and verified.

---

## Results

### Image classification

The selected Phase 1 encoder is the **ImageNet-pretrained ResNet-50 transfer-learning model**.

| Metric | Result |
|---|---:|
| Test accuracy | **83.12%** |
| Top-5 test accuracy | **95.32%** |
| Macro F1-score | **83.00%** |

Selected checkpoint:

\`\`\`text
outputs/runs/cls_transfer_resnet50_retrain/best.pt
\`\`\`

This checkpoint is also used as the pretrained visual encoder for the colorization model.

### Image colorization

The colorization model uses a **U-Net decoder with a ResNet-50 encoder**. It receives the grayscale luminance channel and predicts the two chrominance channels in Lab color space.

Optuna was used for an 8-trial hyperparameter search. The best trial achieved a validation PSNR of **24.4763 dB**. The selected parameters were then used to train a fresh final model.

| Metric | Grayscale baseline | ResNet-50 U-Net |
|---|---:|---:|
| Test PSNR | 22.57 | **24.54** |
| Test SSIM | 0.9254 | **0.9348** |
| Test MAE | 15.00 | **11.21** |

Additional colorization details:

- Best validation PSNR: **24.6617 dB**
- Best epoch: **24**
- Training epochs completed: **25**
- Test images evaluated: **5,790**
- Predicted-to-ground-truth colorfulness ratio: **0.6434**

The model improves over the grayscale baseline on PSNR, SSIM, and MAE. Its predictions are generally less saturated than the ground-truth images, consistent with the colorfulness ratio.

Selected artifacts:

\`\`\`text
outputs/runs/color_unet_transfer/
├── best.pt
├── config.json
├── curves.png
├── history.json
├── metrics.jsonl
├── summary.json
├── test_examples.png
├── test_metrics.json
└── tracker_summary.json
\`\`\`

Optuna study artifacts:

\`\`\`text
outputs/tuning/tune_colorization_resnet50_unet_optuna/
\`\`\`

### Image captioning

Captioning is the remaining model task being completed by the project partner. Add the final architecture, checkpoint paths, evaluation metrics (including BLEU and ROUGE-L), and qualitative examples here after the partner's work has been pushed and verified.

---

## Repository structure

\`\`\`text
pixels-to-language/
├── configs/             # YAML configurations for experiments
├── docs/                # Project documentation and runbooks
├── notebooks/           # Colab/Jupyter experiments
├── outputs/
│   ├── runs/            # Training runs, checkpoints, metrics, and figures
│   └── tuning/          # Hyperparameter-search results
├── src/
│   ├── data/            # Dataset loading and preprocessing
│   ├── models/          # Encoders and task-specific architectures
│   ├── training/        # Training loops and experiment tracking
│   ├── evaluation/      # Metrics and evaluation utilities
│   ├── visualization/   # Grad-CAM and task visualizations
│   ├── tasks/           # Task-level training/evaluation interfaces
│   └── cli.py           # Command-line interface
├── tests/               # Unit and smoke tests
├── requirements.txt
└── README.md
\`\`\`

---

## Setup

### Requirements

- Python 3.10 or newer
- PyTorch 2.2 or newer (install a CUDA-enabled build for GPU training)
- Git
- A CUDA-capable GPU is recommended for training. Google Colab or Kaggle GPU runtimes can be used.

### Installation

\`\`\`bash
git clone https://github.com/seiftamerr/pixels-to-language.git
cd pixels-to-language

python -m venv .venv
\`\`\`

Activate the environment:

\`\`\`bash
# Windows
.venv\\Scripts\\activate

# Linux / macOS
source .venv/bin/activate
\`\`\`

Install dependencies and run tests:

\`\`\`bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
\`\`\`

Some workflows download the CUB dataset from Hugging Face on first use. Ensure the runtime has internet access and sufficient disk space.

---

## Running the project

The project uses configuration-driven workflows. The commands below show the main CLI entry points; check the corresponding YAML configuration and task implementation before launching a long training run.

### Classification

\`\`\`bash
# Train the from-scratch classifier
python -m src.cli train --task classification --config configs/cls_scratch.yaml

# Train the ResNet-50 transfer-learning classifier
python -m src.cli train --task classification --config configs/cls_transfer.yaml

# Evaluate the selected trained checkpoint
python -m src.cli evaluate \\
  --task classification \\
  --checkpoint outputs/runs/cls_transfer_resnet50_retrain/best.pt \\
  --split test

# Generate Grad-CAM visualizations
python -m src.cli gradcam \\
  --task classification \\
  --checkpoint outputs/runs/cls_transfer_resnet50_retrain/best.pt
\`\`\`

### Colorization

The final colorization model uses the trained ResNet-50 encoder checkpoint from classification.

\`\`\`bash
# Train the colorization model
python -m src.cli train \\
  --task colorization \\
  --config configs/color_unet_transfer.yaml

# Evaluate the final checkpoint
python -m src.cli evaluate \\
  --task colorization \\
  --checkpoint outputs/runs/color_unet_transfer/best.pt \\
  --split test

# Colorize an image
python -m src.cli predict \\
  --task colorization \\
  --checkpoint outputs/runs/color_unet_transfer/best.pt \\
  --image path/to/bird.jpg
\`\`\`

Optuna tuning configuration and results are stored in:

\`\`\`text
configs/tune_colorization.yaml
outputs/tuning/tune_colorization_resnet50_unet_optuna/
\`\`\`

### Captioning

Add the captioning commands here after the partner's implementation has been merged and checked against the current CLI. The older commands in the previous README may not match the final implementation or checkpoint names.

---

## Experiment tracking and reproducibility

Experiment configurations and outputs are saved alongside the relevant runs. The completed colorization run includes its configuration, training history, metrics, summary, and visualizations. The Optuna study includes per-trial configurations and results.

For reproducible experiments:

- Use the configuration associated with the reported run.
- Keep training, validation, and test splits separate.
- Use validation metrics for model selection and reserve the test split for final evaluation.
- Record the checkpoint and configuration used to produce every reported metric.
- Avoid overwriting completed checkpoints and experiment artifacts when running new experiments.

---

## Visualizations

The repository includes visual outputs for model interpretation and qualitative evaluation, including:

- Grad-CAM heatmaps for classification predictions.
- Colorization input, prediction, and ground-truth comparisons.
- Training and validation curves for the completed colorization run.

Relevant colorization visualizations:

\`\`\`text
outputs/runs/color_unet_transfer/test_examples.png
outputs/runs/color_unet_transfer/curves.png
\`\`\`

---

## Team contributions

This is a collaborative project. Each team member should contribute through their own Git commits and push their work to the shared repository.

The captioning implementation and its final results should be added by the teammate responsible for that task. Once integrated, update this README with the exact model configuration, checkpoint location, evaluation metrics, and example outputs.

---

## Dataset and references

- **Dataset:** CUB-200-2011 (Caltech-UCSD Birds-200-2011).
- **Hugging Face dataset repositories used:** \`Multimodal-Fatima/CUB_train\` and \`Multimodal-Fatima/CUB_test\`.
- **Visual encoder:** ResNet-50 initialized with ImageNet pretrained weights for the selected transfer-learning experiments.
- **Colorization tuning:** Optuna.

---

## Final submission checklist

- [ ] Integrate and test the captioning implementation.
- [ ] Add final captioning checkpoints, metrics, and qualitative examples.
- [ ] Verify run commands for all three tasks.
- [ ] Update benchmark and model-comparison results.
- [ ] Complete the project report and references.
- [ ] Add exact environment and execution instructions.
- [ ] Add the demo video and shared model/checkpoint storage link.

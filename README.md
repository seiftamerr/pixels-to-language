# From Pixels to Language

**CSE 485 / CSE 488 — Deep Learning Final Project**  
**Ain Shams University**

An end-to-end computer-vision and language project built around the **CUB-200-2011 (Caltech–UCSD Birds) dataset**. The project explores three image-understanding tasks:

1. **Image classification** — predict the bird species in an image.
2. **Image colorization** — predict color channels from a grayscale image.
3. **Image captioning** — generate a natural-language description of a bird image.

The repository contains modular data pipelines, model and task implementations, configuration-driven training and evaluation workflows, experiment notebooks, tests, visualizations, and selected experiment artifacts.

---

## Team 20 submission

[Project report (PDF)](docs/Pixels-to-Language.pdf) · [Download the five available models](https://drive.google.com/drive/folders/1C1DGlRiJemtmu5f0nLj7CA603iEojotP) · [Benchmark procedures](docs/REPRODUCE.md) · [Full commit history](https://github.com/seiftamerr/pixels-to-language/commits/main/)

After [setup](#setup), download and extract the entire Models folder from Drive. Run these commands from the repository root, replacing the example path with the folder containing the four named weight files and the caption_lstm directory.

~~~bash
python -m scripts.restore_models "../Models"
python -m scripts.demo
python -m scripts.check_additions
python -m pytest -q tests
~~~

The demo runs all three tasks on the same Horned Puffin photograph and writes results to outputs/demo. The verification script checks frozen weights and recalculates caption metrics from saved predictions. The [SHA-256 manifest](docs/MODEL-SHA256.txt) covers all five checkpoints. The scratch CNN and first transfer run retain their historical metrics, but their weights were unavailable.

## Project overview and status

| Component | Implementation | Experiment status |
|---|---|---|
| Image classification | From-scratch CNN and ResNet-50 transfer learning; Grad-CAM | Trained and evaluated |
| Image colorization | ResNet-50 encoder with U-Net decoder in Lab color space | Trained and evaluated; Optuna search completed |
| Image captioning | ResNet-50 with a fine-tuned attention LSTM and two frozen-encoder runs (LSTM and Transformer) | Trained and evaluated; results recorded below |

The project uses the CUB-200-2011 bird dataset, containing 200 bird categories. Caption data is made available through the Hugging Face repositories `Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`.

---

## Results

The values below are the recorded results from the selected experiments. Classification and colorization values are retained from the project's existing experiment summary. Captioning values are taken from the saved `caption_lstm` run summary and test-metrics files.

### Image classification

The selected transfer-learning model uses an ImageNet-pretrained **ResNet-50**.

| Metric | Test result |
|---|---:|
| Accuracy | **83.12%** |
| Top-5 accuracy | **95.32%** |
| Macro F1-score | **83.00%** |

Selected checkpoint:

```text
outputs/runs/cls_transfer_resnet50_retrain/best.pt
```

This checkpoint is also used as the visual encoder initialization for the selected captioning experiment and as the encoder for the colorization model.

### Image colorization

The colorization model uses a **U-Net decoder with a ResNet-50 encoder**. It receives the grayscale luminance channel and predicts the two chrominance channels in Lab color space.

An eight-trial Optuna search was used to select a configuration. The best tuning trial reached a validation PSNR of **24.4763 dB**. A fresh final model was then trained using the selected configuration.

| Metric | Grayscale baseline | ResNet-50 U-Net |
|---|---:|---:|
| Test PSNR (dB) | 22.57 | **24.54** |
| Test SSIM | 0.9254 | **0.9348** |
| Test MAE | 15.00 | **11.21** |

Additional final-run details:

- Best validation PSNR: **24.6617 dB**
- Best epoch: **24**
- Training epochs completed: **25**
- Test images evaluated: **5,790**
- Predicted-to-ground-truth colorfulness ratio: **0.6434**

The final model improves over the grayscale baseline on PSNR, SSIM, and MAE. The colorfulness ratio indicates that predictions are less saturated than the ground-truth images on average.

Selected artifacts:

```text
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
```

Optuna study results:

```text
outputs/tuning/tune_colorization_resnet50_unet_optuna/
```

### Image captioning

The selected captioning experiment combines a **fine-tuned ImageNet-pretrained ResNet-50 encoder** with an **LSTM decoder and spatial attention**. The encoder supplies a spatial feature grid; the attention mechanism weights image regions while the LSTM generates the caption token by token.

Recorded configuration for the reported run:

| Setting | Value |
|---|---:|
| Visual encoder | ResNet-50, ImageNet-pretrained and fine-tuned |
| Decoder | LSTM with spatial attention |
| Image size | 224 × 224 |
| Embedding dimension | 256 |
| LSTM hidden dimension | 462 |
| Attention dimension | 262 |
| Dropout | 0.355 |
| Attention regularization | 1.0 |
| Vocabulary size | 1,211 |
| Trainable parameters | 32,993,912 |
| Training epochs completed | 18 |
| Best epoch (validation CIDEr) | 12 |
| Best validation CIDEr | **0.57075** |
| Test decoding beam size | 3 |
| Test images evaluated | 5,794 |

Test-set metrics:

| Metric | Result |
|---|---:|
| BLEU-1 | **0.92590** |
| BLEU-2 | **0.83352** |
| BLEU-3 | **0.73993** |
| BLEU-4 | **0.65464** |
| ROUGE-L | **0.74626** |
| CIDEr | **0.75399** |
| Mean generated caption length | 12.14 words |
| Distinct generated words | 72 |

The captioning notebook is available at [`notebooks/captioning.ipynb`](notebooks/captioning.ipynb). The repository also includes [`notebooks/captioning_final.ipynb`](notebooks/captioning_final.ipynb), the captioning source modules, configurations, caption-cleaning data, and the caption EDA figure.

The table above describes the fine-tuned LSTM. The frozen runs below use smaller decoders and a shared classifier checkpoint.

#### Captioning configuration and checkpoint note

The metrics above were produced by a fine-tuned-encoder run. Its saved run configuration used `freeze_encoder: false`, hidden dimension 462, attention dimension 262, dropout approximately 0.355, and the `cls_transfer_resnet50_retrain` encoder checkpoint.

The committed [`configs/caption_lstm.yaml`](configs/caption_lstm.yaml) is a separate **frozen-encoder baseline configuration**. It uses a different set of decoder hyperparameters and refers by default to `outputs/runs/cls_transfer_resnet50/best.pt`, which is not currently tracked in this repository. The selected retrained encoder checkpoint at `outputs/runs/cls_transfer_resnet50_retrain/best.pt` is tracked. Therefore, override the encoder-checkpoint path when using the committed baseline configuration, as shown in the commands below.

The [saved Colab run](https://drive.google.com/drive/folders/1ZRUgO0sHJETkv_Ftw9Jn-hwCRard69o8) includes the fine-tuned decoder, its configuration, vocabulary, test captions and attention plots. The restore script places the weights at `outputs/runs/caption_lstm/best.pt`.

---

### Frozen-encoder captioning

We cached 128 × 128 center-crop features from the retrained ResNet-50, froze the entire encoder and trained each decoder for five epochs. Validation CIDEr-D selected the LSTM. Both decoders used the same 5,094 training images, 900 validation images and 5,794 test images.

| Test run | Beam width | BLEU-4 | ROUGE-L | CIDEr-D |
|---|---:|---:|---:|---:|
| [Frozen LSTM](outputs/runs/cub_cpu_lstm_attention/) | 1 | 0.5155 | 0.6304 | 0.3714 |
| [Frozen Transformer](outputs/runs/cub_cpu_transformer/) | 1 | 0.4627 | 0.6010 | 0.3101 |
| [Frozen LSTM, beam search](outputs/recheck/captions/metrics.json) | 3 | 0.6650 | 0.7441 | 0.6537 |
| Fine-tuned LSTM, 224 px | 3 | 0.6546 | 0.7463 | 0.7540 |

Beam search increased the frozen LSTM’s BLEU-4 but produced only 85 distinct sentences. The fine-tuned run produced 324. Resolution, vocabulary, decoder size and training duration also differed, so these results cannot isolate the effect of freezing.

### External benchmarks

| Task | CUB test sample | Project | Reference |
|---|---|---|---|
| Classification, top-1 | 5,794 | 83.12% recorded, [83.02% recheck](outputs/verified/classification/test_metrics.json) | [MOMN D=50](https://arxiv.org/pdf/2003.13272#page=10), 88.30% |
| [Colorization, PSNR](outputs/paired/color.json) | 200 | U-Net 24.35 dB | [Zhang et al.](https://github.com/richzhang/colorization), 21.58 dB |
| [Captioning, BLEU-4](outputs/paired/caption.json) | 200 | Frozen LSTM 0.4998 | [BLIP base](https://huggingface.co/Salesforce/blip-image-captioning-base), 0.0460 |

MOMN is a published result with its own training procedure. The paired tests use [one RGB image per species](outputs/paired/indices.json) with seed 20. Both captioners use greedy decoding. CUB training favors the reference vocabulary, so word overlap alone does not establish visual accuracy. The U-Net improves pixel fidelity but tends to undersaturate colors. See report pages 7 and 11–14 for interpretation.

## Repository structure

```text
pixels-to-language/
├── configs/                 # YAML experiment and tuning configurations
├── docs/                    # Project documentation and runbooks
├── notebooks/               # Jupyter / Colab experiments
├── outputs/
│   ├── eda/                  # Dataset analysis and caption-cleaning artifacts
│   ├── paired/               # Matched external benchmarks
│   ├── recheck/              # Caption predictions and diagnostics
│   ├── verified/             # Data audit and visual model metrics
│   ├── runs/                 # Selected run metrics, figures, and checkpoints
│   └── tuning/               # Hyperparameter-search outputs
├── scripts/                 # Model restoration, demo and reproducible evaluation
├── src/
│   ├── data/                 # Dataset loading, preprocessing, and captions
│   ├── models/               # Model architectures and checkpoint loading
│   ├── training/             # Training loops and experiment utilities
│   ├── evaluation/           # Evaluation metrics
│   ├── visualization/        # Grad-CAM and task visualizations
│   ├── tasks/                # Classification, colorization, and captioning workflows
│   └── cli.py                # Command-line interface
├── tests/                    # Unit and smoke tests
├── requirements.txt
├── .gitattributes            # Git LFS rules for model checkpoints
└── README.md
```

---

## Setup

### Requirements

- Python 3.11 or newer for the benchmark scripts
- Git
- Git LFS (needed to download LFS-managed model files)
- PyTorch 2.2 or newer; install a CUDA-enabled build for GPU training where available
- A CUDA-capable GPU is recommended for training. Google Colab or Kaggle GPU runtimes can also be used.

### Clone and install

```bash
git clone https://github.com/seiftamerr/pixels-to-language.git
cd pixels-to-language

# Download model files managed by Git LFS
git lfs install
git lfs pull

python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install dependencies and run the tests:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
```

Some workflows download the CUB data from Hugging Face on first use. Ensure that the runtime has internet access and sufficient disk space. GPU training is recommended for full training runs.

---

## Running the project

The project uses the configuration-driven command-line interface in `src/cli.py`. Review the relevant YAML configuration before starting a long training or tuning run. Training commands create or update output directories under `outputs/runs/` or `outputs/tuning/`.

### Classification

Train the from-scratch baseline:

```bash
python -m src.cli train --task classification --config configs/cls_scratch.yaml
```

Train the ResNet-50 transfer-learning model:

```bash
python -m src.cli train --task classification --config configs/cls_transfer.yaml
```

Evaluate the selected retrained checkpoint:

```bash
python -m src.cli evaluate \
  --task classification \
  --checkpoint outputs/runs/cls_transfer_resnet50_retrain/best.pt \
  --split test
```

Generate Grad-CAM visualizations:

```bash
python -m src.cli gradcam \
  --task classification \
  --checkpoint outputs/runs/cls_transfer_resnet50_retrain/best.pt \
  --split test
```

### Colorization

Train the ResNet-50 U-Net colorization model:

```bash
python -m src.cli train \
  --task colorization \
  --config configs/color_unet_transfer.yaml
```

Evaluate its checkpoint:

```bash
python -m src.cli evaluate \
  --task colorization \
  --checkpoint outputs/runs/color_unet_transfer/best.pt \
  --split test
```

Colorize a single image:

```bash
python -m src.cli predict \
  --task colorization \
  --checkpoint outputs/runs/color_unet_transfer/best.pt \
  --image path/to/bird.jpg
```

The colorization tuning configuration and tracked study results are under:

```text
configs/tune_colorization.yaml
outputs/tuning/tune_colorization_resnet50_unet_optuna/
```

### Captioning

The committed LSTM configuration can be used to train the frozen-encoder baseline. Its default encoder path points to a checkpoint that is not tracked, so the command below overrides it with the tracked retrained ResNet-50 checkpoint:

```bash
python -m src.cli train \
  --task caption \
  --config configs/caption_lstm.yaml \
  --set model.encoder_checkpoint=outputs/runs/cls_transfer_resnet50_retrain/best.pt
```

The command above trains the **frozen-encoder baseline** described in `configs/caption_lstm.yaml`; it does not reproduce the fine-tuned-encoder configuration used for the captioning metrics in this README.

To train using the recorded fine-tuned-encoder hyperparameters, use the same configuration with the following overrides:

```bash
python -m src.cli train \
  --task caption \
  --config configs/caption_lstm.yaml \
  --run-name caption_lstm_finetuned_resnet50 \
  --set \
    model.encoder_checkpoint=outputs/runs/cls_transfer_resnet50_retrain/best.pt \
    model.freeze_encoder=false \
    model.decoder_args.hidden=462 \
    model.decoder_args.att_dim=262 \
    model.decoder_args.dropout=0.35502135295603016 \
    train.lr=0.0005646386642932582 \
    train.encoder_lr_mult=0.020589728197687916 \
    train.weight_decay=0.000000533703276392
```

The following commands use the restored Drive weights. For the new training run above, substitute `outputs/runs/caption_lstm_finetuned_resnet50/best.pt`.

```bash
python -m src.cli evaluate \
  --task caption \
  --checkpoint outputs/runs/caption_lstm/best.pt \
  --split test \
  --beam-size 3
```

Generate a caption for one image:

```bash
python -m src.cli predict \
  --task caption \
  --checkpoint outputs/runs/caption_lstm/best.pt \
  --image path/to/bird.jpg \
  --beam-size 3
```

Use the checkpoint for the experiment being evaluated. The Drive weights include the vocabulary and architecture metadata.

---

## Experiment tracking and reproducibility

- Use the configuration and checkpoint corresponding to the experiment being reported.
- Keep training, validation, and test splits separate.
- Use validation metrics for model selection and reserve the test split for final evaluation.
- Record the exact configuration, checkpoint, decoding settings, and data split used to produce each reported metric.
- Avoid overwriting completed checkpoints and experiment artifacts when launching new runs.
- The captioning notebook contains saved analysis and execution outputs. It is an experiment notebook, not a guaranteed one-click, clean-runtime script; some cells depend on Google Colab, mounted Drive paths, optional packages, or previously created artifacts.
- The fine-tuned scores come from saved Colab outputs. The frozen experiments have separate run directories, configurations and test predictions.

### Model checkpoint storage

The retrained classifier is tracked directly and the colorization weights use Git LFS. The [Models folder](https://drive.google.com/drive/folders/1C1DGlRiJemtmu5f0nLj7CA603iEojotP) also provides both visual checkpoints and all three caption checkpoints. Use the restore command above for a fresh clone.

---

## Visualizations and notebooks

The repository includes:

- Classification training curves, confusion-matrix outputs, and Grad-CAM examples.
- Colorization training curves and test examples comparing grayscale inputs, predictions, and ground truth.
- Caption dataset analysis and the captioning experiment notebook with saved outputs.

Useful tracked captioning files include:

```text
notebooks/captioning.ipynb
notebooks/captioning_final.ipynb
outputs/eda/caption_stats.png
outputs/eda/captions_clean_train.jsonl
outputs/eda/captions_clean_test.jsonl
outputs/eda/noisy_caption_examples.json
```

See [fine-tuned attention examples](https://drive.google.com/drive/folders/1ZRUgO0sHJETkv_Ftw9Jn-hwCRard69o8) and [paired examples](outputs/paired/examples.png).

---

## Dataset and references

- **Dataset:** CUB-200-2011 (Caltech–UCSD Birds-200-2011), 200 bird categories.
- **Caption dataset repositories:** `Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test` on Hugging Face.
- **Classification / visual encoder:** ResNet-50 initialized with ImageNet-pretrained weights.
- **Caption decoder:** LSTM with spatial attention.
- **Colorization decoder:** U-Net predicting Lab chrominance channels from grayscale luminance.
- **Hyperparameter optimization:** Optuna for the documented colorization search; captioning tuning configuration and selected trial outputs are maintained as experiment files.

---

## Team contributions

This is a collaborative university project. The repository is organized by task so that classification, colorization, and captioning code and experiment artifacts can be reviewed independently. Team members contribute through their own commits to the shared repository.

For the final submission, keep the report's tables and figures consistent with the saved experiment summaries and identify any model weights or large artifacts that are distributed outside GitHub.

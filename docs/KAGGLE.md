# Running on Kaggle (free T4) or Colab

The code stays in `.py` files; the notebook only calls the CLI (allowed by the notebooks policy).

## Kaggle
1. Create a notebook, Settings -> Accelerator: **GPU T4 x1**, Internet: **On**.
2. Add your W&B key under Add-ons -> Secrets as `WANDB_API_KEY`.
3. Cells:

```python
!git clone https://<token>@github.com/<you>/pixels-to-language.git
%cd pixels-to-language
!pip install -q -r requirements.txt
import os
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
```
```python
!python -m src.cli eda --config configs/eda.yaml
!python -m src.cli train --task classification --config configs/cls_transfer.yaml --set data.cache_dir=/kaggle/working/hf_cache
```
4. Kaggle keeps `/kaggle/working` after "Save version": download `outputs/` (zip) or push small files to git.
   Copy `best.pt` files to Google Drive for the final deliverable.

## Colab
```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/<you>/pixels-to-language.git && %cd pixels-to-language
!pip install -q -r requirements.txt
!wandb login
!python -m src.cli train --task classification --config configs/cls_transfer.yaml --set output_dir=/content/drive/MyDrive/ptl_runs
```
Write `output_dir` to Drive so a disconnected session does not lose checkpoints.

## Time and memory tips
* Sessions are limited (Kaggle ~9 h, 30 GPU h/week): run `--set train.epochs=2` first as a sanity check.
* Out-of-memory: `--set data.batch_size=16` (ResNet-50 at 224 px fits 32 on a T4 with `amp: true`).
* Slow data loading: `--set data.num_workers=2` on Kaggle (2 CPU cores), 4 on Colab.
* `max_images` in `configs/eda.yaml` limits the EDA scan for a quick first look.

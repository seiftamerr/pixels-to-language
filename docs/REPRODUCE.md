# Reproducing the Team 20 experiments

Start with the [README](../README.md) setup and restore all five models. Run commands from the project root. Use Python 3.11+ for the helpers and PyTorch 2.6+ for the optional BLIP weights. The [recorded environment](versions.txt) describes the CPU experiments.

## Saved results and checks

Run the following without downloading CUB after installing dependencies and restoring weights.

~~~bash
python -m scripts.check_additions
python -m scripts.demo
~~~

The first command compares all encoder tensors to the retrained ResNet-50, checks the cached and uncached paths, and recomputes BLEU-4, ROUGE-L and CIDEr-D for four sets of predictions on the same 200 images. The second writes classification, Grad-CAM, color and greedy caption outputs to outputs/demo for CUB test image 3000.

## Frozen caption training

Use a separate copy when retraining. Move the two existing outputs/runs/cub_cpu_* directories to a backup outside the working copy. The runner skips completed runs to protect saved results. The classifier weights must remain at outputs/runs/cls_transfer_resnet50_retrain/best.pt. CUB downloads on first use.

~~~bash
python -m scripts.train_cached
python -m scripts.recheck_captions
python -m scripts.shuffle_check
~~~

The training script sets seed 42, samples two captions per training image and uses 128-pixel center crops, batch size 48, five epochs and a learning rate of 0.002. Only decoder parameters receive gradients. The encoder stays in evaluation mode. Precomputed tokens are stored in outputs/features. Use a fresh cache after changing the data or preprocessing. The committed configuration files inside each run describe the compact LSTM and Transformer. The larger YAML configurations under configs describe separate experiments.

The recheck decodes 5,794 test images with greedy search and repeats the LSTM evaluation at beam width 3. The shuffle control breaks image-caption pairing while retaining the same generated sentences. See [metrics](../outputs/recheck/captions/metrics.json) and [shuffle diagnostics](../outputs/recheck/captions/shuffle.json).

## External comparisons

For classification, compare the [recorded test result](../outputs/runs/cls_transfer_resnet50_retrain/test_metrics.json) and [independent check](../outputs/verified/classification/test_metrics.json) with [Min et al., MOMN D=50](https://arxiv.org/pdf/2003.13272#page=10). Both use top-1 accuracy on the official CUB test split. The published score comes from a different training protocol.

For colorization and captioning, run from a fresh working copy to preserve the saved outputs. The reference models need about 1.2 GB of downloads. The following PowerShell example isolates optional dependencies from the main environment.

~~~powershell
python -m scripts.prepare_benchmarks ../references
python -m pip install --target ../opencv --no-deps opencv-python==4.12.0.88
$env:PYTHONPATH="../opencv"
python -m scripts.paired color ../references/caffe
python -m pip install --target ../blip-env --no-deps transformers==4.57.6 tokenizers==0.22.2 safetensors==0.8.0 huggingface_hub==0.36.2
$env:PYTHONPATH="../blip-env"
python -m scripts.paired caption ../references/blip --images-dir ../references/images
Remove-Item Env:PYTHONPATH
~~~

Seed 20 selects one RGB test image per species after excluding four grayscale files. The U-Net and Zhang et al. model receive the same lightness channel from a 224-pixel crop. The caption systems receive the same image IDs and use model-specific preprocessing. All generated sentences are scored against the same ten cleaned references per image. Use the greedy runs for the direct comparison with BLIP. The paired sample has equal weight per species and should be reported separately from the full test split.

[Sample IDs](../outputs/paired/indices.json) · [Color scores](../outputs/paired/color.json) · [Caption scores](../outputs/paired/caption.json) · [Examples](../outputs/paired/examples.png)

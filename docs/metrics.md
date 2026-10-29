# Metrics: what each one is and how to read it (report section 7)

## Classification (200 species)

| Metric | Definition | What it tells you | Reading our score |
|---|---|---|---|
| **Accuracy** (top-1) | correct predictions / all predictions | overall hit rate | chance is 0.5%; with ~30 images/class a from-scratch CNN is expected to be low, ImageNet transfer much higher |
| **Top-5 accuracy** | true class is among the 5 most probable | fine-grained species look alike, so "nearly right" is informative | a large gap between top-1 and top-5 means the model finds the right family but confuses close species |
| **Precision** (macro) | per class TP/(TP+FP), averaged over classes | when the model says "species X", how often is it right | low precision on a class = other species are being absorbed into it |
| **Recall** (macro) | per class TP/(TP+FN), averaged | how many real X images were found | low recall = the class is being missed / confused with others |
| **F1** (macro) | harmonic mean of precision and recall per class, averaged | one number that punishes both kinds of error equally for every class | classes are almost balanced, so macro-F1 should be close to accuracy; a big gap would reveal weak classes |
| **F1 / precision / recall (weighted)** | same, averaged weighted by class size | matches accuracy when imbalance matters | reported for completeness |
| **Cross-entropy loss** | -log p(true class), averaged | calibration and confidence, not only the arg-max | rising val loss with rising train accuracy = over-fitting |
| **Confusion matrix** | rows = true class, columns = predicted class | which species are confused | we also list the most confused pairs (`*_most_confused.json`) |

Macro averaging treats all 200 classes equally; this is the right default for CUB (about 30 train images per class).

## Colorization (Milestone 2)

| Metric | Definition | Reading |
|---|---|---|
| **MAE** | mean absolute pixel difference between prediction and ground truth (on ab channels and on RGB) | lower is better; ignores perceptual quality |
| **PSNR** | 10 log10(MAX^2 / MSE) in dB | higher is better; 20-30 dB is typical for colorization; blind to realism (a grey-ish "safe" colorization scores well) |
| **SSIM** (optional) | structural similarity | catches structure/contrast changes PSNR misses |

## Captioning (Milestone 2)

| Metric | Definition | Reading |
|---|---|---|
| **BLEU-1..4** | n-gram precision against all 10 references with brevity penalty | BLEU-4 is strict; CUB captions are short and similar, so scores are moderate |
| **ROUGE-L** | longest-common-subsequence F-score | rewards word order overlap |
| **METEOR / CIDEr** (optional) | synonym-aware / TF-IDF-weighted consensus | CIDEr is the standard captioning metric |

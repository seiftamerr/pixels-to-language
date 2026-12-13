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

## Colorization (Milestone 2) — `src/evaluation/colorization_metrics.py`

All scores are computed on the RGB image rebuilt from the input L and the predicted ab, at the model resolution.
Every evaluation also scores the **gray baseline** (a = b = 0, i.e. the input itself) on the same images.

| Metric | Definition | Reading |
|---|---|---|
| **PSNR** (dB) | 10 log10(1 / MSE), RGB in [0,1], per image then averaged | higher is better. Compare to the gray baseline, not to 0: the baseline already scores ~20+ dB because L is exact. PSNR is blind to realism: a gray-ish "safe" colorization scores well |
| **SSIM** | structural similarity, 11x11 Gaussian window (Wang et al., 2004) | close to 1 for any colorization because structure comes from L; useful mainly to check the decoder does not blur/shift edges |
| **MAE** (RGB, x255) | mean absolute pixel error | lower is better, in grey levels |
| **MAE_ab** (Lab units) | mean absolute error on the colour channels only | the purest "how wrong are the colours" number |
| **Colourfulness ratio** | Hasler & Suesstrunk colourfulness of prediction / of ground truth | ~1 = natural saturation; << 1 = desaturated/brownish output (the classic L1/L2 failure). PSNR alone hides this |

Why L1 (default) and not MSE: with several plausible colours (a bird can be red or blue), MSE predicts their mean (gray-brown),
L1 their median, which desaturates less. Compare both (`--set train.loss=mse`) and report the colourfulness ratio.

## Captioning (Milestone 2) — `src/evaluation/caption_metrics.py`

All metrics use **all cleaned references** of an image (up to 10).

| Metric | Definition | Reading |
|---|---|---|
| **BLEU-1..4** | corpus-level clipped n-gram precision with brevity penalty (NLTK `corpus_bleu`) | BLEU-1 ~ right words, BLEU-4 ~ right phrases. CUB captions are formulaic, so BLEU is high-ish even for generic captions; read it with CIDEr |
| **ROUGE-L** | LCS-based F-measure (beta = 1.2), best reference per image | rewards the right words in the right order |
| **CIDEr-D** | TF-IDF weighted n-gram cosine similarity, clipped, Gaussian length penalty, x10 | the most content-sensitive: generic phrases ("this bird has") are down-weighted, specific ones ("red crown") count. Used to select `best.pt` |
| **mean_length, distinct_words, unique_captions_ratio** | diagnostics | a model that writes the same sentence for every bird gets a decent BLEU but a tiny `unique_captions_ratio`: check it |
| **teacher-forced loss** | cross-entropy on the first reference | the validation curve plotted next to the training loss |

ROUGE-L and CIDEr-D are implemented in Python following the COCO caption toolkit; tokenisation differs slightly from the
Java toolkit (we use the cleaned, lowercased captions), so mention this when comparing to published numbers.

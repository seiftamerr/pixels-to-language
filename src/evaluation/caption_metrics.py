"""Captioning metrics (explained in docs/metrics.md). Every metric uses ALL references of an image.

* BLEU-1..4 (Papineni et al., 2002): clipped n-gram PRECISION of the generated caption against the
  references, geometric mean over n = 1..N, times a brevity penalty. Corpus-level (as in the papers).
  Computed with NLTK's `corpus_bleu`.
* ROUGE-L (Lin, 2004): longest-common-subsequence F-measure (beta = 1.2, as in the COCO caption
  toolkit), best reference per image, averaged. Rewards getting the words in the right ORDER.
* CIDEr-D (Vedantam et al., 2015): cosine similarity of TF-IDF weighted n-gram vectors (n = 1..4)
  with a Gaussian length penalty and clipping, x10. Down-weights n-grams that every caption uses
  ("this bird has") and rewards the distinctive ones ("red crown"), so it is the most
  "content-aware" of the three. IDF is computed on the references of the evaluated set.

ROUGE-L and CIDEr-D are implemented here (no Java toolkit needed) following the COCO caption
evaluation code; numbers are therefore comparable in spirit but tokenisation can differ slightly
from published results: state that in the benchmark section.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


def _ngrams(words: list[str], n: int) -> Counter:
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


# ------------------------------------------------------------------ BLEU ---
def bleu_scores(hyps: list[list[str]], refs: list[list[list[str]]], max_n: int = 4) -> dict:
    import warnings

    from nltk.translate.bleu_score import corpus_bleu

    out = {}
    with warnings.catch_warnings():  # NLTK warns (correctly) that BLEU is 0 when no n-gram matches
        warnings.simplefilter("ignore", UserWarning)
        for n in range(1, max_n + 1):
            w = tuple([1.0 / n] * n)
            out[f"bleu{n}"] = float(corpus_bleu(refs, hyps, weights=w)) if hyps else 0.0
    return out


# --------------------------------------------------------------- ROUGE-L ---
def _lcs(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(hyp: list[str], refs: list[list[str]], beta: float = 1.2) -> float:
    if not hyp or not refs:
        return 0.0
    precs, recs = [], []
    for r in refs:
        lcs = _lcs(hyp, r)
        precs.append(lcs / len(hyp))
        recs.append(lcs / max(len(r), 1))
    p, r = max(precs), max(recs)
    if p == 0 or r == 0:
        return 0.0
    return ((1 + beta ** 2) * p * r) / (r + beta ** 2 * p)


# --------------------------------------------------------------- CIDEr-D ---
def cider_d(hyps: list[list[str]], refs: list[list[list[str]]], n: int = 4, sigma: float = 6.0) -> tuple[float, list[float]]:
    if not hyps:
        return 0.0, []
    doc_freq: dict[tuple, float] = defaultdict(float)
    ref_counts = []
    for rs in refs:
        counts = [[_ngrams(r, k) for k in range(1, n + 1)] for r in rs]
        ref_counts.append(counts)
        for gram in {g for c in counts for ck in c for g in ck}:
            doc_freq[gram] += 1
    log_n_docs = math.log(float(len(refs)))

    def vec(counts_by_n):
        v, norms = [], []
        for ck in counts_by_n:
            d = {g: tf * (log_n_docs - math.log(max(1.0, doc_freq[g]))) for g, tf in ck.items()}
            v.append(d)
            norms.append(math.sqrt(sum(x * x for x in d.values())))
        return v, norms

    def sim(vh, vr, nh, nr, lh, lr):
        delta = lh - lr
        out = []
        for k in range(n):
            val = sum(min(vh[k][g], vr[k].get(g, 0.0)) * vr[k].get(g, 0.0) for g in vh[k])  # clipped (CIDEr-D)
            if nh[k] != 0 and nr[k] != 0:
                val /= nh[k] * nr[k]
            out.append(val * math.exp(-(delta ** 2) / (2 * sigma ** 2)))
        return out

    scores = []
    for h, rs, rc in zip(hyps, refs, ref_counts):
        vh, nh = vec([_ngrams(h, k) for k in range(1, n + 1)])
        acc = [0.0] * n
        for r, c in zip(rs, rc):
            vr, nr = vec(c)
            for k, s in enumerate(sim(vh, vr, nh, nr, len(h), len(r))):
                acc[k] += s
        score = sum(acc) / n / max(len(rs), 1) * 10.0
        scores.append(score)
    return sum(scores) / len(scores), scores


def caption_metrics(hyps: list[str], refs: list[list[str]], with_cider: bool = True) -> dict:
    """hyps: one generated caption per image; refs: the cleaned reference captions of each image."""
    h = [x.split() for x in hyps]
    r = [[c.split() for c in rs] for rs in refs]
    out = bleu_scores(h, r)
    out["rougeL"] = sum(rouge_l(a, b) for a, b in zip(h, r)) / max(len(h), 1)
    if with_cider:
        out["cider"] = cider_d(h, r)[0]
    out["mean_length"] = sum(len(x) for x in h) / max(len(h), 1)
    vocab = {w for x in h for w in x}
    out["distinct_words"] = len(vocab)
    out["unique_captions_ratio"] = len(set(hyps)) / max(len(hyps), 1)
    out["n_images"] = len(h)
    return out

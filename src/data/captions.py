"""Caption handling: splitting the `description` column, cleaning, statistics, typo detection.

The CUB `description` field is ONE string holding ten captions separated by newlines, so it
must be split before use. Every step below is documented because the report has to justify it.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^a-z0-9\s'-]")  # keep letters, digits, apostrophes, hyphens
_TOKEN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")


def split_description(description: str | list | None) -> list[str]:
    """Split the raw description into individual non-empty caption strings."""
    if description is None:
        return []
    if isinstance(description, (list, tuple)):
        parts = [str(p) for p in description]
    else:
        parts = str(description).split("\n")
    return [p.strip() for p in parts if p and p.strip()]


def normalize_caption(text: str) -> str:
    """Lowercase, strip accents / non-ASCII, drop punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = text.replace("&", " and ")
    text = _NON_WORD.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text)


def apply_typo_map(text: str, typo_map: dict[str, str] | None) -> str:
    if not typo_map:
        return text
    return " ".join(typo_map.get(t, t) for t in text.split())


def clean_captions(
    raw_captions: Iterable[str],
    typo_map: dict[str, str] | None = None,
    min_words: int = 3,
    max_words: int = 50,
) -> list[str]:
    """Clean the captions of ONE image.

    Steps: normalise -> fix known typos -> drop too short / too long -> drop exact duplicates
    (order preserved).
    """
    seen, out = set(), []
    for cap in raw_captions:
        cap = apply_typo_map(normalize_caption(cap), typo_map)
        n = len(cap.split())
        if n < min_words or n > max_words or cap in seen:
            continue
        seen.add(cap)
        out.append(cap)
    return out


# ------------------------------------------------------------ statistics ---
def word_counter(captions: Iterable[str]) -> Counter:
    c: Counter = Counter()
    for cap in captions:
        c.update(tokenize(cap))
    return c


def caption_length_stats(lengths: list[int]) -> dict:
    import numpy as np

    arr = np.asarray(lengths)
    if arr.size == 0:
        return {}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": int(arr.min()),
        "p5": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": int(arr.max()),
    }


def find_noisy_captions(captions: Iterable[str], min_words: int = 3, max_words: int = 50) -> dict[str, list[str]]:
    """Return examples of problematic raw captions, grouped by problem type."""
    problems: dict[str, list[str]] = {
        "empty_or_too_short": [],
        "too_long": [],
        "non_ascii": [],
        "contains_digits": [],
        "mentions_no_bird_word": [],
    }
    for cap in captions:
        words = cap.split()
        if len(words) < min_words:
            problems["empty_or_too_short"].append(cap)
        if len(words) > max_words:
            problems["too_long"].append(cap)
        if any(ord(ch) > 127 for ch in cap):
            problems["non_ascii"].append(cap)
        if any(ch.isdigit() for ch in cap):
            problems["contains_digits"].append(cap)
        if not re.search(r"\b(bird|beak|bill|wing|wings|feather|feathers|tail|breast|crown|belly|head)\b", cap.lower()):
            problems["mentions_no_bird_word"].append(cap)
    return problems


def edit_distance(a: str, b: str) -> int:
    """Optimal-string-alignment distance: insert / delete / substitute / swap two neighbours."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)  # transposition ("wiht" -> "with")
    return d[-1][-1]


_SUFFIXES = ("s", "es", "ed", "d", "ing", "y", "ey", "ly", "er")


def is_inflection(a: str, b: str) -> bool:
    """True if one word is the other plus a common English suffix (talon/talons, mix/mixed, orange/orangey):
    such pairs are different word FORMS, not misspellings."""
    short, long_ = sorted((a, b), key=len)
    return any(long_ == short + suf for suf in _SUFFIXES) or (
        short.endswith("e") and any(long_ == short[:-1] + suf for suf in ("ing", "y", "ed")))


def load_english_dictionary() -> set[str] | None:
    """NLTK `words` corpus (~235k lowercase words), downloaded on first use. None if unavailable."""
    try:
        import nltk

        try:
            from nltk.corpus import words
            vocab = words.words()
        except LookupError:
            nltk.download("words", quiet=True)
            from nltk.corpus import words
            vocab = words.words()
        return {w.lower() for w in vocab}
    except Exception as e:  # offline / blocked: fall back to the frequency rule alone
        print(f"[captions] English dictionary unavailable ({e!r}); typo detection uses frequencies only")
        return None


def find_probable_typos(
    counter: Counter,
    rare_max_freq: int = 2,
    common_min_freq: int = 50,
    min_ratio: float = 25.0,
    max_candidates: int = 20000,
    dictionary: set[str] | None = None,
) -> dict[str, str]:
    """Detect probable misspellings: a RARE word one edit away from a COMMON word.

    Conservative on purpose (wrong "corrections" would damage clean captions):
      * the rare word is alphabetic, >= 4 letters and appears <= rare_max_freq times,
      * a common word (>= common_min_freq, and >= min_ratio x more frequent) is exactly ONE edit
        away (insertion, deletion, substitution or swap of neighbours) and starts with the same letter,
      * the rare word is NOT a real English word (`dictionary`) and not an inflection of the common word.
    The frequency rule alone is not enough: Milestone 1 produced wrong fixes such as bald->band,
    grab->gray and talon->talons, because a rare REAL word one letter away from a common word looks
    exactly like a typo. The dictionary + inflection checks remove those.
    The mapping is saved by the EDA step so a human can review it before it is trusted.
    """
    common = {w: f for w, f in counter.items() if f >= common_min_freq and len(w) >= 4}
    rare = [w for w, f in counter.items() if f <= rare_max_freq and len(w) >= 4 and w.isalpha() and w not in common
            and (dictionary is None or w not in dictionary)]
    by_first: dict[str, list[str]] = {}
    for w in common:
        by_first.setdefault(w[0], []).append(w)

    typo_map: dict[str, str] = {}
    for w in rare[:max_candidates]:
        best, best_f = None, 0
        for c in by_first.get(w[0], []):
            if abs(len(c) - len(w)) > 1 or common[c] < min_ratio * counter[w]:
                continue
            if is_inflection(w, c):
                continue
            if edit_distance(w, c) == 1 and common[c] > best_f:
                best, best_f = c, common[c]
        if best is not None:
            typo_map[w] = best
    return typo_map


def filter_typo_map(typo_map: dict[str, str], dictionary: set[str] | None) -> dict[str, str]:
    """Apply the dictionary + inflection checks to an existing map (e.g. the Milestone 1 typo_map.json)."""
    return {w: c for w, c in typo_map.items()
            if not is_inflection(w, c) and (dictionary is None or w not in dictionary)}

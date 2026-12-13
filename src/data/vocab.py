"""Word-level vocabulary for captioning. Built from TRAIN captions only (no val/test leakage)."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

from src.utils import load_json, save_json

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]


class Vocabulary:
    def __init__(self, itos: list[str]):
        if itos[:4] != SPECIALS:
            raise ValueError(f"the first tokens must be {SPECIALS}")
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.sos, self.eos, self.unk = (self.stoi[t] for t in SPECIALS)

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, captions: Iterable[str], min_freq: int = 5, max_size: int | None = None) -> "Vocabulary":
        """Words seen >= min_freq times. Rare words (mostly typos, see the EDA) become <unk>:
        the model cannot learn a word from 1-4 examples anyway, and it keeps the softmax small."""
        counts = Counter(w for c in captions for w in c.split())
        words = sorted((w for w, f in counts.items() if f >= min_freq), key=lambda w: (-counts[w], w))
        if max_size:
            words = words[: max_size - len(SPECIALS)]
        v = cls(SPECIALS + words)
        v.counts = counts
        return v

    def encode(self, caption: str, max_len: int | None = None) -> list[int]:
        """'a red bird' -> [<sos>, a, red, bird, <eos>] (max_len counts the words only)."""
        words = caption.split()
        if max_len:
            words = words[:max_len]
        return [self.sos] + [self.stoi.get(w, self.unk) for w in words] + [self.eos]

    def decode(self, ids: Iterable[int], strip: bool = True) -> str:
        out = []
        for i in ids:
            i = int(i)
            if strip and i == self.eos:
                break
            if strip and i in (self.pad, self.sos):
                continue
            out.append(self.itos[i])
        return " ".join(out)

    def coverage(self, captions: Iterable[str]) -> float:
        """Fraction of word tokens that are in the vocabulary (reported in the EDA/report)."""
        total = known = 0
        for c in captions:
            for w in c.split():
                total += 1
                known += w in self.stoi
        return known / max(total, 1)

    def save(self, path) -> None:
        save_json({"itos": self.itos}, path)

    @classmethod
    def load(cls, path) -> "Vocabulary":
        return cls(load_json(path)["itos"])

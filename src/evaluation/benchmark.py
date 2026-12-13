"""Benchmarking (Section 5.11): run an OPEN-SOURCE captioner on OUR test split and score it with
OUR metrics, so the comparison is fair (same images, same references, same cleaning, same metrics).

    python -m src.cli benchmark --task caption --config configs/caption_lstm.yaml \
        --model Salesforce/blip-image-captioning-base --out outputs/benchmark/blip_base

BLIP (Li et al., 2022) is used zero-shot: it was trained on web/COCO captions, NOT on CUB, so it
describes birds in a different style ("a bird sitting on a branch") than the CUB annotators
("this bird has a red crown and black wings"). Expect lower BLEU/CIDEr than a CUB-trained model
even if its captions look fluent: that difference in style is exactly what the report should explain.
Needs `pip install transformers` (optional dependency) and internet access for the weights.
"""
from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from src.data.captioning import build_caption_data
from src.data.captions import normalize_caption
from src.data.cub import open_rgb
from src.evaluation.caption_metrics import caption_metrics
from src.utils import ensure_dir, get_device, save_json


@torch.no_grad()
def benchmark_hf_captioner(cfg: dict, model_name: str, out_dir: str, split: str = "test", batch_size: int = 16,
                           beam: int = 3, max_new_tokens: int = 30, limit: int | None = None) -> dict:
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = get_device(cfg.get("device", "auto"))
    data = build_caption_data({**cfg, "data": {**cfg["data"], "num_workers": 0}})
    ds = data["datasets"][split]
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device).eval()

    idxs = ds.indices[:limit] if limit else ds.indices
    hyps, refs = [], []
    for s in tqdm(range(0, len(idxs), batch_size), desc=f"benchmark {model_name}"):
        chunk = idxs[s:s + batch_size]
        images = [open_rgb(ds.ds[i]["image"]) for i in chunk]
        inputs = processor(images=images, return_tensors="pt").to(device)
        out = model.generate(**inputs, num_beams=beam, max_new_tokens=max_new_tokens)
        for i, text in zip(chunk, processor.batch_decode(out, skip_special_tokens=True)):
            hyps.append(normalize_caption(text))  # same normalisation as our references
            refs.append(ds.references(i))
    m = caption_metrics(hyps, refs)
    m.update({"model": model_name, "split": split, "beam_size": beam})
    out = ensure_dir(out_dir)
    save_json(m, Path(out) / f"{split}_metrics.json")
    save_json([{"generated": h, "references": r} for h, r in zip(hyps, refs)], Path(out) / f"{split}_captions.json")
    return m

"""Run a classifier over a dataloader and compute the full metric suite."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.evaluation.metrics import classification_metrics, confusion, most_confused_pairs, per_class_report
from src.utils import ensure_dir, save_json


@torch.no_grad()
def predict_loader(model, loader, device, amp: bool = False, desc: str = "predict"):
    """Return (y_true, probs) as numpy arrays and the average cross-entropy loss."""
    model.eval()
    probs_all, y_all, loss_sum, n = [], [], 0.0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        n += y.numel()
        probs_all.append(logits.float().softmax(1).cpu().numpy())
        y_all.append(y.cpu().numpy())
    return np.concatenate(y_all), np.concatenate(probs_all), loss_sum / max(n, 1)


def evaluate_model(model, loader, device, class_names: list[str], out_dir: str | Path | None = None,
                   amp: bool = False, tag: str = "eval") -> dict:
    """Full evaluation. If out_dir is given, also writes metrics / report / confusion JSON files."""
    y_true, probs, loss = predict_loader(model, loader, device, amp, desc=tag)
    nc = len(class_names)
    y_pred = probs.argmax(1)
    metrics = classification_metrics(y_true, probs, nc)
    metrics["loss"] = loss
    cm = confusion(y_true, y_pred, nc)
    result = {"metrics": metrics, "y_true": y_true, "y_pred": y_pred, "probs": probs, "confusion": cm}
    if out_dir is not None:
        out = ensure_dir(out_dir)
        save_json(metrics, out / f"{tag}_metrics.json")
        save_json(per_class_report(y_true, y_pred, class_names), out / f"{tag}_per_class_report.json")
        save_json(most_confused_pairs(cm, class_names), out / f"{tag}_most_confused.json")
        np.save(out / f"{tag}_confusion.npy", cm)
    return result

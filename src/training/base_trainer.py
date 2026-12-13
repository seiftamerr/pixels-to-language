"""Template-method trainer shared by the Milestone 2 tasks (colorization, captioning).

The epoch loop, mixed precision, gradient clipping, LR schedule, early stopping, best-checkpoint
saving, history and tracker logging live here ONCE. A task subclass only says:
  * `param_groups()`  which parameters to optimise and at which learning rate,
  * `compute_loss(batch)` the training loss for one batch (+ extra values to log),
  * `validate()`      validation metrics (one of them, `monitor`, selects the best checkpoint),
  * `checkpoint_extra()` what else the checkpoint needs to be usable for inference.
(The Milestone 1 classification Trainer is left unchanged: it already has real results.)
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.training.tracking import Tracker
from src.training.trainer import build_scheduler
from src.utils import ensure_dir, save_json


@dataclass
class FitResult:
    best_score: float | None = None
    best_epoch: int = -1
    history: dict[str, list[float]] = field(default_factory=dict)
    seconds: float = 0.0
    checkpoint: str | None = None
    epochs_run: int = 0


class BaseTrainer(ABC):
    def __init__(self, model: nn.Module, loaders: dict, cfg: dict, device, tracker: Tracker, run_dir,
                 monitor: str, mode: str = "max"):
        self.model, self.loaders, self.cfg = model.to(device), loaders, cfg
        self.device, self.tracker, self.run_dir = device, tracker, ensure_dir(run_dir)
        self.t = cfg["train"]
        self.epochs = int(self.t.get("epochs", 20))
        self.amp = bool(self.t.get("amp", True)) and device.type == "cuda"
        self.clip = float(self.t.get("grad_clip", 1.0))
        self.monitor, self.mode = monitor, mode
        self.optimizer = self._build_optimizer()
        self.scheduler = build_scheduler(self.optimizer, self.t, self.epochs)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

    # ------------------------------------------------------------- hooks ---
    @abstractmethod
    def param_groups(self) -> list[dict]:
        """[{'params': [...], 'lr': float}, ...]; frozen parameters must be left out."""

    @abstractmethod
    def compute_loss(self, batch) -> tuple[torch.Tensor, dict]:
        """Training loss for one batch and a dict of extra floats to average over the epoch."""

    @abstractmethod
    def validate(self) -> dict:
        """Validation metrics. Must contain `self.monitor` and `loss`."""

    def checkpoint_extra(self) -> dict:
        return {}

    # -------------------------------------------------------------- loop ---
    def _build_optimizer(self):
        wd = float(self.t.get("weight_decay", 1e-4))
        groups = [g for g in self.param_groups() if g["params"]]
        name = self.t.get("optimizer", "adamw").lower()
        if name == "adamw":
            return torch.optim.AdamW(groups, weight_decay=wd)
        if name == "adam":
            return torch.optim.Adam(groups, weight_decay=wd)
        raise ValueError(f"Unknown optimizer {name!r}")

    def _params(self):
        return [p for g in self.optimizer.param_groups for p in g["params"]]

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        sums: dict[str, float] = {}
        n = 0
        for batch in tqdm(self.loaders["train"], desc=f"epoch {epoch + 1}/{self.epochs}", leave=False):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                loss, extra = self.compute_loss(batch)
            self.scaler.scale(loss).backward()
            if self.clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self._params(), self.clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            for k, v in {"loss": loss.item(), **extra}.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n += 1
        return {k: v / max(n, 1) for k, v in sums.items()}

    def _better(self, score: float, best: float | None) -> bool:
        return best is None or (score > best if self.mode == "max" else score < best)

    def fit(self, save_checkpoint: bool = True) -> FitResult:
        res = FitResult()
        best_path = self.run_dir / "best.pt"
        patience = int(self.t.get("early_stopping_patience", 0))
        bad, start = 0, time.time()
        for epoch in range(self.epochs):
            tr = self.train_epoch(epoch)
            val = self.validate()
            lr_now = self.optimizer.param_groups[-1]["lr"]
            self.scheduler.step()
            row = {**{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in val.items()},
                   "lr": lr_now}
            for k, v in row.items():
                res.history.setdefault(k, []).append(float(v))
            self.tracker.log({k.replace("_", "/", 1): v for k, v in row.items()}, step=epoch)
            print(f"[epoch {epoch + 1:>3}/{self.epochs}] " + " ".join(f"{k} {v:.4f}" for k, v in row.items()))

            score = val[self.monitor]
            if self._better(score, res.best_score):
                res.best_score, res.best_epoch, bad = float(score), epoch, 0
                if save_checkpoint:
                    self.save(best_path, epoch, val)
            else:
                bad += 1
                if patience and bad >= patience:
                    print(f"[early stopping] no improvement of {self.monitor} for {patience} epochs")
                    res.epochs_run = epoch + 1
                    break
            res.epochs_run = epoch + 1
        res.seconds = time.time() - start
        res.checkpoint = str(best_path) if save_checkpoint else None
        save_json({"history": res.history, "monitor": self.monitor, "best_score": res.best_score,
                   "best_epoch": res.best_epoch, "seconds": res.seconds, "epochs_run": res.epochs_run},
                  self.run_dir / "history.json")
        return res

    def save(self, path: Path, epoch: int, val: dict) -> None:
        torch.save({"model": self.model.state_dict(), "cfg": self.cfg, "epoch": epoch, "val_metrics": val,
                    **self.checkpoint_extra()}, path)

"""Generic supervised trainer for the classification task (Milestone 1).

Features: AdamW/SGD, cosine schedule with warm-up, label smoothing, mixed precision, gradient
clipping, optional two-phase transfer learning (frozen backbone -> fine-tune with a smaller
backbone learning rate), early stopping, best-checkpoint saving and tracker logging.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.evaluation.evaluate import predict_loader
from src.evaluation.metrics import classification_metrics
from src.training.tracking import Tracker
from src.utils import ensure_dir, save_json


@dataclass
class TrainResult:
    best_val_accuracy: float = 0.0
    best_epoch: int = -1
    history: dict[str, list[float]] = field(default_factory=dict)
    seconds: float = 0.0
    checkpoint: str | None = None
    epochs_run: int = 0


def build_optimizer(model, train_cfg: dict) -> torch.optim.Optimizer:
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    mult = float(train_cfg.get("backbone_lr_mult", 1.0))
    groups = [
        {"params": [p for p in model.encoder.parameters()], "lr": lr * mult},
        {"params": [p for p in model.head.parameters()], "lr": lr},
    ]
    name = train_cfg.get("optimizer", "adamw").lower()
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    raise ValueError(f"Unknown optimizer {name!r}")


def build_scheduler(optimizer, train_cfg: dict, epochs: int):
    warmup = int(train_cfg.get("warmup_epochs", 1))
    kind = train_cfg.get("scheduler", "cosine")

    def factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        if kind == "none":
            return 1.0
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress))) * 0.99 + 0.01

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class Trainer:
    def __init__(self, model, loaders: dict, class_names: list[str], cfg: dict, device, tracker: Tracker,
                 run_dir: str | Path):
        self.model, self.loaders, self.class_names = model.to(device), loaders, class_names
        self.cfg, self.device, self.tracker = cfg, device, tracker
        self.run_dir = ensure_dir(run_dir)
        t = cfg["train"]
        self.t = t
        self.epochs = int(t.get("epochs", 30))
        self.amp = bool(t.get("amp", True)) and device.type == "cuda"
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(t.get("label_smoothing", 0.0)))
        self.optimizer = build_optimizer(model, t)
        self.scheduler = build_scheduler(self.optimizer, t, self.epochs)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.freeze_epochs = int(t.get("freeze_backbone_epochs", 0))
        self.clip = float(t.get("grad_clip", 1.0))

    # ------------------------------------------------------------------ steps
    def _train_epoch(self, epoch: int) -> tuple[float, float]:
        self.model.train()
        frozen = epoch < self.freeze_epochs
        if frozen:  # keep BatchNorm statistics of the frozen backbone untouched
            self.model.encoder.eval()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in tqdm(self.loaders["train"], desc=f"epoch {epoch + 1}/{self.epochs}", leave=False):
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                logits = self.model(x)
                loss = self.criterion(logits.float(), y)
            self.scaler.scale(loss).backward()
            if self.clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
        return loss_sum / max(n, 1), correct / max(n, 1)

    def _validate(self) -> dict:
        y, probs, loss = predict_loader(self.model, self.loaders["val"], self.device, self.amp, desc="val")
        m = classification_metrics(y, probs, len(self.class_names))
        m["loss"] = loss
        return m

    # -------------------------------------------------------------------- fit
    def fit(self, save_checkpoint: bool = True) -> TrainResult:
        res = TrainResult(history={k: [] for k in
                                   ["train_loss", "train_acc", "val_loss", "val_acc", "val_f1_macro", "lr"]})
        best_path = self.run_dir / "best.pt"
        patience = int(self.t.get("early_stopping_patience", 0))
        bad_epochs, start = 0, time.time()
        if self.freeze_epochs > 0:
            self.model.set_backbone_trainable(False)

        for epoch in range(self.epochs):
            if epoch == self.freeze_epochs and self.freeze_epochs > 0:
                self.model.set_backbone_trainable(True)  # phase 2: fine-tune everything
            tr_loss, tr_acc = self._train_epoch(epoch)
            val = self._validate()
            lr_now = self.optimizer.param_groups[-1]["lr"]
            self.scheduler.step()

            for k, v in [("train_loss", tr_loss), ("train_acc", tr_acc), ("val_loss", val["loss"]),
                         ("val_acc", val["accuracy"]), ("val_f1_macro", val["f1_macro"]), ("lr", lr_now)]:
                res.history[k].append(float(v))
            self.tracker.log(
                {"train/loss": tr_loss, "train/acc": tr_acc, "val/loss": val["loss"], "val/acc": val["accuracy"],
                 "val/f1_macro": val["f1_macro"], "val/top5": val["top5_accuracy"], "lr": lr_now}, step=epoch)
            print(f"[epoch {epoch + 1:>3}/{self.epochs}] train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                  f"val loss {val['loss']:.3f} acc {val['accuracy']:.3f} f1 {val['f1_macro']:.3f}")

            if val["accuracy"] > res.best_val_accuracy:
                res.best_val_accuracy, res.best_epoch, bad_epochs = val["accuracy"], epoch, 0
                if save_checkpoint:
                    self._save(best_path, epoch, val)
            else:
                bad_epochs += 1
                if patience and bad_epochs >= patience and epoch >= self.freeze_epochs:
                    print(f"[early stopping] no val improvement for {patience} epochs")
                    break
            res.epochs_run = epoch + 1

        res.seconds = time.time() - start
        res.checkpoint = str(best_path) if save_checkpoint else None
        save_json({"history": res.history, "best_val_accuracy": res.best_val_accuracy, "best_epoch": res.best_epoch,
                   "seconds": res.seconds, "epochs_run": res.epochs_run}, self.run_dir / "history.json")
        return res

    def _save(self, path: Path, epoch: int, val_metrics: dict) -> None:
        torch.save({
            "model": self.model.state_dict(),
            "cfg": self.cfg,
            "class_names": self.class_names,
            "epoch": epoch,
            "val_metrics": val_metrics,
        }, path)

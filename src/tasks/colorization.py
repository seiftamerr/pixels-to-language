"""Colorization task (Task 2.1): train, evaluate, predict. Same function names as classification.py."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from src.data.color import AB_SCALE, l_ab_to_rgb
from src.data.colorization import build_colorization_loaders, colorization_transform, make_pair
from src.evaluation.colorization_metrics import ColorizationMeter
from src.models.loading import encoder_arch, encoder_arch_cfg
from src.models.unet import build_colorizer
from src.training.base_trainer import BaseTrainer
from src.training import tuning
from src.training.tracking import build_tracker
from src.utils import ensure_dir, get_device, save_json, seed_everything, with_overrides
from src.visualization import plots
from src.visualization.colorization import plot_colorization_grid


def run_dir_for(cfg: dict) -> Path:
    return Path(cfg.get("output_dir", "outputs/runs")) / cfg.get("experiment", "color")


def colour_loss(pred_ab, gt_ab, kind: str = "l1"):
    if kind == "l1":
        return F.l1_loss(pred_ab, gt_ab)
    if kind == "smooth_l1":
        return F.smooth_l1_loss(pred_ab, gt_ab, beta=0.05)
    if kind == "mse":
        return F.mse_loss(pred_ab, gt_ab)
    raise ValueError(f"Unknown colorization loss {kind!r} (l1 | smooth_l1 | mse)")


@torch.no_grad()
def run_colorizer(model, loader, device, amp: bool = False, keep: int = 0, baseline: bool = False):
    """Metrics over a loader (+ optionally the first `keep` examples for figures).

    baseline=True also scores the trivial "gray" prediction (a = b = 0) on the same images: the floor
    every colorizer must beat, and a reference for how much colour the model actually adds.
    """
    model.eval()
    meter, base = ColorizationMeter(), ColorizationMeter() if baseline else None
    examples, loss_sum, n = [], 0.0, 0
    for batch in loader:
        x, L, ab, rgb = (batch[k].to(device) for k in ("x", "L", "ab", "rgb"))
        with torch.autocast(device_type=device.type, enabled=amp):
            pred = model(x)
        pred = pred.float()
        loss_sum += F.l1_loss(pred, ab, reduction="sum").item() / pred[0].numel()
        n += x.size(0)
        pred_rgb = l_ab_to_rgb(L, pred)
        meter.update(pred_rgb, rgb, pred, ab, AB_SCALE)
        if base is not None:
            zero = torch.zeros_like(ab)
            base.update(l_ab_to_rgb(L, zero), rgb, zero, ab, AB_SCALE)
        if len(examples) < keep:
            gray = l_ab_to_rgb(L, torch.zeros_like(ab))
            for i in range(min(keep - len(examples), x.size(0))):
                examples.append({"gray": gray[i].cpu(), "pred": pred_rgb[i].cpu(), "gt": rgb[i].cpu()})
    m = meter.compute()
    m["loss"] = loss_sum / max(n, 1)
    return m, (base.compute() if base else None), examples


class ColorizationTrainer(BaseTrainer):
    def __init__(self, model, loaders, cfg, device, tracker, run_dir, enc_info: dict):
        self.loss_kind = cfg["train"].get("loss", "l1")
        self.enc_info = enc_info
        super().__init__(model, loaders, cfg, device, tracker, run_dir, monitor="psnr", mode="max")

    def param_groups(self):
        lr = float(self.t.get("lr", 1e-3))
        mult = float(self.t.get("encoder_lr_mult", 0.1))
        enc = [p for p in self.model.encoder.parameters() if p.requires_grad]
        return [{"params": enc, "lr": lr * mult}, {"params": self.model.decoder_parameters(), "lr": lr}]

    def compute_loss(self, batch):
        x, ab = batch["x"].to(self.device, non_blocking=True), batch["ab"].to(self.device, non_blocking=True)
        pred = self.model(x)
        return colour_loss(pred.float(), ab, self.loss_kind), {}

    def validate(self):
        m, _, _ = run_colorizer(self.model, self.loaders["val"], self.device, self.amp)
        return {k: m[k] for k in ("loss", "psnr", "ssim", "mae", "mae_ab", "colourfulness_ratio")}

    def checkpoint_extra(self):
        return {"task": "colorization", "encoder_arch": encoder_arch(self.enc_info)}


def train(cfg: dict, run_name: str | None = None) -> dict:
    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    bundle = build_colorization_loaders(cfg)
    model, enc_info = build_colorizer(cfg["model"])
    run_dir = ensure_dir(run_dir_for(cfg))
    run_name = run_name or cfg.get("experiment", "color")
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] {run_name}: encoder={enc_info} params={n_params / 1e6:.2f}M trainable={n_train / 1e6:.2f}M "
          f"device={device} | images train/val/test = "
          f"{[len(bundle['datasets'][s]) for s in ('train', 'val', 'test')]}")

    tracker = build_tracker(cfg.get("tracking"), run_dir)
    tracker.start(run_name, {**cfg, "n_params": n_params, "encoder_info": enc_info}, tags=cfg.get("tags"))
    trainer = ColorizationTrainer(model, bundle["loaders"], cfg, device, tracker, run_dir, enc_info)
    res = trainer.fit()

    ckpt = torch.load(res.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test, base, examples = run_colorizer(model, bundle["loaders"]["test"], device, trainer.amp, keep=12,
                                         baseline=True)
    summary = {"run": run_name, "task": "colorization", "encoder": enc_info, "best_val_psnr": res.best_score,
               "best_epoch": res.best_epoch, "epochs_run": res.epochs_run, "train_seconds": res.seconds,
               "n_params": n_params, "n_trainable": n_train, "checkpoint": res.checkpoint,
               "test": test, "test_gray_baseline": base,
               "dropped_grayscale_sources": {s: len(bundle["datasets"][s].dropped) for s in ("train", "val", "test")}}
    save_json(test, run_dir / "test_metrics.json")
    plot_colorization_grid(examples, run_dir / "test_examples.png", f"Colorization (test): {run_name}")
    plots.plot_metric_curves(res.history, [("train_loss", "val_loss"), ("val_psnr",), ("val_colourfulness_ratio",)],
                             run_dir / "curves.png", run_name)
    save_json(summary, run_dir / "summary.json")
    tracker.log_summary({"best_val_psnr": res.best_score, **{f"test/{k}": v for k, v in test.items()}})
    tracker.log_file(run_dir / "curves.png")
    tracker.log_file(run_dir / "test_examples.png")
    tracker.finish()
    return summary



def tune(cfg: dict, method: str = "optuna") -> dict:
    """Tune colorization hyperparameters using validation PSNR only."""
    tcfg = cfg["tuning"]
    seed_everything(cfg.get("seed", 42))

    # Build the dataset split once and reuse it across all trials.
    bundle = build_colorization_loaders(cfg)

    out_dir = ensure_dir(
        Path(tcfg.get("output_dir", "outputs/tuning"))
        / f"{cfg.get('experiment', 'colorization')}_{method}"
    )

    device = get_device(cfg.get("device", "auto"))
    group = f"tuning-{cfg.get('experiment', 'colorization')}-{method}"

    print("[tuning] Dataset sizes:",
          {s: len(bundle["datasets"][s]) for s in ("train", "val", "test")})
    print("[tuning] Objective: maximize validation PSNR")
    print("[tuning] Test split will NOT be evaluated.")

    def objective(params: dict, trial: int) -> float:
        trial_cfg = with_overrides(cfg, params)
        trial_cfg["train"]["epochs"] = int(tcfg.get("budget_epochs", 4))
        trial_cfg["train"]["early_stopping_patience"] = 0

        # Fresh model for every trial; same pretrained encoder checkpoint.
        model, enc_info = build_colorizer(trial_cfg["model"])

        trial_dir = ensure_dir(out_dir / f"trial_{trial}")
        tracker = build_tracker(trial_cfg.get("tracking"), trial_dir)

        tracker.start(
            f"{group}-trial-{trial}",
            {**trial_cfg, "trial": trial, "params": params},
            tags=trial_cfg.get("tags")
        )

        try:
            trainer = ColorizationTrainer(
                model, bundle["loaders"], trial_cfg,
                device, tracker, trial_dir, enc_info
            )

            # No checkpoint and no test evaluation during tuning.
            result = trainer.fit(save_checkpoint=False)

            if result.best_score is None:
                raise RuntimeError("Trial did not produce a validation PSNR score.")

            return float(result.best_score)

        finally:
            tracker.finish()

    strategy = tuning.build_strategy(
        method, tcfg, seed=cfg.get("seed", 42)
    )

    return tuning.run_search(strategy, objective, out_dir)

def load_model(checkpoint: str | Path, device):
    """Rebuild the architecture from the checkpoint alone (no Milestone 1 checkpoint, no weight download)."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    mcfg = {**cfg["model"], **encoder_arch_cfg(ckpt["encoder_arch"])}
    model, _ = build_colorizer(mcfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


def evaluate(checkpoint: str, split: str = "test", overrides: dict | None = None, out_dir: str | None = None) -> dict:
    device = get_device("auto")
    model, cfg = load_model(checkpoint, device)
    cfg = with_overrides(cfg, overrides or {})
    bundle = build_colorization_loaders(cfg)
    out = ensure_dir(out_dir or Path(checkpoint).parent)
    m, base, examples = run_colorizer(model, bundle["loaders"][split], device, keep=12, baseline=True)
    save_json({"model": m, "gray_baseline": base}, out / f"{split}_metrics.json")
    plot_colorization_grid(examples, out / f"{split}_examples.png", f"Colorization ({split})")
    return {"model": m, "gray_baseline": base}


@torch.no_grad()
def predict_image(checkpoint: str, image_path: str, out_path: str = "outputs/predict_colorized.png") -> dict:
    """Colorize one image. A colour input is converted to gray first and shown next to the original."""
    device = get_device("auto")
    model, cfg = load_model(checkpoint, device)
    size = cfg["data"].get("image_size", 224)
    img = Image.open(image_path).convert("RGB")
    rgb = colorization_transform(size, train=False)(img)
    item = make_pair(rgb)
    pred = model(item["x"].unsqueeze(0).to(device)).float()
    pred_rgb = l_ab_to_rgb(item["L"].unsqueeze(0).to(device), pred)[0].cpu()
    gray = l_ab_to_rgb(item["L"].unsqueeze(0), torch.zeros_like(item["ab"]).unsqueeze(0))[0]
    is_colour = float(item["ab"].abs().mean()) * AB_SCALE > 2.0  # a gray input has no ground truth
    plot_colorization_grid([{"gray": gray, "pred": pred_rgb, "gt": item["rgb"] if is_colour else None}],
                           out_path, "Colorization")
    Image.fromarray((pred_rgb.permute(1, 2, 0).numpy() * 255).round().astype("uint8")).save(
        str(Path(out_path).with_name(Path(out_path).stem + "_only.png")))
    return {"figure": str(out_path), "colorized": str(Path(out_path).with_name(Path(out_path).stem + "_only.png"))}


def compare_runs(run_dirs: list[str], out_dir: str | Path) -> list[dict]:
    from src.utils import load_json
    out = ensure_dir(out_dir)
    rows = []
    for d in run_dirs:
        s = load_json(Path(d) / "summary.json")
        rows.append({"name": Path(d).name, "encoder": s["encoder"].get("encoder"),
                     "encoder_source": s["encoder"].get("checkpoint") or s["encoder"].get("source"),
                     "trainable_M": s["n_trainable"] / 1e6, **{k: s["test"][k] for k in
                     ("psnr", "ssim", "mae", "mae_ab", "colourfulness_ratio")}})
    base = load_json(Path(run_dirs[0]) / "summary.json")["test_gray_baseline"]
    rows.append({"name": "gray baseline (a=b=0)", "encoder": "-", "encoder_source": "-", "trainable_M": 0.0,
                 **{k: base[k] for k in ("psnr", "ssim", "mae", "mae_ab", "colourfulness_ratio")}})
    save_json(rows, out / "colorization_comparison.json")
    plots.plot_model_comparison(rows, ["ssim", "colourfulness_ratio"], out / "colorization_comparison.png",
                                "Colorization: test-set comparison (PSNR/MAE in the JSON)", ylim=(0, 1.3))
    return rows

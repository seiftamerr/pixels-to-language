"""Classification task (Task 1.2): train, tune, evaluate, Grad-CAM, predict, compare.

This module is the glue between data, model, trainer, tracker and plots. The CLI only calls
the functions defined here, so a new task (colorization, captioning) can be added the same way.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.cub import build_dataloaders
from src.data.transforms import build_eval_transform
from src.evaluation.evaluate import evaluate_model
from src.models.classifier import build_classifier
from src.training.trainer import Trainer
from src.training.tracking import build_tracker
from src.training import tuning
from src.utils import (ensure_dir, get_by_path, get_device, load_json, save_json, seed_everything,
                       with_overrides)
from src.visualization import plots
from src.visualization.gradcam import collect_examples, plot_gradcam_grid


def run_dir_for(cfg: dict) -> Path:
    return Path(cfg.get("output_dir", "outputs/runs")) / cfg.get("experiment", "run")


# ------------------------------------------------------------------- train ---
def train(cfg: dict, run_name: str | None = None, group: str | None = None, save_checkpoint: bool = True,
          bundle: dict | None = None, run_dir: str | Path | None = None, final_test: bool = True) -> dict:
    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    bundle = bundle or build_dataloaders(cfg)
    class_names = bundle["class_names"]
    model = build_classifier(cfg["model"], len(class_names))
    run_dir = ensure_dir(run_dir or run_dir_for(cfg))
    run_name = run_name or cfg.get("experiment", "run")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] {run_name}: encoder={cfg['model']['encoder']} params={n_params / 1e6:.2f}M "
          f"classes={len(class_names)} device={device}")

    tracker = build_tracker(cfg.get("tracking"), run_dir)
    tracker.start(run_name, {**cfg, "n_params": n_params}, group=group, tags=cfg.get("tags"))
    trainer = Trainer(model, bundle["loaders"], class_names, cfg, device, tracker, run_dir)
    res = trainer.fit(save_checkpoint=save_checkpoint)

    summary = {"run": run_name, "best_val_accuracy": res.best_val_accuracy, "best_epoch": res.best_epoch,
               "train_seconds": res.seconds, "epochs_run": res.epochs_run, "n_params": n_params,
               "checkpoint": res.checkpoint}
    if final_test and save_checkpoint:
        # evaluate the BEST validation checkpoint on the untouched official test split
        ckpt = torch.load(res.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        test = evaluate_model(model, bundle["loaders"]["test"], device, class_names, run_dir, trainer.amp, "test")
        val = evaluate_model(model, bundle["loaders"]["val"], device, class_names, run_dir, trainer.amp, "val")
        summary["test"] = test["metrics"]
        summary["val"] = val["metrics"]
        plots.plot_confusion_matrix(test["confusion"], run_dir / "confusion_matrix_test.png")
    plots.plot_training_curves({run_name: res.history}, run_dir / "curves.png", f"{run_name}")
    save_json(summary, run_dir / "summary.json")
    tracker.log_summary({k: v for k, v in summary.items() if not isinstance(v, dict)})
    if summary.get("test"):
        tracker.log_summary({f"test/{k}": v for k, v in summary["test"].items()})
    tracker.log_file(run_dir / "curves.png")
    tracker.finish()
    return summary


# ------------------------------------------------------------------ tuning ---
def tune(cfg: dict, method: str) -> dict:
    """Hyperparameter search. The data bundle (and thus the split) is built ONCE and shared."""
    tcfg = cfg["tuning"]
    seed_everything(cfg.get("seed", 42))
    bundle = build_dataloaders(cfg)
    out_dir = ensure_dir(Path(tcfg.get("output_dir", "outputs/tuning")) / f"{cfg.get('experiment', 'tune')}_{method}")
    group = f"tuning-{cfg.get('experiment', 'tune')}-{method}"

    def objective(params: dict, trial: int) -> float:
        trial_cfg = with_overrides(cfg, params)
        trial_cfg["train"]["epochs"] = int(tcfg.get("budget_epochs", 8))
        trial_cfg["train"]["early_stopping_patience"] = 0
        # batch size lives under data.*: loaders must be rebuilt only if it changed
        b = bundle
        if "data.batch_size" in params or "data.augmentation" in params:
            b = build_dataloaders(trial_cfg)
        s = train(trial_cfg, run_name=f"{group}-t{trial}", group=group, save_checkpoint=False, bundle=b,
                  run_dir=out_dir / f"trial_{trial}", final_test=False)
        return s["best_val_accuracy"]

    strategy = tuning.build_strategy(method, tcfg, seed=cfg.get("seed", 42))
    return tuning.run_search(strategy, objective, out_dir)


def compare_tuning(result_dirs: list[str], out_dir: str | Path) -> list[dict]:
    summaries = [load_json(Path(d) / "results.json") for d in result_dirs]
    rows = tuning.compare_searches(summaries)
    out = ensure_dir(out_dir)
    save_json(rows, out / "tuning_comparison.json")
    plots.plot_tuning_comparison(summaries, out / "tuning_comparison.png")
    for s in summaries:
        plots.plot_tuning_param_effects(s, out / f"param_effects_{s['method']}.png")
    return rows


# ---------------------------------------------------------------- evaluate ---
def load_model(checkpoint: str | Path, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg, class_names = ckpt["cfg"], ckpt["class_names"]
    cfg = with_overrides(cfg, {"model.pretrained": False})  # weights come from the checkpoint
    model = build_classifier(cfg["model"], len(class_names))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, class_names


def evaluate(checkpoint: str, split: str = "test", overrides: dict | None = None, out_dir: str | None = None) -> dict:
    device = get_device("auto")
    model, cfg, class_names = load_model(checkpoint, device)
    cfg = with_overrides(cfg, overrides or {})
    bundle = build_dataloaders(cfg)
    out_dir = out_dir or Path(checkpoint).parent
    r = evaluate_model(model, bundle["loaders"][split], device, class_names, out_dir, False, split)
    plots.plot_confusion_matrix(r["confusion"], Path(out_dir) / f"confusion_matrix_{split}.png")
    return r["metrics"]


def gradcam(checkpoint: str, split: str = "test", n_correct: int = 6, n_wrong: int = 6,
            overrides: dict | None = None, out_dir: str | None = None) -> dict:
    device = get_device("auto")
    model, cfg, class_names = load_model(checkpoint, device)
    cfg = with_overrides(cfg, {**(overrides or {}), "data.num_workers": 0})
    bundle = build_dataloaders(cfg)
    out_dir = ensure_dir(out_dir or Path(checkpoint).parent / "gradcam")
    correct, wrong = collect_examples(model, bundle["loaders"][split], device, n_correct, n_wrong)
    name = Path(checkpoint).parent.name
    paths = {
        "correct": plot_gradcam_grid(model, correct, class_names, device, out_dir / f"{split}_correct.png",
                                     f"Grad-CAM, CORRECT predictions: {name}"),
        "wrong": plot_gradcam_grid(model, wrong, class_names, device, out_dir / f"{split}_wrong.png",
                                   f"Grad-CAM, most confident WRONG predictions: {name}"),
    }
    return paths


# ----------------------------------------------------------------- predict ---
@torch.no_grad()
def predict_image(checkpoint: str, image_path: str, topk: int = 5, with_gradcam: bool = False,
                  out_path: str | None = None) -> list[dict]:
    device = get_device("auto")
    model, cfg, class_names = load_model(checkpoint, device)
    tf = build_eval_transform(cfg["data"].get("image_size", 224))
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    probs = model(x).softmax(1)[0].cpu().numpy()
    top = probs.argsort()[::-1][:topk]
    result = [{"class": class_names[i], "probability": float(probs[i])} for i in top]
    if with_gradcam:
        item = {"x": x[0].cpu(), "true": int(top[0]), "pred": int(top[0]), "prob": float(probs[top[0]])}
        plot_gradcam_grid(model, [item], class_names, device, out_path or "outputs/predict_gradcam.png",
                          "Grad-CAM for the predicted class")
    return result


# ----------------------------------------------------------------- compare ---
def compare_runs(run_dirs: list[str], out_dir: str | Path) -> list[dict]:
    """Model comparison table + figures from finished runs (reads their summary/history JSON)."""
    out = ensure_dir(out_dir)
    rows, histories = [], {}
    for d in run_dirs:
        d = Path(d)
        s = load_json(d / "summary.json")
        h = load_json(d / "history.json")["history"]
        name = d.name
        histories[name] = h
        t = s.get("test") or {}
        if not t and (d / "test_metrics.json").exists():  # runs trained with final_test=False + `evaluate`
            t = load_json(d / "test_metrics.json")
        rows.append({
            "name": name,
            "params_M": s["n_params"] / 1e6,
            "train_minutes": s["train_seconds"] / 60,
            "best_epoch": s["best_epoch"],
            "val_accuracy": s["best_val_accuracy"],
            "accuracy": t.get("accuracy", float("nan")),
            "top5_accuracy": t.get("top5_accuracy", float("nan")),
            "precision_macro": t.get("precision_macro", float("nan")),
            "recall_macro": t.get("recall_macro", float("nan")),
            "f1_macro": t.get("f1_macro", float("nan")),
        })
    save_json(rows, out / "model_comparison.json")
    plots.plot_training_curves(histories, out / "curves_comparison.png", "From-scratch vs transfer learning")
    plots.plot_model_comparison(rows, ["accuracy", "top5_accuracy", "f1_macro"], out / "model_comparison.png",
                                "Test-set comparison")
    import csv
    with open(out / "model_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows

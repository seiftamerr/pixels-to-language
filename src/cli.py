"""Command line interface for every task.

Examples
--------
python -m src.cli eda       --config configs/eda.yaml
python -m src.cli train     --task classification --config configs/cls_scratch.yaml
python -m src.cli train     --task classification --config configs/cls_transfer.yaml --set train.lr=0.0005
python -m src.cli tune      --task classification --config configs/tune_cls.yaml --method both
python -m src.cli evaluate  --task classification --checkpoint outputs/runs/cls_transfer/best.pt --split test
python -m src.cli gradcam   --task classification --checkpoint outputs/runs/cls_transfer/best.pt
python -m src.cli predict   --task classification --checkpoint outputs/runs/cls_transfer/best.pt --image bird.jpg
python -m src.cli compare   --runs outputs/runs/cls_scratch outputs/runs/cls_transfer --out outputs/comparison
"""
from __future__ import annotations

import argparse
import json
import sys

from src.tasks import AVAILABLE_TASKS, PLANNED_TASKS
from src.utils import load_config


def _need_task(task: str):
    if task not in AVAILABLE_TASKS:
        hint = PLANNED_TASKS.get(task, f"unknown task. Available: {AVAILABLE_TASKS}")
        sys.exit(f"Task '{task}' is not available yet: {hint}")
    from src.tasks import classification  # Milestone 2: dispatch on `task` here

    return classification


def _overrides(args) -> dict:
    from src.utils import set_by_path
    import yaml

    d: dict = {}
    for item in args.set or []:
        k, v = item.split("=", 1)
        set_by_path(d, k, yaml.safe_load(v))
    flat = {}

    def walk(prefix, node):
        for k, v in node.items():
            if isinstance(v, dict):
                walk(f"{prefix}{k}.", v)
            else:
                flat[f"{prefix}{k}"] = v

    walk("", d)
    return flat


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp, config=True, task=True):
        if task:
            sp.add_argument("--task", default="classification", help="classification (M1); colorization, caption (M2)")
        if config:
            sp.add_argument("--config", required=True, help="path to a YAML config")
            sp.add_argument("--set", nargs="*", metavar="key=value", help="override config values (dotted keys)")

    sp = sub.add_parser("eda", help="Task 1.1: exploratory data analysis, cleaning, splits, augmentation figures")
    add_common(sp, task=False)

    sp = sub.add_parser("train", help="train a model")
    add_common(sp)
    sp.add_argument("--run-name", default=None)

    sp = sub.add_parser("tune", help="hyperparameter search (grid / random / optuna / both = grid+random)")
    add_common(sp)
    sp.add_argument("--method", choices=["grid", "random", "optuna", "both", "all"], default="both")

    sp = sub.add_parser("compare-tuning", help="compare finished searches (grid vs random ...)")
    sp.add_argument("--dirs", nargs="+", required=True, help="search output dirs containing results.json")
    sp.add_argument("--out", default="outputs/tuning_comparison")

    sp = sub.add_parser("evaluate", help="evaluate a checkpoint with the full metric suite")
    add_common(sp, config=False)
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--split", choices=["train", "val", "test"], default="test")
    sp.add_argument("--set", nargs="*", metavar="key=value", help="override config stored in the checkpoint")

    sp = sub.add_parser("gradcam", help="Grad-CAM for correct and wrong predictions")
    add_common(sp, config=False)
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--split", choices=["val", "test"], default="test")
    sp.add_argument("--n-correct", type=int, default=6)
    sp.add_argument("--n-wrong", type=int, default=6)
    sp.add_argument("--set", nargs="*", metavar="key=value")

    sp = sub.add_parser("predict", help="predict the species of one image")
    add_common(sp, config=False)
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--image", required=True)
    sp.add_argument("--topk", type=int, default=5)
    sp.add_argument("--gradcam", action="store_true", help="also save a Grad-CAM overlay")
    sp.add_argument("--out", default="outputs/predict_gradcam.png")

    sp = sub.add_parser("compare", help="model comparison table + figures from finished runs")
    sp.add_argument("--runs", nargs="+", required=True, help="run directories (with summary.json)")
    sp.add_argument("--out", default="outputs/comparison")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "eda":
        from src.data.eda import run_eda

        run_eda(load_config(args.config, args.set))

    elif args.command == "train":
        task = _need_task(args.task)
        cfg = load_config(args.config, args.set)
        print(json.dumps(task.train(cfg, run_name=args.run_name), indent=2, default=str))

    elif args.command == "tune":
        task = _need_task(args.task)
        cfg = load_config(args.config, args.set)
        methods = {"both": ["grid", "random"], "all": ["grid", "random", "optuna"]}.get(args.method, [args.method])
        dirs = []
        for m in methods:
            res = task.tune(cfg, m)
            print(f"[tune:{m}] best={res['best_score']} params={res['best_params']}")
            from pathlib import Path
            dirs.append(str(Path(cfg["tuning"].get("output_dir", "outputs/tuning")) / f"{cfg.get('experiment', 'tune')}_{m}"))
        if len(dirs) > 1:
            rows = task.compare_tuning(dirs, f"{cfg['tuning'].get('output_dir', 'outputs/tuning')}/comparison")
            print(json.dumps(rows, indent=2, default=str))

    elif args.command == "compare-tuning":
        task = _need_task("classification")
        print(json.dumps(task.compare_tuning(args.dirs, args.out), indent=2, default=str))

    elif args.command == "evaluate":
        task = _need_task(args.task)
        print(json.dumps(task.evaluate(args.checkpoint, args.split, _overrides(args)), indent=2))

    elif args.command == "gradcam":
        task = _need_task(args.task)
        print(json.dumps(task.gradcam(args.checkpoint, args.split, args.n_correct, args.n_wrong, _overrides(args)),
                         indent=2))

    elif args.command == "predict":
        task = _need_task(args.task)
        res = task.predict_image(args.checkpoint, args.image, args.topk, args.gradcam, args.out)
        for r in res:
            print(f"{r['probability']:.3f}  {r['class']}")

    elif args.command == "compare":
        task = _need_task("classification")
        print(json.dumps(task.compare_runs(args.runs, args.out), indent=2, default=str))


if __name__ == "__main__":
    main()

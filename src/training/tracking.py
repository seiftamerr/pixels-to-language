"""Experiment tracking (Strategy pattern).

Every run is ALWAYS logged to a local JSONL file (so you can export/plot it for the report even
if W&B is unavailable) and, if enabled, also to Weights & Biases. Adding MLflow later means
adding one more Tracker subclass; the trainer does not change.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.utils import ensure_dir, save_json


class Tracker(ABC):
    @abstractmethod
    def start(self, run_name: str, config: dict, group: str | None = None, tags: list[str] | None = None) -> None: ...

    @abstractmethod
    def log(self, metrics: dict[str, float], step: int) -> None: ...

    @abstractmethod
    def log_summary(self, summary: dict[str, Any]) -> None: ...

    def log_file(self, path: str | Path) -> None:  # optional
        pass

    @abstractmethod
    def finish(self) -> None: ...


class JsonlTracker(Tracker):
    """Local, dependency-free tracker: config.json + metrics.jsonl + summary.json in the run dir."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = ensure_dir(run_dir)
        self._fh = None
        self._summary: dict = {}

    def start(self, run_name, config, group=None, tags=None):
        save_json({"run_name": run_name, "group": group, "tags": tags, "config": config, "started": time.time()},
                  self.run_dir / "config.json")
        self._fh = open(self.run_dir / "metrics.jsonl", "w", encoding="utf-8")

    def log(self, metrics, step):
        if self._fh:
            self._fh.write(json.dumps({"step": step, **metrics}) + "\n")
            self._fh.flush()

    def log_summary(self, summary):
        # kept apart from the task's own summary.json; repeated calls are merged, not overwritten
        self._summary.update(summary)
        save_json(self._summary, self.run_dir / "tracker_summary.json")

    def finish(self):
        if self._fh:
            self._fh.close()
            self._fh = None


class WandbTracker(Tracker):
    def __init__(self, project: str, entity: str | None = None, mode: str = "online"):
        self.project, self.entity, self.mode = project, entity, mode
        self.run = None

    def start(self, run_name, config, group=None, tags=None):
        import wandb

        self.run = wandb.init(project=self.project, entity=self.entity, name=run_name, config=config,
                              group=group, tags=tags, mode=self.mode, reinit=True)

    def log(self, metrics, step):
        if self.run is not None:
            self.run.log(metrics, step=step)

    def log_summary(self, summary):
        if self.run is not None:
            for k, v in summary.items():
                self.run.summary[k] = v

    def log_file(self, path):
        if self.run is not None and Path(path).exists():
            self.run.save(str(path), policy="now")

    def finish(self):
        if self.run is not None:
            self.run.finish()
            self.run = None


class CompositeTracker(Tracker):
    def __init__(self, trackers: list[Tracker]):
        self.trackers = trackers

    def start(self, *a, **k):
        [t.start(*a, **k) for t in self.trackers]

    def log(self, *a, **k):
        [t.log(*a, **k) for t in self.trackers]

    def log_summary(self, *a, **k):
        [t.log_summary(*a, **k) for t in self.trackers]

    def log_file(self, *a, **k):
        [t.log_file(*a, **k) for t in self.trackers]

    def finish(self):
        [t.finish() for t in self.trackers]


def build_tracker(tracking_cfg: dict | None, run_dir: str | Path) -> Tracker:
    """`tracking.backend`: wandb | none.  W&B problems never crash training (falls back to local)."""
    trackers: list[Tracker] = [JsonlTracker(run_dir)]
    cfg = tracking_cfg or {}
    if cfg.get("backend", "none") == "wandb":
        try:
            import wandb  # noqa: F401

            trackers.append(WandbTracker(cfg.get("project", "pixels-to-language"), cfg.get("entity"),
                                         cfg.get("mode", "online")))
        except ImportError:
            print("[tracking] wandb not installed -> logging locally only")
    return CompositeTracker(trackers)

"""Hyperparameter search strategies: Grid, Random (required) and Optuna/TPE (optional).

All strategies share one interface (`suggest` / `observe`) so `run_search` is written once and
the three methods are compared fairly (same objective, same budget per trial, same split).
Search-space keys are dotted config paths, e.g. "train.lr" or "model.dropout".
"""
from __future__ import annotations

import itertools
import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from src.utils import ensure_dir, save_json


@dataclass
class TrialResult:
    trial: int
    params: dict[str, Any]
    score: float
    seconds: float
    elapsed_total: float  # wall-clock since the search started (for "score vs time" curves)
    error: str | None = None


class SearchStrategy(ABC):
    name: str

    @abstractmethod
    def suggest(self) -> dict[str, Any] | None:
        """Next parameter set, or None when the search is finished."""

    def observe(self, params: dict[str, Any], score: float) -> None:
        """Feedback hook (only Bayesian strategies use it)."""

    def n_trials(self) -> int | None:
        return None


class GridSearch(SearchStrategy):
    name = "grid"

    def __init__(self, space: dict[str, list]):
        keys = list(space)
        self._combos = [dict(zip(keys, vals)) for vals in itertools.product(*[space[k] for k in keys])]
        self._i = 0

    def suggest(self):
        if self._i >= len(self._combos):
            return None
        self._i += 1
        return self._combos[self._i - 1]

    def n_trials(self):
        return len(self._combos)


def _sample(spec: dict, rng: random.Random):
    kind = spec["type"]
    if kind == "loguniform":
        return float(math.exp(rng.uniform(math.log(spec["low"]), math.log(spec["high"]))))
    if kind == "uniform":
        return float(rng.uniform(spec["low"], spec["high"]))
    if kind == "int":
        return int(rng.randint(spec["low"], spec["high"]))
    if kind == "choice":
        return rng.choice(spec["values"])
    raise ValueError(f"Unknown search-space type {kind!r}")


class RandomSearch(SearchStrategy):
    name = "random"

    def __init__(self, space: dict[str, dict], n_trials: int, seed: int = 0):
        self.space, self._n, self.rng, self._i = space, n_trials, random.Random(seed), 0

    def suggest(self):
        if self._i >= self._n:
            return None
        self._i += 1
        return {k: _sample(spec, self.rng) for k, spec in self.space.items()}

    def n_trials(self):
        return self._n


class OptunaSearch(SearchStrategy):
    """Optional: TPE sampler through Optuna's ask/tell interface."""

    name = "optuna"

    def __init__(self, space: dict[str, dict], n_trials: int, seed: int = 0):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.space, self._n, self._i = space, n_trials, 0
        self.study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        self._trial = None

    def suggest(self):
        if self._i >= self._n:
            return None
        self._i += 1
        self._trial = self.study.ask()
        params = {}
        for k, s in self.space.items():
            if s["type"] == "loguniform":
                params[k] = self._trial.suggest_float(k, s["low"], s["high"], log=True)
            elif s["type"] == "uniform":
                params[k] = self._trial.suggest_float(k, s["low"], s["high"])
            elif s["type"] == "int":
                params[k] = self._trial.suggest_int(k, s["low"], s["high"])
            else:
                params[k] = self._trial.suggest_categorical(k, s["values"])
        return params

    def observe(self, params, score):
        if self._trial is not None:
            self.study.tell(self._trial, score)

    def n_trials(self):
        return self._n


def build_strategy(method: str, tuning_cfg: dict, seed: int = 0) -> SearchStrategy:
    if method == "grid":
        return GridSearch(tuning_cfg["grid"])
    n = int(tuning_cfg.get("n_trials", 8))
    if method == "random":
        return RandomSearch(tuning_cfg["random_space"], n, seed)
    if method == "optuna":
        return OptunaSearch(tuning_cfg["random_space"], n, seed)
    raise ValueError(f"Unknown tuning method {method!r} (grid | random | optuna)")


def run_search(strategy: SearchStrategy, objective: Callable[[dict, int], float], out_dir: str | Path) -> dict:
    """Run a search. `objective(params, trial_id) -> score` (higher is better)."""
    out = ensure_dir(out_dir)
    results: list[TrialResult] = []
    start = time.time()
    trial = 0
    while (params := strategy.suggest()) is not None:
        t0 = time.time()
        try:
            score, err = float(objective(params, trial)), None
        except Exception as e:  # a crashed trial must not kill the whole search
            score, err = float("nan"), repr(e)
            print(f"[{strategy.name}] trial {trial} failed: {err}")
        results.append(TrialResult(trial, params, score, time.time() - t0, time.time() - start, err))
        if err is None:
            strategy.observe(params, score)
        print(f"[{strategy.name}] trial {trial}: score={score:.4f} params={params}")
        trial += 1

    valid = [r for r in results if r.error is None and not math.isnan(r.score)]
    best = max(valid, key=lambda r: r.score) if valid else None
    summary = {
        "method": strategy.name,
        "n_trials": len(results),
        "best_score": best.score if best else None,
        "best_params": best.params if best else None,
        "best_trial": best.trial if best else None,
        "total_seconds": time.time() - start,
        "trials": [asdict(r) for r in results],
    }
    save_json(summary, out / "results.json")
    _write_csv(results, out / "results.csv")
    return summary


def _write_csv(results: list[TrialResult], path: Path) -> None:
    import csv

    keys = sorted({k for r in results for k in r.params})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trial", *keys, "score", "seconds", "error"])
        for r in results:
            w.writerow([r.trial, *[r.params.get(k) for k in keys], r.score, f"{r.seconds:.1f}", r.error or ""])


def compare_searches(summaries: list[dict]) -> list[dict]:
    """Rows for the 'grid vs random vs optuna' comparison table."""
    rows = []
    for s in summaries:
        scores = [t["score"] for t in s["trials"] if t["error"] is None]
        first_best = None
        for t in s["trials"]:
            if t["error"] is None and t["score"] == s["best_score"]:
                first_best = t["trial"] + 1
                break
        rows.append({
            "method": s["method"],
            "n_trials": s["n_trials"],
            "best_score": s["best_score"],
            "mean_score": sum(scores) / len(scores) if scores else None,
            "trial_of_best": first_best,
            "total_minutes": s["total_seconds"] / 60,
            "best_params": s["best_params"],
        })
    return rows

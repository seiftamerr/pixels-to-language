"""Task implementations: classification (M1), colorization and captioning (M2).

Each task module exposes the same functions (train / evaluate / predict_image / compare_runs), so
the CLI dispatches on the task name only.
"""
import importlib

TASK_MODULES = {
    "classification": "src.tasks.classification",
    "colorization": "src.tasks.colorization",
    "caption": "src.tasks.captioning",
}
AVAILABLE_TASKS = list(TASK_MODULES)
PLANNED_TASKS: dict[str, str] = {}


def get_task(name: str):
    if name not in TASK_MODULES:
        raise KeyError(f"Unknown task {name!r}. Available: {AVAILABLE_TASKS}")
    return importlib.import_module(TASK_MODULES[name])

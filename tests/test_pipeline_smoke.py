"""End-to-end smoke test on SYNTHETIC data: EDA -> train -> evaluate -> Grad-CAM -> predict -> tune -> compare.

It proves the whole pipeline runs and that the model actually learns (accuracy above chance).
It does NOT prove results on real CUB; run the real configs on Kaggle/Colab for that.
"""
import pytest

pytest.importorskip("torch")
pytest.importorskip("datasets")

from src.tasks import classification  # noqa: E402
from src.utils import with_overrides  # noqa: E402


def base_cfg(tmp_path):
    return {
        "experiment": "smoke", "seed": 0, "device": "cpu", "output_dir": str(tmp_path / "runs"),
        "data": {"source": "synthetic", "synthetic_classes": 5, "synthetic_per_class": 16, "image_size": 64,
                 "val_fraction": 0.25, "split_dir": str(tmp_path / "splits"), "batch_size": 16,
                 "num_workers": 0, "augmentation": "light"},
        "model": {"encoder": "scratch_cnn", "encoder_args": {"width": 8, "blocks": [1, 1, 1, 1]}, "dropout": 0.1},
        "train": {"epochs": 6, "optimizer": "adamw", "lr": 0.01, "weight_decay": 0.01, "scheduler": "cosine",
                  "warmup_epochs": 1, "label_smoothing": 0.0, "amp": False, "early_stopping_patience": 0},
        "tracking": {"backend": "none"},
        "eda": {"output_dir": str(tmp_path / "eda"), "max_images": None, "fix_typos": True},
        "tuning": {"output_dir": str(tmp_path / "tuning"), "budget_epochs": 2, "n_trials": 2,
                   "grid": {"train.lr": [0.01, 0.003]},
                   "random_space": {"train.lr": {"type": "loguniform", "low": 0.001, "high": 0.02}}},
    }


def test_eda_runs_and_cleans_captions(tmp_path):
    from src.data.eda import run_eda

    stats = run_eda(base_cfg(tmp_path))
    assert stats["n_classes"] == 5
    assert stats["colour_modes"].get("L", 0) > 0                       # grayscale images detected
    assert stats["captions"]["probable_typos_found"] >= 1               # 'wiht' found
    assert stats["captions"]["clean_captions_train"] < stats["captions"]["raw_captions_train"]
    for f in ["class_distribution.png", "samples.png", "image_stats.png", "caption_stats.png",
              "augmentation_examples.png", "findings.md", "captions_clean_train.jsonl"]:
        assert (tmp_path / "eda" / f).exists(), f


def test_full_pipeline(tmp_path):
    cfg = base_cfg(tmp_path)
    s = classification.train(cfg)
    assert s["test"]["accuracy"] > 0.35, s["test"]          # chance = 0.2 with 5 classes
    run = tmp_path / "runs" / "smoke"
    for f in ["best.pt", "history.json", "summary.json", "metrics.jsonl", "curves.png", "test_metrics.json",
              "confusion_matrix_test.png"]:
        assert (run / f).exists(), f

    m = classification.evaluate(str(run / "best.pt"), "val", {"data.num_workers": 0})
    assert 0 <= m["accuracy"] <= 1 and "f1_macro" in m

    paths = classification.gradcam(str(run / "best.pt"), "test", 3, 3)
    assert paths["correct"] and (run / "gradcam" / "test_correct.png").exists()

    from PIL import Image
    Image.new("RGB", (80, 60), (200, 30, 30)).save(tmp_path / "bird.jpg")
    pred = classification.predict_image(str(run / "best.pt"), str(tmp_path / "bird.jpg"), 3, True,
                                        str(tmp_path / "cam.png"))
    assert len(pred) == 3 and abs(sum(p["probability"] for p in pred)) <= 1.0 + 1e-6
    assert (tmp_path / "cam.png").exists()


def test_tuning_and_comparison(tmp_path):
    cfg = base_cfg(tmp_path)
    grid = classification.tune(cfg, "grid")
    rnd = classification.tune(cfg, "random")
    assert grid["n_trials"] == 2 and rnd["n_trials"] == 2
    rows = classification.compare_tuning([str(tmp_path / "tuning" / "smoke_grid"),
                                          str(tmp_path / "tuning" / "smoke_random")], tmp_path / "cmp")
    assert {r["method"] for r in rows} == {"grid", "random"}
    assert (tmp_path / "cmp" / "tuning_comparison.png").exists()


def test_compare_runs_scratch_vs_other(tmp_path):
    a = with_overrides(base_cfg(tmp_path), {"experiment": "run_a"})
    b = with_overrides(base_cfg(tmp_path), {"experiment": "run_b", "model.encoder_args.residual": False})
    classification.train(a)
    classification.train(b)
    rows = classification.compare_runs([str(tmp_path / "runs" / "run_a"), str(tmp_path / "runs" / "run_b")],
                                       tmp_path / "comparison")
    assert len(rows) == 2 and (tmp_path / "comparison" / "model_comparison.png").exists()

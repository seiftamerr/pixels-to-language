from src.training import tuning
from src.utils import with_overrides


def test_grid_enumerates_all_combinations():
    g = tuning.GridSearch({"train.lr": [1e-3, 1e-4], "model.dropout": [0.1, 0.5, 0.7]})
    combos = []
    while (p := g.suggest()) is not None:
        combos.append(p)
    assert len(combos) == 6 == g.n_trials()
    assert len({tuple(sorted(c.items())) for c in combos}) == 6


def test_random_search_respects_ranges_and_seed():
    space = {"train.lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2},
             "model.dropout": {"type": "uniform", "low": 0.1, "high": 0.6},
             "data.batch_size": {"type": "choice", "values": [16, 32]}}
    a = tuning.RandomSearch(space, 20, seed=1)
    b = tuning.RandomSearch(space, 20, seed=1)
    pa = [a.suggest() for _ in range(20)]
    pb = [b.suggest() for _ in range(20)]
    assert pa == pb and a.suggest() is None
    for p in pa:
        assert 1e-4 <= p["train.lr"] <= 1e-2 and 0.1 <= p["model.dropout"] <= 0.6
        assert p["data.batch_size"] in (16, 32)


def test_run_search_survives_failing_trials_and_reports_best(tmp_path):
    def objective(params, trial):
        if trial == 1:
            raise RuntimeError("boom")
        return params["x"] * 0.1

    res = tuning.run_search(tuning.GridSearch({"x": [1, 2, 3]}), objective, tmp_path)
    assert res["n_trials"] == 3 and res["best_params"] == {"x": 3}
    assert res["trials"][1]["error"] is not None
    assert (tmp_path / "results.json").exists() and (tmp_path / "results.csv").exists()
    rows = tuning.compare_searches([res])
    assert rows[0]["best_score"] == res["best_score"]


def test_with_overrides_does_not_mutate_original():
    cfg = {"train": {"lr": 1}, "model": {"dropout": 0.3}}
    new = with_overrides(cfg, {"train.lr": 5, "data.batch_size": 8})
    assert cfg == {"train": {"lr": 1}, "model": {"dropout": 0.3}}
    assert new["train"]["lr"] == 5 and new["data"]["batch_size"] == 8

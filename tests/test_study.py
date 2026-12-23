"""Tests du benchmark et de l'étude de bout en bout."""

from __future__ import annotations

import json

import pytest
import torch

import study
from benchmark import break_even_options, find_equivalent_paths
from heston import sample_parameters
from monte_carlo import monte_carlo

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_equivalent_paths_reach_the_requested_precision():
    p = sample_parameters(200, torch.Generator(DEVICE).manual_seed(0), DEVICE)
    reference = monte_carlo(p, 60_000, seed=1)
    out = find_equivalent_paths(p, reference, {"price": 0.05}, path_grid=(100, 400, 1_600, 6_400))
    check = monte_carlo(p, out["n_paths"], seed=77)
    rmse = float((check["price"] - reference["price"]).pow(2).mean().sqrt())
    assert rmse == pytest.approx(0.05, rel=0.35)


def test_unreachable_precision_returns_none():
    p = sample_parameters(20, torch.Generator(DEVICE).manual_seed(0), DEVICE)
    reference = monte_carlo(p, 5_000, seed=1)
    assert find_equivalent_paths(p, reference, {"price": 1e-9}, path_grid=(100, 200))["n_paths"] is None


def test_break_even():
    assert break_even_options(10.0, 1e-3, 5e-4) == 20_000
    assert break_even_options(10.0, 1e-4, 5e-4) is None


def test_quick_study_runs_on_cpu_and_leaves_published_results_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(study, "QUICK", study.TINY)
    summary = study.run_study(quick=True)
    assert [f.name for f in tmp_path.iterdir()] == ["quick_results"]
    out = tmp_path / "quick_results"
    saved = json.loads((out / "results_summary.json").read_text(encoding="utf-8"))
    assert saved["config"]["quick"] is True
    kinds = {(g["kind"], g["control"], g["n_paths"]) for g in summary["grid"]}
    assert kinds == {(k, c, m) for k in ("valeur", "diff") for c in ("conditional", "exact") for m in (1, 50)} | {
        ("valeur", "none", 1), ("diff", "none", 1)
    }
    assert set(summary["final"]) == {"valeur", "diff"}
    assert {"nn", "monte_carlo", "bound"} <= set(summary["benchmark"]["rmse"])
    for name in ("study", "sensitivities", "schemes", "benchmark"):
        assert (out / f"{name}.png").stat().st_size > 10_000

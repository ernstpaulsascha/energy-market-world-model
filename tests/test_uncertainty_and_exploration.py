"""Unit tests for Day 6 statistical/epistemic uncertainty and Layer 3 UCB exploration."""

import json
import math
from pathlib import Path

from src.eval.uncertainty import (
    compute_uncertainty_calibration,
    run_multi_model_uncertainty,
)
from src.exploration.ucb_search import (
    build_scenario_grid,
    run_ucb_benchmark,
    save_ucb_artifacts,
)
from src.simulation.rollout import get_event_by_id


def test_multi_model_statistical_and_epistemic_uncertainty(tmp_path: Path) -> None:
    cache_path = tmp_path / "unc.sqlite"
    ev1 = get_event_by_id("2023_02_eu_ru_diesel_ban")
    ev2 = get_event_by_id("2023_09_ru_diesel_ban")

    _, d1 = run_multi_model_uncertainty(
        ev1,
        model_aliases=("mock", "mock-alt"),
        seeds=(0, 1, 2),
        horizon_weeks=4,
        cache_path=cache_path,
    )
    _, d2 = run_multi_model_uncertainty(
        ev2,
        model_aliases=("mock", "mock-alt"),
        seeds=(0, 1, 2),
        horizon_weeks=4,
        cache_path=cache_path,
    )

    for d in (d1, d2):
        assert d.models == ["mock", "mock-alt"]
        assert d.seeds == [0, 1, 2]
        assert len(d.weekly_wti_mean) == 5
        assert d.wti_end_stat_std > 0.0
        assert d.wti_end_epistemic_std > 0.0
        # Exact variance decomposition identity: total^2 == stat^2 + epistemic^2
        assert math.isclose(
            d.wti_end_total_std ** 2,
            d.wti_end_stat_std ** 2 + d.wti_end_epistemic_std ** 2,
            rel_tol=1e-3,
            abs_tol=1e-3,
        )
        assert d.ensemble_wti_rmse_usd is not None and d.ensemble_wti_rmse_usd >= 0.0

    cal = compute_uncertainty_calibration([d1, d2])
    assert cal["n_events"] == 2
    assert cal["mean_epistemic_std_wti"] is not None


def test_ucb_24_scenario_grid_and_discovery_benchmark(tmp_path: Path) -> None:
    grid = build_scenario_grid()
    assert len(grid) == 24
    assert len({s.scenario_id for s in grid}) == 24
    assert {s.severity for s in grid} == {"mild", "moderate", "severe"}
    assert {s.framing for s in grid} == {"temporary", "permanent"}
    assert {s.inventory_regime for s in grid} == {"tight", "ample"}
    assert {s.crowding_regime for s in grid} == {"crowded", "neutral"}

    report = run_ucb_benchmark(
        model_aliases=("mock", "mock-alt"),
        seeds=(0, 1),
        horizon_weeks=4,
        budget=16,
        beta=1.5,
        n_mc_baseline=25,
        cache_path=tmp_path / "ucb.sqlite",
    )

    assert report.grid_size == 24
    assert report.budget == 16
    assert len(report.ucb_selected_order) == 16
    assert len(set(report.ucb_selected_order)) == 16
    assert len(report.top_fragility_regimes) == 5
    # UCB should beat random selection on Top-4 discovery recall AUC
    assert report.summary_metrics["ucb_auc_recall"] > report.summary_metrics["random_auc_recall"]
    # Crowded + tight regimes should rank among the top fragility discoveries
    top_ids = [e.scenario_id for e in report.top_fragility_regimes]
    assert any("tight" in sid and "crowded" in sid for sid in top_ids)

    json_p, md_p, png_p = save_ucb_artifacts(report, out_dir=tmp_path, tag="test")
    assert json_p.exists() and md_p.exists() and png_p.exists()
    assert png_p.stat().st_size > 1_000
    loaded = json.loads(json_p.read_text(encoding="utf-8"))
    assert loaded["budget"] == 16

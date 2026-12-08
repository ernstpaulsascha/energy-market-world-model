"""Integration test for Day 7 scripts/run_v1.py and --from-cache reproducibility gate."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_v1 import main as run_v1_main


def test_run_v1_end_to_end_and_from_cache_gate(tmp_path: Path) -> None:
    cache_path = tmp_path / "v1_test_cache.sqlite"
    out_dir = tmp_path / "reports_v1"

    # 1. Populate cache across 1 pre-2025 dev event + 1 post-cutoff 2025-2026 event + ablations + UCB
    run_v1_main(
        [
            "--backend",
            "mock",
            "--events",
            "2023_09_ru_diesel_ban",
            "2025_10_us_rosneft_lukoil_sanctions",
            "--seeds",
            "0",
            "1",
            "--horizon",
            "4",
            "--ucb-seeds",
            "0",
            "--ucb-horizon",
            "2",
            "--out-dir",
            str(out_dir),
            "--cache-path",
            str(cache_path),
            "--tag",
            "ci",
        ]
    )

    expected_files = [
        "fig1_trajectories_ci.png",
        "fig2_cot_flows_and_say_do_ci.png",
        "table1_benchmark_and_ablations_ci.md",
        "table1_benchmark_and_ablations_ci.csv",
        "table_say_do_ci.md",
        "fig3_uncertainty_and_ucb_ci.png",
        "ucb_exploration_ci.json",
        "ucb_exploration_ci.md",
        "ucb_discovery_curve_ci.png",
        "v1_summary_ci.json",
        "v1_report_ci.md",
        "last_run_manifest.json",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing expected v1 artifact: {fname}"
        assert fpath.stat().st_size > 100

    first_summary = json.loads((out_dir / "v1_summary_ci.json").read_text(encoding="utf-8"))
    assert "ablation_no_dossiers" in first_summary["metrics_by_variant"]
    assert "ablation_no_constraints" in first_summary["metrics_by_variant"]
    assert "simile_anon" in first_summary["metrics_by_variant"]
    assert first_summary["ucb_summary"] is not None

    # 2. Day 7 Gate: bare --from-cache replays from manifest with 0 cache misses & 0 API calls
    run_v1_main(
        [
            "--from-cache",
            "--out-dir",
            str(out_dir),
            "--cache-path",
            str(cache_path),
        ]
    )

    replayed_summary = json.loads((out_dir / "v1_summary_ci.json").read_text(encoding="utf-8"))
    for alias, stats in replayed_summary["client_stats"].items():
        assert stats["cache_misses"] == 0, f"Unexpected cache miss on replay for {alias}: {stats}"
        assert stats["api_calls"] == 0, f"Unexpected API call on replay for {alias}: {stats}"
        assert stats["cache_hits"] > 0

    assert replayed_summary["metrics_by_variant"] == first_summary["metrics_by_variant"]
    assert replayed_summary["ucb_summary"] == first_summary["ucb_summary"]

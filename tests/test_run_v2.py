"""Integration tests for Day 14 scripts/run_v2.py, presets, and --from-cache reproducibility gate."""

from __future__ import annotations

import json
import time
from pathlib import Path

from scripts.run_v2 import PRESET_DEFAULTS, main as run_v2_main


def test_run_v2_end_to_end_and_from_cache_gate(tmp_path: Path) -> None:
    cache_path = tmp_path / "v2_test_cache.sqlite"
    chronos_cache_path = tmp_path / "chronos_test_cache.json"
    out_dir = tmp_path / "reports_v2"

    # 1. Populate cache across 1 pre-2025 dev event + 1 post-cutoff 2025-2026 event
    #    (both present in frozen v1_summary_v1.json so v1 -> v2 comparison is exercised too!)
    run_v2_main(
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
            "--ucb-budget",
            "16",
            "--out-dir",
            str(out_dir),
            "--cache-path",
            str(cache_path),
            "--chronos-cache-path",
            str(chronos_cache_path),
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
        "v2_summary_ci.json",
        "rollouts_ci.json",
        "v2_report_ci.md",
        "last_run_manifest.json",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing expected v2 artifact: {fname}"
        assert fpath.stat().st_size > 100

    # Verify full raw rollout traces persisted with weekly states + champion reflections + trader rationales
    raw_rollouts = json.loads((out_dir / "rollouts_ci.json").read_text(encoding="utf-8"))
    assert "2023_09_ru_diesel_ban" in raw_rollouts["emwm_named"]
    sample_r = raw_rollouts["emwm_named"]["2023_09_ru_diesel_ban"]["mock"][0]
    assert len(sample_r["weekly_states"]) == 5
    assert len(sample_r["champion_actions"]["0"]) == 6
    assert len(sample_r["trader_actions"]["0"]) == 6

    first_summary = json.loads((out_dir / "v2_summary_ci.json").read_text(encoding="utf-8"))
    mv = first_summary["metrics_by_variant"]

    # All 5 model families + 3 v2 ablations + memorization audit + scale check present
    for required_var in (
        "emwm_ensemble",
        "emwm:mock",
        "emwm:mock-alt",
        "emwm:mock-third",
        "direct_ensemble",
        "arx_garch",
        "arx_garch_frozen_2021",
        "chronos",
        "rssm",
        "emwm_anon",
        "emwm_anon_ensemble",
        "emwm_seed0:mock",
        "emwm_seed0_ensemble",
        "direct_anon",
        "direct_anon_ensemble",
        "ablation_no_dossiers",
        "ablation_no_constraints",
        "ablation_no_seasonality",
        "scale_emwm:mock-alt",
        "scale_direct:mock-alt",
    ):
        assert required_var in mv, f"Missing variant in v2 summary: {required_var}"

    # Exact multi-seed parity: scale_model ('mock-alt') must match 'emwm:mock-alt' on every metric
    s_scale = {k: v for k, v in mv["scale_emwm:mock-alt"]["2025_10_us_rosneft_lukoil_sanctions"].items() if k != "model_name"}
    s_core = {k: v for k, v in mv["emwm:mock-alt"]["2025_10_us_rosneft_lukoil_sanctions"].items() if k != "model_name"}
    assert s_scale == s_core
    # Direct LLM uncertainty calibration populated alongside EMWM v2
    assert first_summary.get("direct_uncertainty_calibration") is not None

    # Two-sided 40-scenario UCB summary present with both-sides tracking
    assert first_summary["ucb_summary"] is not None
    assert "ucb_upside_top2_found" in first_summary["ucb_summary"]
    assert "ucb_downside_top2_found" in first_summary["ucb_summary"]

    # Quantitative JODI realized Say-Do error populated (not None)
    ens_ev = mv["emwm_ensemble"]["2023_09_ru_diesel_ban"]
    assert ens_ev["say_do_realized_error"] is not None

    # Table 1 markdown includes all v2 sections (1A-1H)
    t1_text = (out_dir / "table1_benchmark_and_ablations_ci.md").read_text(encoding="utf-8")
    assert "## 1A. Main 5-Family Model Benchmark" in t1_text
    assert "## 1B. Named vs. Anonymized Memorization Audit" in t1_text
    assert "## 1C. v2 Grounding, Constraint & Seasonality Ablation Progression" in t1_text
    assert "--no-seasonality" in t1_text
    assert "## 1E. Model-Scale Comparison" in t1_text
    assert "## 1F. Per-Event WTI & ULSD Crack-Spread" in t1_text
    assert "## 1G. Robustness, Ex-Outlier Sensitivity & Paired Statistical Significance" in t1_text
    assert "## 1H. Shock-Direction Symmetry Breakdown" in t1_text

    # Table 1 CSV uses clean delta_wti_rmse/delta_crack_rmse columns for 1B (not stuffed into wti_mae)
    import csv as _csv

    with (out_dir / "table1_benchmark_and_ablations_ci.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(_csv.DictReader(fh))
    mem_rows = [r for r in csv_rows if r["section"] == "1B_memorization_audit"]
    assert len(mem_rows) >= 2
    assert "delta_wti_rmse" in mem_rows[0] and mem_rows[0]["delta_wti_rmse"] != ""
    assert "delta_crack_rmse" in mem_rows[0] and mem_rows[0]["delta_crack_rmse"] != ""
    assert mem_rows[0].get("wti_mae", "") == ""
    assert any(r["section"] == "1G_significance" for r in csv_rows)
    assert any(r["section"] == "1H_shock_direction" for r in csv_rows)

    # Significance summary stored in JSON for all 5 baseline comparisons
    sig = first_summary.get("significance_summary")
    assert sig is not None
    for b_key in ("direct_ensemble", "arx_garch", "arx_garch_frozen_2021", "chronos", "rssm"):
        assert b_key in sig["pairwise"]
        assert sig["pairwise"][b_key]["n_pairs"] == 2

    # Report markdown includes CRPS, Spearman, early-budget UCB, and 4-baseline post-cutoff scorecard
    rep_text = (out_dir / "v2_report_ci.md").read_text(encoding="utf-8")
    assert "CRPS" in rep_text and "Spearman" in rep_text
    assert "Recall @ 4 / @ 8 / @ 12" in rep_text
    assert "Downside Top-2 Recall @ 8" in rep_text
    assert "/4` WTI" in rep_text

    # 2. Day 14 Gate: bare --from-cache replays from manifest in <10s with 0 misses & 0 API calls
    t0 = time.monotonic()
    run_v2_main(
        [
            "--from-cache",
            "--out-dir",
            str(out_dir),
            "--cache-path",
            str(cache_path),
            "--chronos-cache-path",
            str(chronos_cache_path),
        ]
    )
    replay_elapsed = time.monotonic() - t0
    assert replay_elapsed < 10.0, f"Cache replay took {replay_elapsed:.2f}s (expected <10s)"

    replayed_summary = json.loads((out_dir / "v2_summary_ci.json").read_text(encoding="utf-8"))
    for alias, stats in replayed_summary["client_stats"].items():
        assert stats["cache_misses"] == 0, f"Unexpected cache miss on replay for {alias}: {stats}"
        assert stats["api_calls"] == 0, f"Unexpected API call on replay for {alias}: {stats}"
        assert stats["cache_hits"] > 0

    assert replayed_summary["metrics_by_variant"] == first_summary["metrics_by_variant"]
    assert replayed_summary["ucb_summary"] == first_summary["ucb_summary"]


def test_rtx_5090_preset_definitions_match_models_yaml() -> None:
    from src.llm.client import load_model_config

    p5090 = PRESET_DEFAULTS["5090"]
    assert len(p5090["models"]) == 3
    assert p5090["scale_model"] == "qwen2.5-32b-5090"
    assert p5090["seeds"] == [0, 1, 2]
    assert p5090["ucb_seeds"] == [0, 1]
    assert p5090["tag"] == "v2"

    for alias in list(p5090["models"]) + [p5090["scale_model"]]:
        cfg = load_model_config(alias)
        assert cfg.prompt_style == "v2"
        assert cfg.cache_path == "data/cache/llm_cache_v2.sqlite"
        assert cfg.max_tokens == 220
        assert cfg.extra_body["options"]["num_ctx"] == 4096

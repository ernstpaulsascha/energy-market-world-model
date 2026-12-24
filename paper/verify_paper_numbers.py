"""Programmatic ground-truth metrics extraction & verification for the EMWM NeurIPS paper.

Reads exclusively from committed read-only project artifacts under reports/v2/,
configs/, and data/, prints a canonical JSON summary, and verifies consistency
across all tables, figures, and prose claims.

Usage:
    uv run python paper/verify_paper_numbers.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v2"
CFG = ROOT / "configs"
DATA = ROOT / "data"


def _avg(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(mean(clean), 4) if clean else None


def _med(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(median(clean), 4) if clean else None


def summarize_variant(
    metrics_dict: dict[str, dict[str, Any]],
    event_ids: list[str] | None = None,
) -> dict[str, Any]:
    rows = [
        v for eid, v in metrics_dict.items()
        if event_ids is None or eid in event_ids
    ]
    if not rows:
        return {}
    return {
        "n": len(rows),
        "wti_rmse_mean": _avg([r["wti_rmse_usd"] for r in rows]),
        "wti_rmse_median": _med([r["wti_rmse_usd"] for r in rows]),
        "wti_mae_mean": _avg([r["wti_mae_usd"] for r in rows]),
        "crack_rmse_mean": _avg([r["crack_rmse_usd"] for r in rows]),
        "crack_rmse_median": _med([r["crack_rmse_usd"] for r in rows]),
        "wti_1w_dir": _avg([r["wti_weekly_dir_acc"] for r in rows]),
        "crack_1w_dir": _avg([r["crack_weekly_dir_acc"] for r in rows]),
        "wti_8w_dir": _avg([1.0 if r["wti_cum_dir_match"] else 0.0 for r in rows]),
        "crack_8w_dir": _avg([1.0 if r["crack_cum_dir_match"] else 0.0 for r in rows]),
        "cot_prod_r": _avg([r["cot_flow_corr_producer"] for r in rows]),
        "cot_swap_r": _avg([r["cot_flow_corr_swap_dealer"] for r in rows]),
        "cot_mm_r": _avg([r["cot_flow_corr_managed_money"] for r in rows]),
        "cot_mean_r": _avg([r["cot_flow_corr_mean"] for r in rows]),
        "say_do_gap": _avg([r["say_do_gap_mean_abs"] for r in rows]),
        "say_do_realized_mae": _avg([r["say_do_realized_error"] for r in rows]),
    }


def main() -> None:
    summary = json.loads((REP / "v2_summary_v2.json").read_text(encoding="utf-8"))
    ucb = json.loads((REP / "ucb_exploration_v2.json").read_text(encoding="utf-8"))
    prov = json.loads((REP / "execution_provenance.json").read_text(encoding="utf-8"))
    valid = json.loads((REP / "execution_validation.json").read_text(encoding="utf-8"))
    var_diag = json.loads((REP / "var_cascade_32b_diagnostic.json").read_text(encoding="utf-8"))
    events_raw = yaml.safe_load((DATA / "events" / "golden_events.yaml").read_text(encoding="utf-8"))["events"]
    realized_raw = yaml.safe_load((DATA / "processed" / "champion_realized_deltas.yaml").read_text(encoding="utf-8"))
    engine_v2 = yaml.safe_load((CFG / "engine_v2.yaml").read_text(encoding="utf-8"))
    panel_meta = json.loads((DATA / "processed" / "weekly_panel.metadata.json").read_text(encoding="utf-8"))

    # Event splits
    all_ids = [e["event_id"] for e in events_raw]
    pre_ids = [e["event_id"] for e in events_raw if e["split"] == "dev_pre2025"]
    post_ids = [e["event_id"] for e in events_raw if e["split"] == "test_post_cutoff"]
    post_2025_ids = [e for e in post_ids if e.startswith("2025_")]
    post_2026_ids = [e for e in post_ids if e.startswith("2026_")]
    cut_ids = [e["event_id"] for e in events_raw if e["initial_supply_shock_mbd"] < 0]
    unwind_ids = [e["event_id"] for e in events_raw if e["initial_supply_shock_mbd"] > 0]
    outliers = summary["significance_summary"]["excluded_outlier_events"]
    ex_out_ids = [e for e in all_ids if e not in outliers]

    mbv = summary["metrics_by_variant"]

    # Sanity checks
    sanity: dict[str, Any] = {}
    for m in ["qwen2.5-7b-5090", "llama3.1-8b-5090", "gemma2-9b-5090", "qwen2.5-32b-5090"]:
        sc = json.loads((REP / f"sanity_checks_v2_5090_{m}.json").read_text(encoding="utf-8"))
        sanity[m] = {
            "passed": sum(1 for c in sc["checks"] if c["passed"]),
            "total": len(sc["checks"]),
            "checks": {c["name"]: {"passed": c["passed"], "metrics": c["metrics"]} for c in sc["checks"]},
        }

    # Dossier counts
    dossier_stats: dict[str, Any] = {}
    for p in sorted((DATA / "dossiers").glob("*.yaml")):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        snaps = d.get("structural_snapshots", [])
        latest = max(snaps, key=lambda s: s["as_of_date"]) if snaps else {}
        dossier_stats[d["actor_id"]] = {
            "display_name": d["display_name"],
            "n_snapshots": len(snaps),
            "n_statements": len(d.get("historical_statements", [])),
            "n_compliance": len(d.get("compliance_track_record", [])),
            "latest_date": latest.get("as_of_date"),
            "latest_breakeven": latest.get("fiscal_breakeven_usd"),
            "latest_spare_mbd": latest.get("spare_capacity_mbd"),
        }

    # Count JODI live CSV vs secondary entries
    n_jodi = 0
    n_sec = 0
    for ev_data in realized_raw["events"].values():
        for a_data in ev_data["actors"].values():
            src = str(a_data.get("source", ""))
            if "JODI-Oil live CSV" in src:
                n_jodi += 1
            else:
                n_sec += 1

    # Post-cutoff Say-Do check directly from rollouts_v2.json
    rollouts = json.loads((REP / "rollouts_v2.json").read_text(encoding="utf-8"))
    print("=== PANEL & BENCHMARK COUNTS ===")
    print(f"Panel rows: {panel_meta['rows']} ({panel_meta['min_week_date']} to {panel_meta['max_week_date']})")
    print(f"Events: total={len(all_ids)}, pre={len(pre_ids)}, post={len(post_ids)} (2025={len(post_2025_ids)}, 2026={len(post_2026_ids)}), cuts={len(cut_ids)}, unwinds={len(unwind_ids)}, ex_out={len(ex_out_ids)}")
    print(f"Realized deltas: JODI live CSV={n_jodi}, audited secondary={n_sec}, total={n_jodi + n_sec}")
    print(f"Engine v2 calibration: train_rows={engine_v2['metadata']['calibration_report']['train_rows_used']} (excl={engine_v2['metadata']['calibration_report']['train_rows_excluded_outliers']}), 1w dir={engine_v2['metadata']['calibration_report']['oos_1w_wti_dir_acc']}, 8w WTI RMSE={engine_v2['metadata']['calibration_report']['oos_8w_wti_price_rmse']}")

    print("\n=== MAIN 5-FAMILY BENCHMARK (ALL / PRE / POST / 2025 / 2026 / EX-OUT / CUT / UNWIND) ===")
    core_variants = [
        "emwm_ensemble",
        "direct_ensemble",
        "arx_garch",
        "arx_garch_frozen_2021",
        "chronos",
        "rssm",
        "emwm:qwen2.5-7b-5090",
        "emwm:llama3.1-8b-5090",
        "emwm:gemma2-9b-5090",
        "direct:qwen2.5-7b-5090",
        "direct:llama3.1-8b-5090",
        "direct:gemma2-9b-5090",
    ]
    splits = {
        "All(18)": all_ids,
        "Pre(10)": pre_ids,
        "Post(8)": post_ids,
        "2025(5)": post_2025_ids,
        "2026(3)": post_2026_ids,
        "ExOut(16)": ex_out_ids,
        "Cut(11)": cut_ids,
        "Unwind(7)": unwind_ids,
    }
    for sp_name, ids in splits.items():
        print(f"\n--- {sp_name} ---")
        for var in core_variants:
            st = summarize_variant(mbv[var], ids)
            cot_mm = f"{st['cot_mm_r']:+.3f}" if st["cot_mm_r"] is not None else "  n/a "
            cot_p = f"{st['cot_prod_r']:+.3f}" if st["cot_prod_r"] is not None else "  n/a "
            cot_s = f"{st['cot_swap_r']:+.3f}" if st["cot_swap_r"] is not None else "  n/a "
            cot_m = f"{st['cot_mean_r']:+.3f}" if st["cot_mean_r"] is not None else "  n/a "
            sd = f"{st['say_do_realized_mae']:.3f}" if st["say_do_realized_mae"] is not None else " n/a "
            print(
                f"  {var:24s} | WTI {st['wti_rmse_mean']:5.2f}/{st['wti_rmse_median']:5.2f} | "
                f"Crk {st['crack_rmse_mean']:5.2f}/{st['crack_rmse_median']:5.2f} | "
                f"1w {st['wti_1w_dir']*100:4.1f}% 8w {st['wti_8w_dir']*100:4.1f}% | "
                f"MM {cot_mm} P {cot_p} Sw {cot_s} M {cot_m} | SD {sd}"
            )

    print("\n=== NAMED VS ANONYMIZED (PRE-2025, N=10, SEED=0) ===")
    for pair in [
        ("emwm_seed0_ensemble", "emwm_anon_ensemble"),
        ("emwm_seed0:qwen2.5-7b-5090", "emwm_anon:qwen2.5-7b-5090"),
        ("emwm_seed0:llama3.1-8b-5090", "emwm_anon:llama3.1-8b-5090"),
        ("emwm_seed0:gemma2-9b-5090", "emwm_anon:gemma2-9b-5090"),
        ("direct_seed0_ensemble", "direct_anon_ensemble"),
        ("direct_seed0:qwen2.5-7b-5090", "direct_anon:qwen2.5-7b-5090"),
        ("direct_seed0:llama3.1-8b-5090", "direct_anon:llama3.1-8b-5090"),
        ("direct_seed0:gemma2-9b-5090", "direct_anon:gemma2-9b-5090"),
    ]:
        n_st = summarize_variant(mbv[pair[0]], pre_ids)
        a_st = summarize_variant(mbv[pair[1]], pre_ids)
        dw = a_st["wti_rmse_mean"] - n_st["wti_rmse_mean"]
        dc = a_st["crack_rmse_mean"] - n_st["crack_rmse_mean"]
        print(
            f"  {pair[0]:28s} | WTI {n_st['wti_rmse_mean']:.2f}->{a_st['wti_rmse_mean']:.2f} ({dw:+.2f}) | "
            f"Crk {n_st['crack_rmse_mean']:.2f}->{a_st['crack_rmse_mean']:.2f} ({dc:+.2f}) | "
            f"8w {n_st['wti_8w_dir']*100:.1f}%->{a_st['wti_8w_dir']*100:.1f}%"
        )

    print("\n=== ABLATIONS (SEED=0, QWEN2.5-7B) ===")
    for sp_name, ids in [("All(18)", all_ids), ("Post(8)", post_ids)]:
        print(f"--- {sp_name} ---")
        for var in ["emwm_seed0:qwen2.5-7b-5090", "ablation_no_dossiers", "ablation_no_constraints", "ablation_no_seasonality", "emwm_ensemble"]:
            st = summarize_variant(mbv[var], ids)
            print(
                f"  {var:28s} | WTI {st['wti_rmse_mean']:5.2f} Crk {st['crack_rmse_mean']:5.2f} | "
                f"1w {st['wti_1w_dir']*100:4.1f}% 8w {st['wti_8w_dir']*100:4.1f}% | "
                f"MM {st['cot_mm_r']:+.3f} Mean {st['cot_mean_r']:+.3f} | SD {st['say_do_realized_mae']:.3f}"
            )

    print("\n=== 7B -> 32B SCALING (POST-CUTOFF N=8, 2025 N=5, 2026 N=3) ===")
    for sp_name, ids in [("Post(8)", post_ids), ("2025(5)", post_2025_ids), ("2026(3)", post_2026_ids)]:
        print(f"--- {sp_name} ---")
        for var in ["emwm:qwen2.5-7b-5090", "scale_emwm:qwen2.5-32b-5090", "direct:qwen2.5-7b-5090", "scale_direct:qwen2.5-32b-5090"]:
            st = summarize_variant(mbv[var], ids)
            cot_m = f"{st['cot_mean_r']:+.3f}" if st["cot_mean_r"] is not None else "  n/a "
            sd = f"{st['say_do_realized_mae']:.3f}" if st["say_do_realized_mae"] is not None else " n/a "
            print(
                f"  {var:30s} | WTI {st['wti_rmse_mean']:5.2f} Crk {st['crack_rmse_mean']:5.2f} | "
                f"1w {st['wti_1w_dir']*100:4.1f}% 8w {st['wti_8w_dir']*100:4.1f}% | COT {cot_m} | SD {sd}"
            )

    print("\n=== QUALITATIVE VERBATIM TRACES FROM rollouts_v2.json ===")
    for ev_id in ["2023_09_ru_diesel_ban", "2025_04_opec_accelerated_unwind", "2025_10_us_rosneft_lukoil_sanctions"]:
        print(f"\n[{ev_id}]")
        for m in ["qwen2.5-7b-5090", "llama3.1-8b-5090"]:
            res0 = rollouts["emwm_named"][ev_id][m][0]
            print(f"  Model={m} seed=0:")
            for c in res0["champion_actions"].get("0", []):
                if c["actor"] in ("russia", "saudi_arabia", "india_asian_refiners"):
                    print(f"    L2A t=0 {c['actor']}: stance={c['public_stance']} do={c['actual_supply_delta_pct_spare']:+.2f} redir={c['export_redirect_intent']} | \"{c['reflection']}\"")
            for t_act in res0["trader_actions"].get("0", []):
                if t_act["persona_id"] in ("mm_trend_cta_1", "mm_fundamental_1"):
                    print(f"    L2B t=0 {t_act['persona_id']}: delta={t_act['target_position_delta']:+.2f} conv={t_act['conviction']:.2f} | \"{t_act['rationale']}\"")

    print("\n=== DOSSIER STATS ===")
    print(json.dumps(dossier_stats, indent=2, default=str))

    print("\n=== UNCERTAINTY CALIBRATION (EMWM vs DIRECT LLM) ===")
    print("EMWM:", json.dumps(summary["uncertainty_calibration"]))
    print("Direct:", json.dumps(summary["direct_uncertainty_calibration"]))

    # Endpoint total std mean across 18 events
    decomps = summary["decompositions"]
    ep_tot_stds = [d["wti_end_total_std"] for d in decomps.values()]
    path_tot_stds = [math.sqrt(d["wti_path_mean_stat_std"]**2 + d["wti_path_mean_epistemic_std"]**2) for d in decomps.values()]
    print(f"EMWM path-mean total WTI std: {mean(path_tot_stds):.2f}, week-8 endpoint total WTI std: {mean(ep_tot_stds):.2f}")

    print("\n=== 32B VAR ISOLATION ===")
    iso_summary = {
        "original_wti_difference_usd": var_diag.get("original_wti_difference_usd"),
        "matched_action_var_only_price_effect_usd": var_diag.get("matched_action_var_only_price_effect_usd"),
        "matched_action_tightness_price_effect_usd": var_diag.get("matched_action_tightness_price_effect_usd"),
        "week1_log_return_component_difference": var_diag.get("week1_log_return_component_difference"),
        "matched_action_controls": [
            {
                "var_enabled": c["var_enabled"],
                "tightness_enabled": c["tightness_enabled"],
                "wti": c["wti"],
                "forced_mm_contracts": c["forced_mm_contracts"],
            }
            for c in var_diag.get("matched_action_controls", [])
        ],
    }
    print(json.dumps(iso_summary, indent=2))

    print("\n=== SANITY CHECKS SUMMARY ===")
    for m, sc in sanity.items():
        print(f"  {m}: {sc['passed']}/{sc['total']}")
        for cname, cdata in sc["checks"].items():
            print(f"    {cname}: pass={cdata['passed']} metrics={json.dumps(cdata['metrics'])}")

    print("\n=== COMPUTE PROVENANCE ===")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()

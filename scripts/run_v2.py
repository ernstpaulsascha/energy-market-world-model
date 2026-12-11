"""Day 14: Reproducible end-to-end v2 Energy Market World Model benchmark & paper-figure generator.

Runs the complete v2 evaluation suite across all 18 Golden Events (10 pre-2025 Named +
Anonymized + 8 strictly post-cutoff 2025-2026), 5 model families (EMWM v2, Direct LLM,
ARX/GARCH, Chronos TSFM, Compact RSSM), 3 local LLM families + optional 32B/70B scale
model, 3 ablations (--no-dossiers, --no-constraints, --no-seasonality), and the 40-scenario
two-sided Layer 3 GP-UCB fragility benchmark.

Generates publication-ready v2 artifacts in reports/v2/:
  - Fig 1 (v2): 8-week WTI & ULSD crack-spread trajectories vs. Chronos, Compact RSSM,
                Direct LLM, and ARX/GARCH with 3-model epistemic uncertainty bands.
  - Fig 2 (v2): CFTC COT weekly flow correlation + Quantitative Champion Say-Do vs.
                JODI/IEA realized physical production & grounded vs. --no-dossiers MAE
                (+ accompanying table_say_do_<tag>.md).
  - Table 1 (v2): Full 5-family benchmark (Pre-2025 Named/Anon + Post-Cutoff 2025-2026),
                  v2 ablation progression (--no-dossiers, --no-constraints, --no-seasonality),
                  v1 -> v2 progression table (loaded from frozen reports/v1/v1_summary_v1.json),
                  and 7B/8B/9B vs. 32B/70B scaling comparison (Markdown + CSV).
  - Fig 3 (v2): 3-model epistemic uncertainty calibration curve + Two-Sided 40-Scenario
                UCB Fragility Landscape (upside supply squeezes vs. downside VaR crashes)
                and Top-K discovery recall curves.

Batches strictly model-outer, task-inner with within-week concurrency so Ollama loads each
model's weights once. Persists all LLM responses in data/cache/llm_cache_v2.sqlite (with
explicit WAL checkpointing on close) and Chronos forecasts in data/cache/chronos_cache.json
so `uv run python scripts/run_v2.py --from-cache` regenerates every table and plot in <10s
with zero API calls.

Usage:
  # Fast end-to-end verification using deterministic 3-family mock models (<10s):
  uv run python scripts/run_v2.py --backend mock

  # Full RTX 5090 32GB VRAM paper sweep (3 models x 3 seeds + 32B scale + 40-scenario UCB):
  uv run python scripts/run_v2.py --preset 5090

  # Faster single-seed RTX 5090 sweep (~20-25 min):
  uv run python scripts/run_v2.py --preset 5090-fast

  # Local Apple Silicon / 16GB sweep (3 models x 1 seed):
  uv run python scripts/run_v2.py --preset local

  # Strict cache-only regeneration (Day 14 Gate, <10s, 0 API calls):
  uv run python scripts/run_v2.py --from-cache
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.traders import DEFAULT_TRADERS_V2_YAML, load_trader_personas
from src.baselines.arx_garch import run_arx_garch_baseline
from src.baselines.chronos_baseline import (
    DEFAULT_CHRONOS_CACHE,
    DEFAULT_CHRONOS_MODEL,
    ChronosBackend,
    _is_chronos_available,
    run_chronos_baseline,
)
from src.baselines.direct_llm import run_direct_llm_baseline
from src.baselines.rssm_baseline import run_rssm_baseline
from src.engine.market_engine import DEFAULT_ENGINE_V2_YAML, EngineParams
from src.eval.metrics import (
    DEFAULT_REALIZED_DELTAS_YAML,
    STANCE_IMPLIED_DELTA,
    EventMetrics,
    evaluate_rollout,
    load_ground_truth_states,
    load_realized_champion_deltas,
)
from src.eval.uncertainty import (
    UncertaintyDecomposition,
    compute_uncertainty_calibration,
    decompose_rollout_uncertainty,
)
from src.exploration.ucb_search import (
    UCBExplorationReport,
    _aggregate_scenario_runs,
    _evaluate_scenario_single_model,
    build_scenario_grid,
    build_ucb_report_from_evals,
    save_ucb_artifacts,
)
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutResult
from src.simulation.rollout import (
    DEFAULT_EVENTS_YAML,
    DEFAULT_PANEL_PARQUET,
    load_golden_events,
    load_initial_macro_context_from_panel,
    load_initial_state_from_panel,
    run_rollout,
)

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = PROJECT_ROOT / "reports" / "v2"
DEFAULT_V1_SUMMARY_JSON = PROJECT_ROOT / "reports" / "v1" / "v1_summary_v1.json"
DEFAULT_V2_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "llm_cache_v2.sqlite"
DEFAULT_V2_MOCK_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "llm_cache_v2_mock.sqlite"
DEFAULT_CHRONOS_MOCK_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "chronos_cache_mock.json"
MANIFEST_FILENAME = "last_run_manifest.json"

# Showcase events for Fig 1 (v2): mix of pre-2025 diesel ban + post-cutoff positive unwind & supply shocks
FIG1_PRIORITY_EVENTS: tuple[str, ...] = (
    "2023_09_ru_diesel_ban",
    "2025_04_opec_accelerated_unwind",
    "2025_06_israel_iran_hormuz_risk",
    "2025_10_us_rosneft_lukoil_sanctions",
    "2026_09_us_sanctioning_ru_iran_act",
)

SHORT_EVENT_LABELS: dict[str, str] = {
    "2018_05_us_iran_jcpoa_withdrawal": "May'18 Iran JCPOA",
    "2019_09_abqaiq_khurais_attack": "Sep'19 Abqaiq Attack",
    "2020_03_opec_price_war": "Mar'20 OPEC Price War",
    "2021_07_opec_400kbd_unwind": "Jul'21 OPEC Unwind",
    "2021_11_us_spr_50mbbl_release": "Nov'21 US 50M SPR",
    "2022_03_us_spr_release": "Mar'22 180M SPR",
    "2022_10_opec_2mbd_cut": "Oct'22 OPEC Cut",
    "2023_02_eu_ru_diesel_ban": "Feb'23 EU Diesel Ban",
    "2023_06_saudi_1mbd_voluntary_cut": "Jun'23 Saudi 1M Cut",
    "2023_09_ru_diesel_ban": "Sep'23 RU Diesel Ban",
    "2025_01_us_ru_shadow_sanctions": "Jan'25 Shadow Sanct.",
    "2025_04_opec_accelerated_unwind": "Apr'25 OPEC Unwind",
    "2025_06_israel_iran_hormuz_risk": "Jun'25 Hormuz Risk",
    "2025_08_opec_547kbd_final_unwind": "Aug'25 OPEC Final",
    "2025_10_us_rosneft_lukoil_sanctions": "Oct'25 Rosneft/Lukoil",
    "2026_03_opec_resume_unwind": "Mar'26 OPEC Resume",
    "2026_06_eu_shadow_fleet_package": "Jun'26 EU Shadow Pkg",
    "2026_09_us_sanctioning_ru_iran_act": "Sep'26 RU/Iran Act",
}

ACTOR_DISPLAY_NAMES: dict[str, str] = {
    "saudi_arabia": "Saudi Arabia",
    "russia": "Russia",
    "us_producers_spr": "US Shale / SPR",
    "china_soes": "China SOEs",
    "eu_iea_bloc": "EU / IEA Bloc",
    "india_asian_refiners": "India / Asian Ref.",
}

PALETTE = {
    "actual": "#111827",
    "emwm": "#1D4ED8",
    "emwm_band": "#93C5FD",
    "chronos": "#7C3AED",
    "rssm": "#DB2777",
    "direct": "#EA580C",
    "arx": "#0F766E",
    "no_dossiers": "#B91C1C",
    "no_constraints": "#A16207",
    "no_seasonality": "#6B7280",
    "dev": "#2563EB",
    "post": "#DC2626",
    "upside": "#DC2626",
    "downside": "#0284C7",
}

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "5090": {
        "models": ["qwen2.5-7b-5090", "llama3.1-8b-5090", "gemma2-9b-5090"],
        "scale_model": "qwen2.5-32b-5090",
        "seeds": [0, 1, 2],
        "ucb_seeds": [0, 1],
        "ucb_horizon": 4,
        "ucb_budget": 16,
        "tag": "v2",
    },
    "5090-fast": {
        "models": ["qwen2.5-7b-5090", "llama3.1-8b-5090", "gemma2-9b-5090"],
        "scale_model": "qwen2.5-32b-5090",
        "seeds": [42],
        "ucb_seeds": [0],
        "ucb_horizon": 4,
        "ucb_budget": 16,
        "tag": "v2",
    },
    "local": {
        "models": ["qwen2.5-7b-v2", "llama3.1-8b-v2", "gemma2-9b-v2"],
        "scale_model": None,
        "seeds": [42],
        "ucb_seeds": [0],
        "ucb_horizon": 4,
        "ucb_budget": 16,
        "tag": "v2",
    },
}


# ---------------------------------------------------------------------------
# Portable Path & Metric Aggregation Helpers
# ---------------------------------------------------------------------------


def _to_portable_path(path: Path | None) -> str | None:
    """Serialize paths inside PROJECT_ROOT as relative POSIX strings for cross-OS replay."""
    if path is None:
        return None
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _from_portable_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _build_ensemble_rollout(
    event_id: str,
    rollouts: list[RolloutResult],
    *,
    label: str = "emwm_v2_ensemble",
) -> RolloutResult:
    """Average weekly MarketStates across models & seeds into an ensemble RolloutResult."""
    n_steps = min(len(r.weekly_states) for r in rollouts)
    avg_states: list[MarketState] = []
    for t in range(n_steps):
        ref = rollouts[0].weekly_states[t]
        wti = float(np.mean([r.weekly_states[t].wti_price for r in rollouts]))
        crack = float(np.mean([r.weekly_states[t].crack_spread for r in rollouts]))
        ulsd = wti + crack
        inv_z = float(np.mean([r.weekly_states[t].distillate_inv_z for r in rollouts]))
        util = float(np.mean([r.weekly_states[t].refinery_util for r in rollouts]))
        vol = float(np.mean([r.weekly_states[t].realized_vol for r in rollouts]))
        cot = COTNetPositions(
            producer=float(np.mean([r.weekly_states[t].cot_net_by_group.producer for r in rollouts])),
            swap_dealer=float(np.mean([r.weekly_states[t].cot_net_by_group.swap_dealer for r in rollouts])),
            managed_money=float(np.mean([r.weekly_states[t].cot_net_by_group.managed_money for r in rollouts])),
        )
        avg_states.append(
            MarketState(
                week_date=ref.week_date,
                wti_price=round(wti, 4),
                ulsd_price=round(ulsd, 4),
                crack_spread=round(crack, 4),
                distillate_inv_z=round(inv_z, 4),
                refinery_util=round(util, 3),
                realized_vol=round(vol, 5),
                cot_net_by_group=cot,
            )
        )
    merged_champs: dict[int, list] = {}
    for r in rollouts:
        for w, acts in r.champion_actions.items():
            merged_champs.setdefault(w, []).extend(acts)
    return RolloutResult(
        event_id=event_id,
        mode=rollouts[0].mode,
        model_name=label,
        seed=rollouts[0].seed,
        weekly_states=avg_states,
        champion_actions=merged_champs,
        trader_actions={},
    )


EXOGENOUS_OUTLIER_EVENTS: frozenset[str] = frozenset(
    {
        "2020_03_opec_price_war",
        "2026_03_opec_resume_unwind",
    }
)


def _paired_significance_stats(
    emwm_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    n_boot: int = 2000,
    n_perm: int = 4000,
) -> dict[str, float | int | None]:
    """Compute paired win-rate, mean delta (EMWM - Base), bootstrap 95% CI, and two-sided sign-flip p-value."""
    a = np.asarray(emwm_vals, dtype=float)
    b = np.asarray(base_vals, dtype=float)
    n = min(len(a), len(b))
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_diff": None,
            "ci95_low": None,
            "ci95_high": None,
            "win_rate": None,
            "p_value": None,
        }
    diff = a[:n] - b[:n]  # negative => EMWM has lower RMSE (better)
    obs_mean = float(np.mean(diff))
    wins = float(np.mean(diff < -1e-9))

    if n < 2 or float(np.std(diff)) < 1e-12:
        return {
            "n_pairs": n,
            "mean_diff": round(obs_mean, 3),
            "ci95_low": round(obs_mean, 3),
            "ci95_high": round(obs_mean, 3),
            "win_rate": round(wins, 4),
            "p_value": 1.0 if abs(obs_mean) < 1e-12 else None,
        }

    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    perm_means = (signs * diff).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12) + 1.0) / (n_perm + 1.0))

    return {
        "n_pairs": n,
        "mean_diff": round(obs_mean, 3),
        "ci95_low": round(float(ci_lo), 3),
        "ci95_high": round(float(ci_hi), 3),
        "win_rate": round(wins, 4),
        "p_value": round(p_val, 4),
    }


def _summarize_metrics(metrics_list: list[EventMetrics]) -> dict[str, Any]:
    """Compute mean & median summary statistics across a list of EventMetrics."""
    if not metrics_list:
        return {
            "n_events": 0,
            "wti_rmse": None,
            "wti_median_rmse": None,
            "wti_mae": None,
            "crack_rmse": None,
            "crack_median_rmse": None,
            "crack_mae": None,
            "wti_1w_dir_acc": None,
            "crack_1w_dir_acc": None,
            "wti_8w_dir_acc": None,
            "crack_8w_dir_acc": None,
            "cot_corr_producer": None,
            "cot_corr_swap_dealer": None,
            "cot_corr_managed_money": None,
            "cot_corr_mean": None,
            "say_do_gap": None,
            "say_do_realized_error": None,
            "champion_confidence": None,
        }

    def _mean_opt(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return round(float(np.mean(clean)), 4) if clean else None

    return {
        "n_events": len(metrics_list),
        "wti_rmse": round(float(np.mean([m.wti_rmse_usd for m in metrics_list])), 3),
        "wti_median_rmse": round(float(np.median([m.wti_rmse_usd for m in metrics_list])), 3),
        "wti_mae": round(float(np.mean([m.wti_mae_usd for m in metrics_list])), 3),
        "crack_rmse": round(float(np.mean([m.crack_rmse_usd for m in metrics_list])), 3),
        "crack_median_rmse": round(float(np.median([m.crack_rmse_usd for m in metrics_list])), 3),
        "crack_mae": round(float(np.mean([m.crack_mae_usd for m in metrics_list])), 3),
        "wti_1w_dir_acc": round(float(np.mean([m.wti_weekly_dir_acc for m in metrics_list])), 4),
        "crack_1w_dir_acc": round(float(np.mean([m.crack_weekly_dir_acc for m in metrics_list])), 4),
        "wti_8w_dir_acc": round(float(np.mean([1.0 if m.wti_cum_dir_match else 0.0 for m in metrics_list])), 4),
        "crack_8w_dir_acc": round(float(np.mean([1.0 if m.crack_cum_dir_match else 0.0 for m in metrics_list])), 4),
        "cot_corr_producer": _mean_opt([m.cot_flow_corr_producer for m in metrics_list]),
        "cot_corr_swap_dealer": _mean_opt([m.cot_flow_corr_swap_dealer for m in metrics_list]),
        "cot_corr_managed_money": _mean_opt([m.cot_flow_corr_managed_money for m in metrics_list]),
        "cot_corr_mean": _mean_opt([m.cot_flow_corr_mean for m in metrics_list]),
        "say_do_gap": _mean_opt([m.say_do_gap_mean_abs for m in metrics_list]),
        "say_do_realized_error": _mean_opt([m.say_do_realized_error for m in metrics_list]),
        "champion_confidence": _mean_opt([m.mean_champion_confidence for m in metrics_list]),
    }


def _summarize_metric_dicts(dicts_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize raw EventMetrics dicts loaded from frozen reports/v1/v1_summary_v1.json."""
    if not dicts_list:
        return _summarize_metrics([])

    def _mean_opt(key: str) -> float | None:
        clean = [float(d[key]) for d in dicts_list if d.get(key) is not None and math.isfinite(float(d[key]))]
        return round(float(np.mean(clean)), 4) if clean else None

    return {
        "n_events": len(dicts_list),
        "wti_rmse": round(float(np.mean([d["wti_rmse_usd"] for d in dicts_list])), 3),
        "wti_mae": round(float(np.mean([d["wti_mae_usd"] for d in dicts_list])), 3),
        "crack_rmse": round(float(np.mean([d["crack_rmse_usd"] for d in dicts_list])), 3),
        "crack_mae": round(float(np.mean([d["crack_mae_usd"] for d in dicts_list])), 3),
        "wti_1w_dir_acc": round(float(np.mean([d["wti_weekly_dir_acc"] for d in dicts_list])), 4),
        "crack_1w_dir_acc": round(float(np.mean([d["crack_weekly_dir_acc"] for d in dicts_list])), 4),
        "wti_8w_dir_acc": round(float(np.mean([1.0 if d["wti_cum_dir_match"] else 0.0 for d in dicts_list])), 4),
        "crack_8w_dir_acc": round(float(np.mean([1.0 if d["crack_cum_dir_match"] else 0.0 for d in dicts_list])), 4),
        "cot_corr_producer": _mean_opt("cot_flow_corr_producer"),
        "cot_corr_swap_dealer": _mean_opt("cot_flow_corr_swap_dealer"),
        "cot_corr_managed_money": _mean_opt("cot_flow_corr_managed_money"),
        "cot_corr_mean": _mean_opt("cot_flow_corr_mean"),
        "say_do_gap": _mean_opt("say_do_gap_mean_abs"),
        "say_do_realized_error": _mean_opt("say_do_realized_error"),
        "champion_confidence": _mean_opt("mean_champion_confidence"),
    }


def _compute_champion_say_do_stats(
    rollouts_by_event: dict[str, list[RolloutResult]],
    realized_deltas_by_event: dict[str, dict[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate National Champion Say-Do behavior and realized physical error across all events."""
    realized_map = realized_deltas_by_event or {}
    actor_records: dict[str, list[Any]] = {}
    actor_realized_vals: dict[str, list[float]] = {}
    actor_realized_errs: dict[str, list[float]] = {}
    event_actor_rows: list[dict[str, Any]] = []

    for eid, rlist in rollouts_by_event.items():
        per_actor_ev: dict[str, list[Any]] = {}
        ev_real = realized_map.get(eid, {})
        for r in rlist:
            for week_acts in r.champion_actions.values():
                for act in week_acts:
                    actor_records.setdefault(act.actor, []).append(act)
                    per_actor_ev.setdefault(act.actor, []).append(act)
        for actor, acts in sorted(per_actor_ev.items()):
            stances = Counter(a.public_stance for a in acts)
            redirects = Counter(a.export_redirect_intent for a in acts)
            says = [STANCE_IMPLIED_DELTA.get(a.public_stance, 0.0) for a in acts]
            dos = [a.actual_supply_delta_pct_spare for a in acts]
            gaps = [abs(s - d) for s, d in zip(says, dos)]
            mean_do = float(np.mean(dos))
            real_val = ev_real.get(actor)
            real_err = abs(mean_do - float(real_val)) if real_val is not None else None
            if real_val is not None:
                actor_realized_vals.setdefault(actor, []).append(float(real_val))
                actor_realized_errs.setdefault(actor, []).append(float(real_err))  # type: ignore[arg-type]
            event_actor_rows.append(
                {
                    "event_id": eid,
                    "actor": actor,
                    "n_actions": len(acts),
                    "top_stance": stances.most_common(1)[0][0],
                    "mean_say": round(float(np.mean(says)), 3),
                    "mean_do": round(mean_do, 3),
                    "realized_delta": round(float(real_val), 3) if real_val is not None else None,
                    "realized_error": round(float(real_err), 3) if real_err is not None else None,
                    "mean_abs_gap": round(float(np.mean(gaps)), 3),
                    "top_redirect": redirects.most_common(1)[0][0],
                    "mean_confidence": round(float(np.mean([a.confidence for a in acts])), 3),
                }
            )

    actor_summary: list[dict[str, Any]] = []
    ordered_actors = [
        "saudi_arabia",
        "russia",
        "us_producers_spr",
        "china_soes",
        "eu_iea_bloc",
        "india_asian_refiners",
    ]
    extras = [a for a in sorted(actor_records.keys()) if a not in ordered_actors]
    for actor in ordered_actors + extras:
        acts = actor_records.get(actor, [])
        if not acts:
            continue
        stances = Counter(a.public_stance for a in acts)
        redirects = Counter(a.export_redirect_intent for a in acts)
        says = [STANCE_IMPLIED_DELTA.get(a.public_stance, 0.0) for a in acts]
        dos = [a.actual_supply_delta_pct_spare for a in acts]
        gaps = [abs(s - d) for s, d in zip(says, dos)]
        r_vals = actor_realized_vals.get(actor, [])
        r_errs = actor_realized_errs.get(actor, [])
        n = len(acts)
        actor_summary.append(
            {
                "actor": actor,
                "display_name": ACTOR_DISPLAY_NAMES.get(actor, actor),
                "n_actions": n,
                "top_stance": stances.most_common(1)[0][0],
                "mean_say": round(float(np.mean(says)), 3),
                "mean_do": round(float(np.mean(dos)), 3),
                "mean_realized": round(float(np.mean(r_vals)), 3) if r_vals else None,
                "mean_realized_error": round(float(np.mean(r_errs)), 3) if r_errs else None,
                "mean_abs_gap": round(float(np.mean(gaps)), 3),
                "redirect_low_pct": round(100.0 * redirects.get("low", 0) / n, 1),
                "redirect_medium_pct": round(100.0 * redirects.get("medium", 0) / n, 1),
                "redirect_high_pct": round(100.0 * redirects.get("high", 0) / n, 1),
                "mean_confidence": round(float(np.mean([a.confidence for a in acts])), 3),
            }
        )
    return actor_summary, event_actor_rows


def _load_v1_checkpoint(path: Path | str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not load v1 summary checkpoint from %s: %s", p, exc)
        return None


# ---------------------------------------------------------------------------
# Core Execution Engine (Model-Outer Batched, Full v2 Stack)
# ---------------------------------------------------------------------------


def run_v2_suite(
    *,
    models: Sequence[str] = ("qwen2.5-7b-v2", "llama3.1-8b-v2", "gemma2-9b-v2"),
    scale_model: str | None = None,
    seeds: Sequence[int] = (42,),
    horizon_weeks: int = 8,
    ucb_seeds: Sequence[int] = (0,),
    ucb_horizon: int = 4,
    ucb_budget: int = 16,
    ucb_beta: float = 1.5,
    event_ids: Sequence[str] | None = None,
    skip_ablations: bool = False,
    skip_ucb: bool = False,
    ucb_json_path: Path | None = None,
    chronos_model_id: str = DEFAULT_CHRONOS_MODEL,
    chronos_backend: ChronosBackend = "auto",
    chronos_cache_path: Path | str = DEFAULT_CHRONOS_CACHE,
    v1_summary_path: Path | str | None = DEFAULT_V1_SUMMARY_JSON,
    events_path: Path | str = DEFAULT_EVENTS_YAML,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    config_path: Path | str = DEFAULT_MODELS_YAML,
    cache_path: Path | str = DEFAULT_V2_CACHE_PATH,
    cache_only: bool = False,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Execute the full v2 benchmark suite batched strictly model-outer."""
    if not models:
        raise ValueError("At least one model alias is required.")
    if not seeds:
        raise ValueError("At least one seed is required.")

    t_suite_start = time.monotonic()

    all_events = load_golden_events(events_path)
    if event_ids:
        wanted = set(event_ids)
        events = [e for e in all_events if e.event_id in wanted]
        if not events:
            raise ValueError(f"No matching events found for {event_ids}.")
    else:
        events = all_events

    dev_events = [e for e in events if e.split == "dev_pre2025"]
    post_events = [e for e in events if e.split == "test_post_cutoff"]
    scale_events = post_events if post_events else events
    primary_model = models[0]
    primary_seed = int(seeds[0])

    panel = pd.read_parquet(panel_path)
    engine_params_v2 = (
        EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
        if DEFAULT_ENGINE_V2_YAML.exists()
        else EngineParams(use_seasonality=True)
    )
    traders_v2_path = DEFAULT_TRADERS_V2_YAML if DEFAULT_TRADERS_V2_YAML.exists() else None
    personas_v2 = load_trader_personas(traders_v2_path) if traders_v2_path is not None else load_trader_personas()

    # Load ground truth, pre-event initial states, and zero-lookahead macro context once
    actual_by_event: dict[str, list[MarketState]] = {}
    init_by_event: dict[str, tuple[MarketState, float, float]] = {}
    macro_by_event: dict[str, dict[str, float | None]] = {}
    for ev in events:
        actual_by_event[ev.event_id] = load_ground_truth_states(ev, panel=panel, horizon_weeks=horizon_weeks)
        init_by_event[ev.event_id] = load_initial_state_from_panel(ev.announcement_date, panel_path=panel_path)
        macro_by_event[ev.event_id] = load_initial_macro_context_from_panel(
            ev.announcement_date, panel_path=panel_path
        )

    # Storage for all rollouts across all 5 model families + ablations + scale check
    emwm_named: dict[str, dict[str, list[RolloutResult]]] = {ev.event_id: {} for ev in events}
    emwm_anon: dict[str, dict[str, RolloutResult]] = {ev.event_id: {} for ev in dev_events}
    direct_named: dict[str, dict[str, list[RolloutResult]]] = {ev.event_id: {} for ev in events}
    direct_anon: dict[str, dict[str, RolloutResult]] = {ev.event_id: {} for ev in dev_events}
    ablation_no_dossiers: dict[str, RolloutResult] = {}
    ablation_no_constraints: dict[str, RolloutResult] = {}
    ablation_no_seasonality: dict[str, RolloutResult] = {}
    scale_emwm: dict[str, list[RolloutResult]] = {}
    scale_direct: dict[str, list[RolloutResult]] = {}
    arx_results: dict[str, RolloutResult] = {}
    arx_frozen_results: dict[str, RolloutResult] = {}
    chronos_results: dict[str, RolloutResult] = {}
    rssm_results: dict[str, RolloutResult] = {}

    # Two-sided 40-scenario Layer 3 UCB grid
    ucb_grid = build_scenario_grid(two_sided=True)
    ucb_runs_by_scenario: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {
        s.scenario_id: {} for s in ucb_grid
    }
    run_ucb_live = (not skip_ucb) and (ucb_json_path is None)

    client_stats_by_model: dict[str, dict[str, int]] = {}

    # -----------------------------------------------------------------------
    # Step 1: Non-LLM Baselines FIRST (ARX/GARCH, Compact RSSM, Chronos TSFM)
    # Running Chronos up front ensures any PyTorch/HF issue surfaces in seconds!
    # -----------------------------------------------------------------------
    if not cache_only and chronos_backend == "auto" and not _is_chronos_available():
        logger.warning(
            "PyTorch / chronos-forecasting not installed; Chronos baseline will use "
            "`chronos_fallback:local_damped`. Install via `uv sync --extra tsfm` for pretrained Chronos."
        )

    logger.info("=== Step 1: Non-LLM baselines (ARX/GARCH, Compact RSSM, Chronos) across %d events ===", len(events))
    chronos_resolved_name = "chronos"
    for ev in events:
        arx_results[ev.event_id] = run_arx_garch_baseline(
            ev,
            panel=panel,
            mode="named",
            horizon_weeks=horizon_weeks,
            seed=primary_seed,
        )
        arx_frozen_results[ev.event_id] = run_arx_garch_baseline(
            ev,
            panel=panel,
            mode="named",
            horizon_weeks=horizon_weeks,
            seed=primary_seed,
            train_end="2021-12-31",
        )
        rssm_results[ev.event_id] = run_rssm_baseline(
            ev,
            panel=panel,
            mode="named",
            horizon_weeks=horizon_weeks,
            seed=primary_seed,
        )
        c_res = run_chronos_baseline(
            ev,
            panel=panel,
            mode="named",
            horizon_weeks=horizon_weeks,
            model_id=chronos_model_id,
            backend=chronos_backend,
            seed=primary_seed,
            cache_path=chronos_cache_path,
            cache_only=cache_only,
        )
        chronos_results[ev.event_id] = c_res
        chronos_resolved_name = c_res.model_name
    logger.info(
        "Completed non-LLM baselines in %.1fs (Chronos resolved backend: %s).",
        time.monotonic() - t_suite_start,
        chronos_resolved_name,
    )

    # -----------------------------------------------------------------------
    # Step 2: Core 3-Family LLM Sweep (strictly model-outer, task-inner)
    # -----------------------------------------------------------------------
    total_model_batches = len(models) + (1 if scale_model and scale_model not in models else 0)
    for m_idx, alias in enumerate(models):
        is_primary = m_idx == 0
        t_model_start = time.monotonic()
        logger.info("=== Model batch %d/%d: %s ===", m_idx + 1, total_model_batches, alias)
        with LLMClient.from_config(
            model_alias=alias,
            config_path=config_path,
            cache_path=cache_path,
            cache_only=cache_only,
            max_workers=max_workers,
        ) as client:
            # 2a. Full EMWM v2 (Named) across ALL events x seeds
            for ev_idx, ev in enumerate(events, start=1):
                init_state, init_stocks, init_oi = init_by_event[ev.event_id]
                seed_runs: list[RolloutResult] = []
                for seed in seeds:
                    res = run_rollout(
                        ev,
                        init_state,
                        client,
                        mode="named",
                        horizon_weeks=horizon_weeks,
                        seed=int(seed),
                        engine_params=engine_params_v2,
                        traders_yaml=traders_v2_path,
                        use_dossiers=True,
                        enforce_constraints=True,
                        use_seasonality=True,
                        initial_stocks_kbbl=init_stocks,
                        initial_cot_total_oi=init_oi,
                        init_positions_from_cot=True,
                        macro_context=macro_by_event[ev.event_id],
                        expand_v2_champions=True,
                    )
                    seed_runs.append(res)
                emwm_named[ev.event_id][alias] = seed_runs
                logger.info(
                    "[%s | Event %2d/%d] %-35s | calls=%d hits=%d | elapsed=%.1fm",
                    alias,
                    ev_idx,
                    len(events),
                    ev.event_id,
                    client.stats.api_calls,
                    client.stats.cache_hits,
                    (time.monotonic() - t_model_start) / 60.0,
                )

            # 2b. Direct End-to-End LLM baseline (Named) across ALL events x ALL seeds (exact seed parity)
            for ev in events:
                direct_named[ev.event_id][alias] = [
                    run_direct_llm_baseline(
                        ev,
                        client,
                        panel=panel,
                        mode="named",
                        horizon_weeks=horizon_weeks,
                        seed=int(seed),
                    )
                    for seed in seeds
                ]

            # 2c. Named vs. Anonymized memorization audit across ALL core model families (exact seed parity)
            if dev_events:
                logger.info(
                    "[%s] Running pre-2025 Named vs. Anonymized memorization audit (%d events, seed=%d)...",
                    alias,
                    len(dev_events),
                    primary_seed,
                )
                for ev in dev_events:
                    init_state, init_stocks, init_oi = init_by_event[ev.event_id]
                    emwm_anon[ev.event_id][alias] = run_rollout(
                        ev,
                        init_state,
                        client,
                        mode="anonymized",
                        horizon_weeks=horizon_weeks,
                        seed=primary_seed,
                        engine_params=engine_params_v2,
                        traders_yaml=traders_v2_path,
                        use_dossiers=True,
                        enforce_constraints=True,
                        use_seasonality=True,
                        initial_stocks_kbbl=init_stocks,
                        initial_cot_total_oi=init_oi,
                        init_positions_from_cot=True,
                        macro_context=macro_by_event[ev.event_id],
                        expand_v2_champions=True,
                    )
                    direct_anon[ev.event_id][alias] = run_direct_llm_baseline(
                        ev,
                        client,
                        panel=panel,
                        mode="anonymized",
                        horizon_weeks=horizon_weeks,
                        seed=primary_seed,
                    )

            # 2d. Primary-model-only v2 ablations (compared apples-to-apples against primary_seed!)
            if is_primary and not skip_ablations:
                logger.info(
                    "[%s] Running 3 ablations (--no-dossiers, --no-constraints, --no-seasonality) across %d events...",
                    alias,
                    len(events),
                )
                for ev_idx, ev in enumerate(events, start=1):
                    init_state, init_stocks, init_oi = init_by_event[ev.event_id]
                    common_kwargs: dict[str, Any] = {
                        "mode": "named",
                        "horizon_weeks": horizon_weeks,
                        "seed": primary_seed,
                        "engine_params": engine_params_v2,
                        "traders_yaml": traders_v2_path,
                        "initial_stocks_kbbl": init_stocks,
                        "initial_cot_total_oi": init_oi,
                        "init_positions_from_cot": True,
                        "macro_context": macro_by_event[ev.event_id],
                        "expand_v2_champions": True,
                    }
                    ablation_no_dossiers[ev.event_id] = run_rollout(
                        ev,
                        init_state,
                        client,
                        use_dossiers=False,
                        enforce_constraints=True,
                        use_seasonality=True,
                        **common_kwargs,
                    )
                    ablation_no_constraints[ev.event_id] = run_rollout(
                        ev,
                        init_state,
                        client,
                        use_dossiers=True,
                        enforce_constraints=False,
                        use_seasonality=True,
                        **common_kwargs,
                    )
                    ablation_no_seasonality[ev.event_id] = run_rollout(
                        ev,
                        init_state,
                        client,
                        use_dossiers=True,
                        enforce_constraints=True,
                        use_seasonality=False,
                        **common_kwargs,
                    )
                    if ev_idx % 6 == 0 or ev_idx == len(events):
                        logger.info(
                            "[%s | Ablations %2d/%d] calls=%d hits=%d | elapsed=%.1fm",
                            alias,
                            ev_idx,
                            len(events),
                            client.stats.api_calls,
                            client.stats.cache_hits,
                            (time.monotonic() - t_model_start) / 60.0,
                        )

            # 2d. Two-Sided 40-Scenario Layer 3 UCB Grid (same model still hot in VRAM!)
            if run_ucb_live:
                logger.info("[%s] Running two-sided %d-scenario Layer 3 UCB grid...", alias, len(ucb_grid))
                for idx, scenario in enumerate(ucb_grid, start=1):
                    ucb_runs_by_scenario[scenario.scenario_id][alias] = _evaluate_scenario_single_model(
                        scenario,
                        client,
                        seeds=ucb_seeds,
                        horizon_weeks=ucb_horizon,
                        engine_params=engine_params_v2,
                        personas=personas_v2,
                        expand_v2_champions=True,
                        traders_yaml=traders_v2_path,
                    )
                    if idx % 10 == 0 or idx == len(ucb_grid):
                        logger.info(
                            "[UCB %s | %2d/%d] %-38s | calls=%d hits=%d | elapsed=%.1fm",
                            alias,
                            idx,
                            len(ucb_grid),
                            scenario.scenario_id,
                            client.stats.api_calls,
                            client.stats.cache_hits,
                            (time.monotonic() - t_model_start) / 60.0,
                        )

            client_stats_by_model[alias] = asdict(client.stats)
            logger.info(
                "Finished model '%s' in %.1fm: %s",
                alias,
                (time.monotonic() - t_model_start) / 60.0,
                client.stats,
            )

    # -----------------------------------------------------------------------
    # Step 3: Optional Large-Model Scale Test (32B / 70B on Post-Cutoff 2025-26, exact seed parity)
    # -----------------------------------------------------------------------
    if scale_model:
        if scale_model in models:
            for ev in scale_events:
                scale_emwm[ev.event_id] = list(emwm_named[ev.event_id][scale_model])
                scale_direct[ev.event_id] = list(direct_named[ev.event_id][scale_model])
        else:
            t_scale_start = time.monotonic()
            logger.info(
                "=== Model batch %d/%d (Scale Spot-Check): %s across %d post-cutoff events x %d seeds ===",
                total_model_batches,
                total_model_batches,
                scale_model,
                len(scale_events),
                len(seeds),
            )
            with LLMClient.from_config(
                model_alias=scale_model,
                config_path=config_path,
                cache_path=cache_path,
                cache_only=cache_only,
                max_workers=max_workers,
            ) as s_client:
                for ev_idx, ev in enumerate(scale_events, start=1):
                    init_state, init_stocks, init_oi = init_by_event[ev.event_id]
                    scale_emwm[ev.event_id] = [
                        run_rollout(
                            ev,
                            init_state,
                            s_client,
                            mode="named",
                            horizon_weeks=horizon_weeks,
                            seed=int(seed),
                            engine_params=engine_params_v2,
                            traders_yaml=traders_v2_path,
                            use_dossiers=True,
                            enforce_constraints=True,
                            use_seasonality=True,
                            initial_stocks_kbbl=init_stocks,
                            initial_cot_total_oi=init_oi,
                            init_positions_from_cot=True,
                            macro_context=macro_by_event[ev.event_id],
                            expand_v2_champions=True,
                        )
                        for seed in seeds
                    ]
                    scale_direct[ev.event_id] = [
                        run_direct_llm_baseline(
                            ev,
                            s_client,
                            panel=panel,
                            mode="named",
                            horizon_weeks=horizon_weeks,
                            seed=int(seed),
                        )
                        for seed in seeds
                    ]
                    logger.info(
                        "[Scale %s | %2d/%d] %-35s | calls=%d hits=%d | elapsed=%.1fm",
                        scale_model,
                        ev_idx,
                        len(scale_events),
                        ev.event_id,
                        s_client.stats.api_calls,
                        s_client.stats.cache_hits,
                        (time.monotonic() - t_scale_start) / 60.0,
                    )
                client_stats_by_model[scale_model] = asdict(s_client.stats)
                logger.info(
                    "Finished scale model '%s' in %.1fm: %s",
                    scale_model,
                    (time.monotonic() - t_scale_start) / 60.0,
                    s_client.stats,
                )

    # -----------------------------------------------------------------------
    # Step 4: Evaluate All Metrics & 3-Family Epistemic/Statistical Uncertainty
    # -----------------------------------------------------------------------
    realized_deltas_by_event = load_realized_champion_deltas(DEFAULT_REALIZED_DELTAS_YAML)
    metrics_by_variant: dict[str, dict[str, EventMetrics]] = {}
    decompositions: dict[str, UncertaintyDecomposition] = {}
    direct_decompositions: dict[str, UncertaintyDecomposition] = {}
    ensemble_rollouts: dict[str, RolloutResult] = {}
    direct_ensemble_rollouts: dict[str, RolloutResult] = {}

    for alias in models:
        metrics_by_variant[f"emwm:{alias}"] = {}
        metrics_by_variant[f"emwm_seed0:{alias}"] = {}
        metrics_by_variant[f"direct:{alias}"] = {}
        metrics_by_variant[f"direct_seed0:{alias}"] = {}
        metrics_by_variant[f"emwm_anon:{alias}"] = {}
        metrics_by_variant[f"direct_anon:{alias}"] = {}
    metrics_by_variant["emwm_ensemble"] = {}
    metrics_by_variant["emwm_seed0_ensemble"] = {}
    metrics_by_variant["direct_ensemble"] = {}
    metrics_by_variant["direct_seed0_ensemble"] = {}
    metrics_by_variant["arx_garch"] = {}
    metrics_by_variant["arx_garch_frozen_2021"] = {}
    metrics_by_variant["chronos"] = {}
    metrics_by_variant["rssm"] = {}
    metrics_by_variant["emwm_anon"] = {}
    metrics_by_variant["direct_anon"] = {}
    metrics_by_variant["emwm_anon_ensemble"] = {}
    metrics_by_variant["direct_anon_ensemble"] = {}
    if not skip_ablations:
        metrics_by_variant["ablation_no_dossiers"] = {}
        metrics_by_variant["ablation_no_constraints"] = {}
        metrics_by_variant["ablation_no_seasonality"] = {}
    if scale_model:
        metrics_by_variant[f"scale_emwm:{scale_model}"] = {}
        metrics_by_variant[f"scale_direct:{scale_model}"] = {}

    for ev in events:
        eid = ev.event_id
        actual = actual_by_event[eid]
        ev_realized = realized_deltas_by_event.get(eid)

        # Per-model EMWM & Direct LLM (both full multi-seed average and single primary_seed for parity)
        for alias in models:
            m_runs = emwm_named[eid][alias]
            m_rep = m_runs[0] if len(m_runs) == 1 else _build_ensemble_rollout(eid, m_runs, label=f"emwm:{alias}")
            metrics_by_variant[f"emwm:{alias}"][eid] = evaluate_rollout(
                m_rep, actual, realized_champion_deltas=ev_realized
            )
            metrics_by_variant[f"emwm_seed0:{alias}"][eid] = evaluate_rollout(
                m_runs[0], actual, realized_champion_deltas=ev_realized
            )

            d_runs = direct_named[eid][alias]
            d_rep = d_runs[0] if len(d_runs) == 1 else _build_ensemble_rollout(eid, d_runs, label=f"direct:{alias}")
            metrics_by_variant[f"direct:{alias}"][eid] = evaluate_rollout(d_rep, actual)
            metrics_by_variant[f"direct_seed0:{alias}"][eid] = evaluate_rollout(d_runs[0], actual)

        # Full cross-model + multi-seed EMWM v2 ensemble & Law-of-Total-Variance decomposition
        all_runs = [r for rs in emwm_named[eid].values() for r in rs]
        ens = _build_ensemble_rollout(eid, all_runs, label="emwm_v2_ensemble")
        ensemble_rollouts[eid] = ens
        metrics_by_variant["emwm_ensemble"][eid] = evaluate_rollout(
            ens, actual, realized_champion_deltas=ev_realized
        )
        seed0_runs = [emwm_named[eid][alias][0] for alias in models]
        ens_seed0 = seed0_runs[0] if len(seed0_runs) == 1 else _build_ensemble_rollout(eid, seed0_runs, label="emwm_seed0_ensemble")
        metrics_by_variant["emwm_seed0_ensemble"][eid] = evaluate_rollout(
            ens_seed0, actual, realized_champion_deltas=ev_realized
        )
        decompositions[eid] = decompose_rollout_uncertainty(emwm_named[eid], actual_states=actual)

        # Direct LLM cross-model + multi-seed ensemble & uncertainty decomposition
        dir_all_runs = [r for rs in direct_named[eid].values() for r in rs]
        dir_ens = dir_all_runs[0] if len(dir_all_runs) == 1 else _build_ensemble_rollout(eid, dir_all_runs, label="direct_ensemble")
        direct_ensemble_rollouts[eid] = dir_ens
        metrics_by_variant["direct_ensemble"][eid] = evaluate_rollout(dir_ens, actual)
        dir_seed0_runs = [direct_named[eid][alias][0] for alias in models]
        dir_seed0_ens = dir_seed0_runs[0] if len(dir_seed0_runs) == 1 else _build_ensemble_rollout(eid, dir_seed0_runs, label="direct_seed0_ensemble")
        metrics_by_variant["direct_seed0_ensemble"][eid] = evaluate_rollout(dir_seed0_ens, actual)
        direct_decompositions[eid] = decompose_rollout_uncertainty(direct_named[eid], actual_states=actual)

        # Non-LLM baselines
        metrics_by_variant["arx_garch"][eid] = evaluate_rollout(arx_results[eid], actual)
        metrics_by_variant["arx_garch_frozen_2021"][eid] = evaluate_rollout(arx_frozen_results[eid], actual)
        metrics_by_variant["chronos"][eid] = evaluate_rollout(chronos_results[eid], actual)
        metrics_by_variant["rssm"][eid] = evaluate_rollout(rssm_results[eid], actual)

        # Memorization audit across ALL core model families (pre-2025 dev, exact primary_seed parity)
        if eid in emwm_anon and emwm_anon[eid]:
            for alias in models:
                if alias in emwm_anon[eid]:
                    metrics_by_variant[f"emwm_anon:{alias}"][eid] = evaluate_rollout(
                        emwm_anon[eid][alias], actual, realized_champion_deltas=ev_realized
                    )
                if alias in direct_anon[eid]:
                    metrics_by_variant[f"direct_anon:{alias}"][eid] = evaluate_rollout(
                        direct_anon[eid][alias], actual
                    )
            metrics_by_variant["emwm_anon"][eid] = metrics_by_variant[f"emwm_anon:{primary_model}"][eid]
            metrics_by_variant["direct_anon"][eid] = metrics_by_variant[f"direct_anon:{primary_model}"][eid]

            anon_emwm_runs = [emwm_anon[eid][a] for a in models if a in emwm_anon[eid]]
            anon_emwm_ens = anon_emwm_runs[0] if len(anon_emwm_runs) == 1 else _build_ensemble_rollout(eid, anon_emwm_runs, label="emwm_anon_ensemble")
            metrics_by_variant["emwm_anon_ensemble"][eid] = evaluate_rollout(
                anon_emwm_ens, actual, realized_champion_deltas=ev_realized
            )
            anon_dir_runs = [direct_anon[eid][a] for a in models if a in direct_anon[eid]]
            anon_dir_ens = anon_dir_runs[0] if len(anon_dir_runs) == 1 else _build_ensemble_rollout(eid, anon_dir_runs, label="direct_anon_ensemble")
            metrics_by_variant["direct_anon_ensemble"][eid] = evaluate_rollout(anon_dir_ens, actual)

        # All 3 v2 ablations (primary_model, primary_seed)
        if not skip_ablations:
            metrics_by_variant["ablation_no_dossiers"][eid] = evaluate_rollout(
                ablation_no_dossiers[eid], actual, realized_champion_deltas=ev_realized
            )
            metrics_by_variant["ablation_no_constraints"][eid] = evaluate_rollout(
                ablation_no_constraints[eid], actual, realized_champion_deltas=ev_realized
            )
            metrics_by_variant["ablation_no_seasonality"][eid] = evaluate_rollout(
                ablation_no_seasonality[eid], actual, realized_champion_deltas=ev_realized
            )

        # Scale spot-check (32B / 70B across ALL seeds -> exact multi-seed parity with 7B-9B!)
        if scale_model and eid in scale_emwm:
            s_emwm_runs = scale_emwm[eid]
            s_emwm_rep = (
                s_emwm_runs[0]
                if len(s_emwm_runs) == 1
                else _build_ensemble_rollout(eid, s_emwm_runs, label=f"scale_emwm:{scale_model}")
            )
            s_dir_runs = scale_direct[eid]
            s_dir_rep = (
                s_dir_runs[0]
                if len(s_dir_runs) == 1
                else _build_ensemble_rollout(eid, s_dir_runs, label=f"scale_direct:{scale_model}")
            )
            metrics_by_variant[f"scale_emwm:{scale_model}"][eid] = evaluate_rollout(
                s_emwm_rep, actual, realized_champion_deltas=ev_realized
            )
            metrics_by_variant[f"scale_direct:{scale_model}"][eid] = evaluate_rollout(
                s_dir_rep, actual
            )

    # -----------------------------------------------------------------------
    # Step 5: Epistemic Calibration, Two-Sided UCB Report & Quantitative Say-Do
    # -----------------------------------------------------------------------
    uncertainty_cal = compute_uncertainty_calibration(list(decompositions.values()))
    direct_uncertainty_cal = compute_uncertainty_calibration(list(direct_decompositions.values()))

    ucb_report: UCBExplorationReport | None = None
    ucb_dict: dict[str, Any] | None = None
    if run_ucb_live:
        eval_by_id = {
            s.scenario_id: _aggregate_scenario_runs(s, ucb_runs_by_scenario[s.scenario_id])
            for s in ucb_grid
        }
        ucb_report = build_ucb_report_from_evals(
            ucb_grid,
            eval_by_id,
            model_aliases=models,
            seeds=ucb_seeds,
            horizon_weeks=ucb_horizon,
            budget=ucb_budget,
            beta=ucb_beta,
        )
        ucb_dict = asdict(ucb_report)
    elif ucb_json_path is not None and ucb_json_path.exists():
        ucb_dict = json.loads(ucb_json_path.read_text(encoding="utf-8"))

    # Aggregate Champion Say-Do across all 3 models (ensemble view) & no-dossiers comparison
    ens_champ_rollouts = {
        ev.event_id: [r for rs in emwm_named[ev.event_id].values() for r in rs]
        for ev in events
    }
    actor_say_do, event_actor_say_do = _compute_champion_say_do_stats(
        ens_champ_rollouts, realized_deltas_by_event=realized_deltas_by_event
    )

    no_dossiers_actor_say_do: list[dict[str, Any]] = []
    primary_seed_actor_say_do: list[dict[str, Any]] = []
    if not skip_ablations and ablation_no_dossiers:
        nd_rollouts = {ev.event_id: [ablation_no_dossiers[ev.event_id]] for ev in events}
        no_dossiers_actor_say_do, _ = _compute_champion_say_do_stats(
            nd_rollouts, realized_deltas_by_event=realized_deltas_by_event
        )
        p0_rollouts = {ev.event_id: [emwm_named[ev.event_id][primary_model][0]] for ev in events}
        primary_seed_actor_say_do, _ = _compute_champion_say_do_stats(
            p0_rollouts, realized_deltas_by_event=realized_deltas_by_event
        )

    v1_checkpoint = _load_v1_checkpoint(v1_summary_path)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t_suite_start, 2),
        "config": {
            "models": list(models),
            "primary_model": primary_model,
            "scale_model": scale_model,
            "seeds": [int(s) for s in seeds],
            "horizon_weeks": horizon_weeks,
            "ucb_seeds": [int(s) for s in ucb_seeds],
            "ucb_horizon": ucb_horizon,
            "ucb_budget": ucb_budget,
            "ucb_beta": ucb_beta,
            "ucb_two_sided": True,
            "skip_ablations": skip_ablations,
            "skip_ucb": skip_ucb,
            "ucb_json": _to_portable_path(ucb_json_path),
            "chronos_model_id": chronos_model_id,
            "chronos_backend": chronos_backend,
            "chronos_resolved_name": chronos_resolved_name,
            "chronos_cache_path": _to_portable_path(Path(chronos_cache_path)),
            "cache_path": _to_portable_path(Path(cache_path)),
            "event_ids": [e.event_id for e in events],
            "scale_event_ids": [e.event_id for e in scale_events] if scale_model else [],
        },
        "events": events,
        "dev_event_ids": [e.event_id for e in dev_events],
        "post_event_ids": [e.event_id for e in post_events],
        "scale_event_ids": [e.event_id for e in scale_events] if scale_model else [],
        "actual_by_event": actual_by_event,
        "emwm_named": emwm_named,
        "emwm_anon": emwm_anon,
        "ensemble_rollouts": ensemble_rollouts,
        "direct_named": direct_named,
        "direct_anon": direct_anon,
        "direct_ensemble_rollouts": direct_ensemble_rollouts,
        "arx_results": arx_results,
        "arx_frozen_results": arx_frozen_results,
        "chronos_results": chronos_results,
        "rssm_results": rssm_results,
        "ablation_no_dossiers": ablation_no_dossiers,
        "ablation_no_constraints": ablation_no_constraints,
        "ablation_no_seasonality": ablation_no_seasonality,
        "scale_emwm": scale_emwm,
        "scale_direct": scale_direct,
        "metrics_by_variant": metrics_by_variant,
        "decompositions": decompositions,
        "direct_decompositions": direct_decompositions,
        "uncertainty_calibration": uncertainty_cal,
        "direct_uncertainty_calibration": direct_uncertainty_cal,
        "actor_say_do": actor_say_do,
        "primary_seed_actor_say_do": primary_seed_actor_say_do,
        "no_dossiers_actor_say_do": no_dossiers_actor_say_do,
        "event_actor_say_do": event_actor_say_do,
        "ucb_report": ucb_report,
        "ucb_dict": ucb_dict,
        "v1_checkpoint": v1_checkpoint,
        "client_stats": client_stats_by_model,
    }


# ---------------------------------------------------------------------------
# Artifact Generators (Figs 1, 2, 3 + Table 1 + Say-Do Table + Report)
# ---------------------------------------------------------------------------


def generate_fig1_trajectories_v2(bundle: dict[str, Any], out_path: Path) -> Path:
    """Fig 1 (v2): 8-week WTI & ULSD crack trajectories vs. Chronos, RSSM, Direct LLM, ARX/GARCH."""
    events: list[PolicyEvent] = bundle["events"]
    ev_by_id = {e.event_id: e for e in events}
    chosen_ids = [eid for eid in FIG1_PRIORITY_EVENTS if eid in ev_by_id]
    if len(chosen_ids) < min(5, len(events)):
        for ev in events:
            if ev.event_id not in chosen_ids and len(chosen_ids) < min(5, len(events)):
                chosen_ids.append(ev.event_id)

    n_cols = len(chosen_ids)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.1 * n_cols, 7.6), sharex=True)
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    horizon = bundle["config"]["horizon_weeks"]
    weeks = np.arange(0, horizon + 1)
    chronos_lbl = (
        "Chronos TSFM"
        if bundle["config"]["chronos_resolved_name"].startswith("chronos:")
        else "Chronos (Fallback)"
    )

    for col, eid in enumerate(chosen_ids):
        ev = ev_by_id[eid]
        actual = bundle["actual_by_event"][eid]
        decomp: UncertaintyDecomposition = bundle["decompositions"][eid]
        direct = bundle["direct_ensemble_rollouts"][eid]
        arx = bundle["arx_results"][eid]
        chronos = bundle["chronos_results"][eid]
        rssm = bundle["rssm_results"][eid]
        ens_m: EventMetrics = bundle["metrics_by_variant"]["emwm_ensemble"][eid]

        act_wti = np.array([s.wti_price for s in actual])
        act_crk = np.array([s.crack_spread for s in actual])

        sim_wti = np.array(decomp.weekly_wti_mean)
        sim_wti_epist = np.array(decomp.weekly_wti_epistemic_std)
        sim_wti_tot = np.sqrt(np.array(decomp.weekly_wti_stat_std) ** 2 + sim_wti_epist ** 2)

        sim_crk = np.array(decomp.weekly_crack_mean)
        sim_crk_epist = np.array(decomp.weekly_crack_epistemic_std)
        sim_crk_tot = np.sqrt(np.array(decomp.weekly_crack_stat_std) ** 2 + sim_crk_epist ** 2)

        chr_wti = np.array([s.wti_price for s in chronos.weekly_states])
        chr_crk = np.array([s.crack_spread for s in chronos.weekly_states])
        rss_wti = np.array([s.wti_price for s in rssm.weekly_states])
        rss_crk = np.array([s.crack_spread for s in rssm.weekly_states])
        dir_wti = np.array([s.wti_price for s in direct.weekly_states])
        dir_crk = np.array([s.crack_spread for s in direct.weekly_states])
        arx_wti = np.array([s.wti_price for s in arx.weekly_states])
        arx_crk = np.array([s.crack_spread for s in arx.weekly_states])

        split_tag = "Post-Cutoff" if ev.split == "test_post_cutoff" else "Pre-2025"
        shock_tag = f"{ev.initial_supply_shock_mbd:+.2f} mb/d"
        short_lbl = SHORT_EVENT_LABELS.get(eid, eid)

        # Row 0: WTI Spot Price
        ax_w = axes[0, col]
        ax_w.fill_between(
            weeks,
            sim_wti - sim_wti_tot,
            sim_wti + sim_wti_tot,
            color=PALETTE["emwm_band"],
            alpha=0.35,
            label="EMWM v2 ±1σ (Epist+Stat)" if col == 0 else None,
        )
        ax_w.plot(
            weeks, act_wti, color=PALETTE["actual"], linewidth=2.4, marker="o", markersize=3.8,
            label="Actual" if col == 0 else None, zorder=5
        )
        ax_w.plot(
            weeks, sim_wti, color=PALETTE["emwm"], linewidth=2.2, marker="s", markersize=3.5,
            label="Full EMWM v2" if col == 0 else None, zorder=4
        )
        ax_w.plot(
            weeks, chr_wti, color=PALETTE["chronos"], linewidth=1.7, linestyle="-.",
            label=chronos_lbl if col == 0 else None, zorder=3
        )
        ax_w.plot(
            weeks, rss_wti, color=PALETTE["rssm"], linewidth=1.5, linestyle=(0, (3, 1, 1, 1)),
            label="Neural Latent (ESN-MLP)" if col == 0 else None, zorder=3
        )
        ax_w.plot(
            weeks, dir_wti, color=PALETTE["direct"], linewidth=1.5, linestyle="--",
            label="Direct LLM" if col == 0 else None, zorder=2
        )
        ax_w.plot(
            weeks, arx_wti, color=PALETTE["arx"], linewidth=1.5, linestyle=":",
            label="ARX/GARCH" if col == 0 else None, zorder=2
        )
        ax_w.set_title(
            f"{short_lbl} ({shock_tag})\n[{split_tag}] WTI RMSE=${ens_m.wti_rmse_usd:.2f}",
            fontsize=9.2,
            fontweight="bold",
        )
        if col == 0:
            ax_w.set_ylabel("WTI Spot ($/bbl)", fontsize=10, fontweight="bold")
        ax_w.grid(alpha=0.25)

        # Row 1: ULSD Crack Spread
        ax_c = axes[1, col]
        ax_c.fill_between(
            weeks,
            sim_crk - sim_crk_tot,
            sim_crk + sim_crk_tot,
            color=PALETTE["emwm_band"],
            alpha=0.35,
        )
        ax_c.plot(weeks, act_crk, color=PALETTE["actual"], linewidth=2.4, marker="o", markersize=3.8, zorder=5)
        ax_c.plot(weeks, sim_crk, color=PALETTE["emwm"], linewidth=2.2, marker="s", markersize=3.5, zorder=4)
        ax_c.plot(weeks, chr_crk, color=PALETTE["chronos"], linewidth=1.7, linestyle="-.", zorder=3)
        ax_c.plot(weeks, rss_crk, color=PALETTE["rssm"], linewidth=1.5, linestyle=(0, (3, 1, 1, 1)), zorder=3)
        ax_c.plot(weeks, dir_crk, color=PALETTE["direct"], linewidth=1.5, linestyle="--", zorder=2)
        ax_c.plot(weeks, arx_crk, color=PALETTE["arx"], linewidth=1.5, linestyle=":", zorder=2)
        ax_c.set_title(f"ULSD Crack RMSE=${ens_m.crack_rmse_usd:.2f}", fontsize=9)
        ax_c.set_xlabel("Weeks Since Event (t)", fontsize=9)
        if col == 0:
            ax_c.set_ylabel("ULSD Crack Spread ($/bbl)", fontsize=10, fontweight="bold")
        ax_c.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    models_str = ", ".join(bundle["config"]["models"])
    fig.suptitle(
        f"Fig 1 (v2): 8-Week WTI & ULSD Crack Trajectories vs. All Baselines ({models_str})",
        fontsize=12.5,
        fontweight="bold",
        y=1.05,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2_cot_and_say_do_v2(bundle: dict[str, Any], out_path: Path) -> Path:
    """Fig 2 (v2): CFTC COT flow correlation (pre-2025 + post-cutoff flows) & Quantitative Say-Do."""
    ens_sum = _summarize_metrics(list(bundle["metrics_by_variant"]["emwm_ensemble"].values()))
    arx_sum = _summarize_metrics(list(bundle["metrics_by_variant"]["arx_garch"].values()))
    rssm_sum = _summarize_metrics(list(bundle["metrics_by_variant"]["rssm"].values()))

    events: list[PolicyEvent] = bundle["events"]
    ev_ids = [e.event_id for e in events]
    post_ids = [e.event_id for e in events if e.split == "test_post_cutoff"]
    showcase_pre = "2023_09_ru_diesel_ban" if "2023_09_ru_diesel_ban" in ev_ids else ev_ids[0]
    showcase_post: str | None = None
    for cand in ("2025_04_opec_accelerated_unwind", "2025_10_us_rosneft_lukoil_sanctions"):
        if cand in post_ids and cand != showcase_pre:
            showcase_post = cand
            break
    if showcase_post is None and post_ids and post_ids[0] != showcase_pre:
        showcase_post = post_ids[0]

    fig = plt.figure(figsize=(14.4, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.32, wspace=0.22)
    ax00 = fig.add_subplot(gs[0, 0])
    ax10 = fig.add_subplot(gs[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])

    # --- Panel A (Top-Left): Mean CFTC COT Weekly Flow Correlation (EMWM v2 vs ARX vs RSSM) ---
    groups = ["Producer /\nMerchant", "Swap\nDealers", "Managed\nMoney", "Mean\nAll Groups"]
    sim_vals = [
        ens_sum["cot_corr_producer"] or 0.0,
        ens_sum["cot_corr_swap_dealer"] or 0.0,
        ens_sum["cot_corr_managed_money"] or 0.0,
        ens_sum["cot_corr_mean"] or 0.0,
    ]
    arx_vals = [
        arx_sum["cot_corr_producer"] or 0.0,
        arx_sum["cot_corr_swap_dealer"] or 0.0,
        arx_sum["cot_corr_managed_money"] or 0.0,
        arx_sum["cot_corr_mean"] or 0.0,
    ]
    rssm_vals = [
        rssm_sum["cot_corr_producer"] or 0.0,
        rssm_sum["cot_corr_swap_dealer"] or 0.0,
        rssm_sum["cot_corr_managed_money"] or 0.0,
        rssm_sum["cot_corr_mean"] or 0.0,
    ]
    x = np.arange(len(groups))
    w = 0.26
    b1 = ax00.bar(x - w, sim_vals, width=w, color=PALETTE["emwm"], label="Full EMWM v2 (Layer 2B)")
    b2 = ax00.bar(x, arx_vals, width=w, color=PALETTE["arx"], alpha=0.85, label="ARX/GARCH")
    b3 = ax00.bar(x + w, rssm_vals, width=w, color=PALETTE["rssm"], alpha=0.80, label="Neural Latent (ESN-MLP)")
    ax00.axhline(0.0, color="#374151", linewidth=0.9)
    ax00.set_xticks(x)
    ax00.set_xticklabels(groups, fontsize=9)
    ax00.set_ylabel("Mean Pearson r (Weekly Flows)", fontsize=9.5)
    ax00.set_ylim(-0.65, 0.85)
    ax00.set_title(f"A. CFTC COT Flow Correlation ({len(events)} Golden Events)", fontsize=10.5, fontweight="bold")
    ax00.grid(axis="y", alpha=0.25)
    ax00.legend(fontsize=8)
    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax00.text(
            bar.get_x() + bar.get_width() / 2,
            h + (0.025 if h >= 0 else -0.05),
            f"{h:+.2f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=7.2,
        )

    # --- Panel B (Top-Right): Cumulative COT Net Flows (Pre-2025 Cut + Post-Cutoff Unwind/Shock) ---
    grp_specs = [
        ("producer", "Producer/Hedger", "#B91C1C"),
        ("swap_dealer", "Swap Dealer", "#D97706"),
        ("managed_money", "Managed Money", "#1D4ED8"),
    ]

    def _plot_cot_cum(ax: Any, eid: str, title_prefix: str, *, show_ylabel: bool, show_legend: bool) -> None:
        actual_sc = bundle["actual_by_event"][eid]
        ens_sc: RolloutResult = bundle["ensemble_rollouts"][eid]
        n_steps = min(len(actual_sc), len(ens_sc.weekly_states))
        weeks = np.arange(0, n_steps)
        for grp, label, color in grp_specs:
            sim_cum = np.array(
                [
                    (ens_sc.weekly_states[t].cot_net_by_group[grp] - ens_sc.weekly_states[0].cot_net_by_group[grp]) / 1000.0
                    for t in range(n_steps)
                ]
            )
            act_cum = np.array(
                [
                    (actual_sc[t].cot_net_by_group[grp] - actual_sc[0].cot_net_by_group[grp]) / 1000.0
                    for t in range(n_steps)
                ]
            )
            ax.plot(weeks, sim_cum, color=color, linewidth=2.0, marker="s", markersize=3.0, label=f"{label} (Sim)")
            ax.plot(weeks, act_cum, color=color, linewidth=1.4, linestyle="--", alpha=0.75, label=f"{label} (Actual)")
        ax.axhline(0.0, color="#374151", linewidth=0.8)
        ax.set_title(f"{title_prefix}: {SHORT_EVENT_LABELS.get(eid, eid)}", fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Weeks (t)", fontsize=8.5)
        if show_ylabel:
            ax.set_ylabel("Cum. Net Flow (k Contracts)", fontsize=9)
        ax.grid(alpha=0.25)
        if show_legend:
            ax.legend(fontsize=6.5, ncol=1, loc="best")

    if showcase_post is not None:
        sub_gs = gs[0, 1].subgridspec(1, 2, wspace=0.22)
        ax01_l = fig.add_subplot(sub_gs[0, 0])
        ax01_r = fig.add_subplot(sub_gs[0, 1])
        _plot_cot_cum(ax01_l, showcase_pre, "B1. Pre-2025 Cut", show_ylabel=True, show_legend=True)
        _plot_cot_cum(ax01_r, showcase_post, "B2. Post-Cutoff", show_ylabel=False, show_legend=False)
    else:
        ax01 = fig.add_subplot(gs[0, 1])
        _plot_cot_cum(ax01, showcase_pre, "B. Cumulative COT Net Flows", show_ylabel=True, show_legend=True)

    # --- Panel C (Bottom-Left): Quantitative Champion Say vs. Do vs. JODI/IEA Realized ---
    actor_stats: list[dict[str, Any]] = bundle["actor_say_do"]
    if actor_stats:
        a_labels = [a["display_name"].replace(" / ", "/\n") for a in actor_stats]
        say_vals = [a["mean_say"] for a in actor_stats]
        do_vals = [a["mean_do"] for a in actor_stats]
        real_vals = [a.get("mean_realized") or 0.0 for a in actor_stats]
        err_vals = [a.get("mean_realized_error") for a in actor_stats]
        xa = np.arange(len(a_labels))
        bw = 0.26
        ax10.bar(xa - bw, say_vals, width=bw, color="#64748B", label='Implied "Say"')
        ax10.bar(xa, do_vals, width=bw, color="#1D4ED8", label='Sim "Do" (% Spare)')
        ax10.bar(xa + bw, real_vals, width=bw, color="#059669", label="Realized (JODI/IEA)")
        for i, err in enumerate(err_vals):
            top_y = max(say_vals[i], do_vals[i], real_vals[i], 0.0) + 0.04
            tag_txt = f"MAE={err:.2f}" if err is not None else f"|Gap|={actor_stats[i]['mean_abs_gap']:.2f}"
            ax10.text(xa[i], top_y, tag_txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B91C1C")
        ax10.axhline(0.0, color="#374151", linewidth=0.9)
        ax10.set_xticks(xa)
        ax10.set_xticklabels(a_labels, fontsize=8)
        ax10.set_ylim(-0.65, 0.85)
        ax10.legend(fontsize=8, loc="lower right")
    ax10.set_ylabel("Normalized Supply Signal / Delta (% Spare)", fontsize=9.5)
    ax10.set_title("C. Quantitative Champion Say–Do vs. JODI/IEA Realized", fontsize=10.5, fontweight="bold")
    ax10.grid(axis="y", alpha=0.25)

    # --- Panel D (Bottom-Right): Grounded vs. --no-dossiers Realized MAE (or Redirect Mix) ---
    nd_stats: list[dict[str, Any]] = bundle.get("no_dossiers_actor_say_do") or []
    p0_stats: list[dict[str, Any]] = bundle.get("primary_seed_actor_say_do") or actor_stats
    nd_by_actor = {r["actor"]: r for r in nd_stats}
    has_grounding_mae = bool(
        p0_stats
        and nd_by_actor
        and any(a.get("mean_realized_error") is not None for a in p0_stats)
    )
    if has_grounding_mae:
        a_labels = [a["display_name"].replace(" / ", "/\n") for a in p0_stats]
        xa = np.arange(len(a_labels))
        full_mae = [a.get("mean_realized_error") or 0.0 for a in p0_stats]
        nd_mae = [nd_by_actor.get(a["actor"], {}).get("mean_realized_error") or 0.0 for a in p0_stats]
        bw = 0.34
        primary = bundle["config"]["primary_model"]
        b_full = ax11.bar(xa - bw / 2, full_mae, width=bw, color=PALETTE["emwm"], label=f"Grounded ({primary})")
        b_nd = ax11.bar(xa + bw / 2, nd_mae, width=bw, color=PALETTE["no_dossiers"], alpha=0.85, label="Ablation: --no-dossiers")
        for bar in list(b_full) + list(b_nd):
            h = bar.get_height()
            ax11.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax11.set_xticks(xa)
        ax11.set_xticklabels(a_labels, fontsize=8)
        ax11.set_ylabel("Realized Production MAE (% Spare, lower = better)", fontsize=9)
        ax11.set_title("D. Grounded Dossiers vs. Ungrounded Say–Do Error (JODI)", fontsize=10.5, fontweight="bold")
        ax11.legend(fontsize=8.5, loc="upper right")
        ax11.set_ylim(0, max(max(full_mae + nd_mae) * 1.25, 0.35))
        ax11.grid(axis="y", alpha=0.25)
    elif actor_stats:
        a_labels = [a["display_name"].replace(" / ", "/\n") for a in actor_stats]
        xa = np.arange(len(a_labels))
        low_p = np.array([a["redirect_low_pct"] for a in actor_stats])
        med_p = np.array([a["redirect_medium_pct"] for a in actor_stats])
        hi_p = np.array([a["redirect_high_pct"] for a in actor_stats])
        ax11.bar(xa, low_p, width=0.52, color="#CBD5E1", label="Low Redirect")
        ax11.bar(xa, med_p, width=0.52, bottom=low_p, color="#F59E0B", label="Medium Redirect")
        ax11.bar(xa, hi_p, width=0.52, bottom=low_p + med_p, color="#DC2626", label="High Redirect")
        for i, a in enumerate(actor_stats):
            ax11.text(xa[i], 103, f"Conf={a['mean_confidence']:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax11.set_xticks(xa)
        ax11.set_xticklabels(a_labels, fontsize=8)
        ax11.set_ylim(0, 118)
        ax11.set_ylabel("Export Redirect Intent Share (%)", fontsize=9.5)
        ax11.set_title("D. Export Rerouting Intent & Strategic Confidence", fontsize=10.5, fontweight="bold")
        ax11.legend(fontsize=8.5, loc="lower right")
        ax11.grid(axis="y", alpha=0.25)

    models_str = ", ".join(bundle["config"]["models"])
    fig.suptitle(
        f"Fig 2 (v2): CFTC COT Heterogeneous Flows & Quantitative JODI Say–Do Validation ({models_str})",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.07, hspace=0.34, wspace=0.26)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig3_uncertainty_and_ucb_v2(bundle: dict[str, Any], out_path: Path) -> Path:
    """Fig 3 (v2): 3-model epistemic calibration + Two-Sided UCB Fragility Landscape & Recall Curves."""
    decomps: dict[str, UncertaintyDecomposition] = bundle["decompositions"]
    cal = bundle["uncertainty_calibration"]
    ev_by_id = {e.event_id: e for e in bundle["events"]}
    ucb_dict = bundle.get("ucb_dict")

    n_panels = 3 if ucb_dict is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 5.0))
    if n_panels == 1:
        axes = [axes]

    # --- Panel A: 3-Model Epistemic Uncertainty vs. OOS Error Calibration ---
    ax0 = axes[0]
    xs_dev, ys_dev, lbls_dev = [], [], []
    xs_post, ys_post, lbls_post = [], [], []
    for eid, d in decomps.items():
        if d.ensemble_wti_rmse_usd is None:
            continue
        x_val = d.wti_path_mean_epistemic_std
        if (cal.get("mean_epistemic_std_wti") or 0.0) == 0.0 and d.wti_path_mean_stat_std > 0.0:
            x_val = d.wti_path_mean_stat_std
        y_val = d.ensemble_wti_rmse_usd
        lbl = SHORT_EVENT_LABELS.get(eid, eid)
        if ev_by_id[eid].split == "test_post_cutoff":
            xs_post.append(x_val)
            ys_post.append(y_val)
            lbls_post.append(lbl)
        else:
            xs_dev.append(x_val)
            ys_dev.append(y_val)
            lbls_dev.append(lbl)

    if xs_dev:
        ax0.scatter(xs_dev, ys_dev, s=68, color=PALETTE["dev"], edgecolor="white", linewidth=0.8, label="Pre-2025 Dev", zorder=3)
    if xs_post:
        ax0.scatter(xs_post, ys_post, s=78, marker="D", color=PALETTE["post"], edgecolor="white", linewidth=0.8, label="Post-Cutoff 2025–26", zorder=3)

    all_x = np.array(xs_dev + xs_post, dtype=float)
    all_y = np.array(ys_dev + ys_post, dtype=float)
    slope, intercept = (None, None)
    if len(all_x) >= 2 and np.std(all_x) > 1e-9:
        slope, intercept = np.polyfit(all_x, all_y, 1)
        x_line = np.linspace(float(np.min(all_x)), float(np.max(all_x)), 40)
        ax0.plot(x_line, slope * x_line + intercept, color="#4B5563", linestyle="--", linewidth=1.4, label="OLS Fit", zorder=2)

    # Annotate selectively with generous collision spacing & clean white pill backgrounds
    pts = sorted(
        zip(xs_dev + xs_post, ys_dev + ys_post, lbls_dev + lbls_post),
        key=lambda item: item[1],
        reverse=True,
    )
    x_max = float(np.max(all_x)) if len(all_x) else 1.0
    x_span = max(float(np.ptp(all_x)), 1e-6) if len(all_x) else 1.0
    y_span = max(float(np.ptp(all_y)), 1e-6) if len(all_y) else 1.0
    placed: list[tuple[float, float]] = []
    for xv, yv, txt in pts:
        # Skip dense interior annotations if too close to already-placed higher-RMSE points
        if any(abs(xv - px) < 0.24 * x_span and abs(yv - py) < 0.18 * y_span for px, py in placed):
            continue
        near_right = (x_max - xv) < 0.28 * x_span
        dx = -7 if near_right else 7
        ha = "right" if near_right else "left"
        # Place labels cleanly away from the OLS fit line
        if slope is not None and intercept is not None and yv < (slope * xv + intercept):
            dy, va = -10, "top"
        else:
            dy, va = 5, "bottom"
        ax0.annotate(
            txt,
            (xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.3,
            alpha=0.95,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
            zorder=4,
        )
        placed.append((xv, yv))
    ax0.margins(x=0.14, y=0.16)

    r_epist = cal.get("epistemic_vs_wti_rmse_corr")
    rho_epist = cal.get("epistemic_vs_wti_rmse_spearman")
    r_tot = cal.get("total_unc_vs_wti_rmse_corr")
    r_str = f"r(epist)={r_epist:+.2f}" if r_epist is not None else "r(epist)=n/a"
    rho_str = f"ρ={rho_epist:+.2f}" if rho_epist is not None else ""
    rt_str = f"r(tot)={r_tot:+.2f}" if r_tot is not None else ""
    ax0.set_title(f"A. 3-Model Epistemic Unc. vs. OOS Error\n{r_str}  {rho_str}  {rt_str}".strip(), fontsize=10, fontweight="bold")
    x_label = (
        "Cross-Model Epistemic Std ($/bbl WTI)"
        if (cal.get("mean_epistemic_std_wti") or 0.0) > 0.0
        else "Within-Model Statistical Std ($/bbl WTI)"
    )
    ax0.set_xlabel(x_label, fontsize=9)
    ax0.set_ylabel("Realized 8-Week WTI RMSE ($/bbl)", fontsize=9)
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8, loc="best")

    # --- Panel B: Two-Sided 40-Scenario Fragility Landscape (Upside Squeeze vs. Downside VaR Crash) ---
    if ucb_dict is not None:
        ax1 = axes[1]
        all_sc = ucb_dict.get("all_scenarios", [])
        ucb_selected = set(ucb_dict.get("ucb_selected_order", []))
        sm = ucb_dict["summary_metrics"]

        # Deterministic tiny horizontal jitter by (framing, inventory, crowding) so all 40 points are visible
        jitter_map = {
            ("temporary", "ample", "neutral"): -0.18,
            ("temporary", "ample", "crowded"): -0.12,
            ("temporary", "tight", "neutral"): -0.06,
            ("temporary", "tight", "crowded"): 0.00,
            ("permanent", "ample", "neutral"): 0.06,
            ("permanent", "ample", "crowded"): 0.12,
            ("permanent", "tight", "neutral"): 0.18,
            ("permanent", "tight", "crowded"): 0.24,
        }
        up_x, up_y, up_s, up_edge = [], [], [], []
        dn_x, dn_y, dn_s, dn_edge = [], [], [], []
        sel_x, sel_y = [], []
        for sc in all_sc:
            jx = float(sc["shock_mbd"]) + jitter_map.get(
                (sc["framing"], sc["inventory_regime"], sc["crowding_regime"]), 0.0
            )
            ty = float(sc["tail_impact"])
            sz = 48 + 18 * float(sc.get("var_cascade_intensity", 0.0))
            is_sel = sc["scenario_id"] in ucb_selected
            if float(sc["shock_mbd"]) < 0.0:
                up_x.append(jx)
                up_y.append(ty)
                up_s.append(sz)
                up_edge.append("#111827" if is_sel else "white")
            else:
                dn_x.append(jx)
                dn_y.append(ty)
                dn_s.append(sz)
                dn_edge.append("#111827" if is_sel else "white")
            if is_sel:
                sel_x.append(jx)
                sel_y.append(ty)

        if up_x:
            ax1.scatter(
                up_x, up_y, s=up_s, color=PALETTE["upside"], alpha=0.78,
                edgecolors=up_edge, linewidths=1.3, label="Upside Squeeze (<0 mb/d)", zorder=3
            )
        if dn_x:
            ax1.scatter(
                dn_x, dn_y, s=dn_s, marker="D", color=PALETTE["downside"], alpha=0.80,
                edgecolors=dn_edge, linewidths=1.3, label="Downside Unwind/VaR (>0 mb/d)", zorder=3
            )
        if sel_x:
            ax1.scatter(
                sel_x, sel_y, s=115, facecolors="none", edgecolors="#111827", linewidths=1.5,
                label="Explored by UCB", zorder=4
            )
        ax1.axvline(0.0, color="#6B7280", linestyle="--", linewidth=1.0)
        up_found = int(sm.get("ucb_upside_top2_found", 0))
        dn_found = int(sm.get("ucb_downside_top2_found", 0))
        ax1.set_title(
            f"B. Two-Sided 40-Grid Fragility Landscape\nUCB Found Top-2: Upside={up_found}/2, Downside={dn_found}/2",
            fontsize=10,
            fontweight="bold",
        )
        ax1.set_xlabel("Supply Shock (mb/d; Negative=Embargo, Positive=Unwind)", fontsize=8.8)
        ax1.set_ylabel("Tail Impact Score (|ΔWTI%| + |ΔCrack| + 2·VaR)", fontsize=8.8)
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=7.6, loc="upper center")

        # --- Panel C: Top-K Fragility Recall Discovery Curves ---
        ax2 = axes[2]
        budget = int(ucb_dict["budget"])
        top_k = int(ucb_dict["top_k_target"])
        steps = np.arange(1, budget + 1)
        curves = ucb_dict["curves"]

        ax2.plot(
            steps, np.array(curves["ucb"]["top_k_recall"]) * 100.0,
            color=PALETTE["emwm"], linewidth=2.4, marker="o", markersize=4,
            label=f"UCB (AUC={sm['ucb_auc_recall']:.3f})"
        )
        ax2.plot(
            steps, np.array(curves["naive_largest_shock"]["top_k_recall"]) * 100.0,
            color=PALETTE["direct"], linewidth=2.0, linestyle="--",
            label=f"Naive Largest-Shock (AUC={sm['naive_auc_recall']:.3f})"
        )
        ax2.plot(
            steps, np.array(curves["random"]["top_k_recall"]) * 100.0,
            color="#6B7280", linewidth=2.0, linestyle=":",
            label=f"Random 50-run (AUC={sm['random_auc_recall']:.3f})"
        )
        ax2.set_title(
            f"C. Top-{top_k} Fragility Recall ({ucb_dict['grid_size']}-Grid, Budget={budget})",
            fontsize=10,
            fontweight="bold",
        )
        ax2.set_xlabel("Rollout Budget (Scenarios Evaluated)", fontsize=9)
        ax2.set_ylabel(f"Top-{top_k} Regimes Discovered (%)", fontsize=9)
        ax2.set_ylim(-5, 108)
        ax2.grid(alpha=0.25)
        ax2.legend(fontsize=8, loc="lower right")

    models_str = ", ".join(bundle["config"]["models"])
    fig.suptitle(
        f"Fig 3 (v2): 3-Model Uncertainty Calibration & Two-Sided Active Fragility Discovery ({models_str})",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _fmt_usd(v: float | None) -> str:
    return f"${v:.2f}" if v is not None else "n/a"


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:.1f}%" if v is not None else "n/a"


def _fmt_signed(v: float | None, digits: int = 3) -> str:
    return f"{v:+.{digits}f}" if v is not None else "n/a"


def _fmt_float(v: float | None, digits: int = 3) -> str:
    return f"{v:.{digits}f}" if v is not None else "n/a"


def _compute_v1_vs_v2_comparison(bundle: dict[str, Any]) -> dict[str, Any] | None:
    """Compute apples-to-apples v1 vs. v2 comparison on the shared v1 9-event core + full v2."""
    v1 = bundle.get("v1_checkpoint")
    if not v1:
        return None

    v1_ens_map = v1.get("metrics_by_variant", {}).get("emwm_ensemble", {})
    if not v1_ens_map:
        return None

    v2_ens_map: dict[str, EventMetrics] = bundle["metrics_by_variant"].get("emwm_ensemble", {})
    shared_ids = [eid for eid in v1_ens_map.keys() if eid in v2_ens_map]
    if not shared_ids:
        return None

    ev_split_map = {e.event_id: e.split for e in bundle["events"]}
    shared_dev = [eid for eid in shared_ids if ev_split_map.get(eid) == "dev_pre2025"]
    shared_post = [eid for eid in shared_ids if ev_split_map.get(eid) == "test_post_cutoff"]

    def _pair(id_list: list[str]) -> dict[str, Any]:
        v1_s = _summarize_metric_dicts([v1_ens_map[eid] for eid in id_list])
        v2_s = _summarize_metrics([v2_ens_map[eid] for eid in id_list])
        return {"n": len(id_list), "v1": v1_s, "v2": v2_s}

    return {
        "v1_tag": v1.get("tag", "v1"),
        "v1_models": v1.get("config", {}).get("models", []),
        "shared_event_ids": shared_ids,
        "shared_all": _pair(shared_ids),
        "shared_dev": _pair(shared_dev),
        "shared_post": _pair(shared_post),
        "v2_full_all": _summarize_metrics(list(v2_ens_map.values())),
        "v2_full_post": _summarize_metrics(
            [v2_ens_map[eid] for eid in bundle["post_event_ids"] if eid in v2_ens_map]
        ),
        "v1_epistemic_r": v1.get("uncertainty_calibration", {}).get("epistemic_vs_wti_rmse_corr"),
        "v2_epistemic_r": bundle["uncertainty_calibration"].get("epistemic_vs_wti_rmse_corr"),
        "v1_ucb_auc": (v1.get("ucb_summary") or {}).get("ucb_auc_recall"),
        "v2_ucb_auc": (bundle.get("ucb_dict") or {}).get("summary_metrics", {}).get("ucb_auc_recall"),
    }


def generate_tables_v2(
    bundle: dict[str, Any],
    *,
    out_dir: Path,
    tag: str,
) -> tuple[Path, Path, Path, dict[str, Any] | None, dict[str, Any]]:
    """Generate Table 1 (Markdown + CSV) and National Champion Say-Do Markdown table for v2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models = bundle["config"]["models"]
    primary = bundle["config"]["primary_model"]
    scale_model = bundle["config"].get("scale_model")
    chronos_resolved = bundle["config"]["chronos_resolved_name"]
    dev_ids = set(bundle["dev_event_ids"])
    post_ids = set(bundle["post_event_ids"])
    scale_ids = set(bundle.get("scale_event_ids") or [])
    all_ids = [e.event_id for e in bundle["events"]]
    mv: dict[str, dict[str, EventMetrics]] = bundle["metrics_by_variant"]

    def _subset_summary(variant: str, id_filter: set[str] | None = None) -> dict[str, Any]:
        items = [
            m for eid, m in mv.get(variant, {}).items() if (id_filter is None or eid in id_filter)
        ]
        return _summarize_metrics(items)

    # Ordered rows for Table 1A (all 5 model families + ablations)
    table1a_specs: list[tuple[str, str]] = [
        ("emwm_ensemble", "**Full EMWM v2 (3-Model Ensemble)**" if len(models) >= 3 else "**Full EMWM v2 (Ensemble)**"),
    ]
    for alias in models:
        table1a_specs.append((f"emwm:{alias}", f"Full EMWM v2 (`{alias}`)"))
    table1a_specs.append(("direct_ensemble", "Direct LLM (Ensemble)"))
    for alias in models:
        table1a_specs.append((f"direct:{alias}", f"Direct LLM (`{alias}`)"))
    table1a_specs.append(("arx_garch", "Classical ARX/GARCH (Expanding)"))
    table1a_specs.append(("arx_garch_frozen_2021", "Classical ARX/GARCH (Frozen 2010–2021)"))
    table1a_specs.append(("chronos", f"Chronos TSFM (`{chronos_resolved}`)"))
    table1a_specs.append(("rssm", "Neural Latent State (ESN-MLP 2010–2021)"))
    if not bundle["config"]["skip_ablations"]:
        table1a_specs.append(("ablation_no_dossiers", f"Ablation: `--no-dossiers` (`{primary}`, seed={bundle['config']['seeds'][0]})"))
        table1a_specs.append(("ablation_no_constraints", f"Ablation: `--no-constraints` (`{primary}`, seed={bundle['config']['seeds'][0]})"))
        table1a_specs.append(("ablation_no_seasonality", f"Ablation: `--no-seasonality` (`{primary}`, seed={bundle['config']['seeds'][0]})"))

    md: list[str] = [
        f"# Table 1 (v2): 5-Family Benchmark, Memorization Audit, Ablations & v1→v2 Progression (`{tag}`)",
        "",
        f"- **Generated (UTC):** `{bundle['generated_at_utc']}`",
        f"- **Core Models:** `{', '.join(models)}` | **Scale Model:** `{scale_model or 'none'}` | **Seeds:** `{bundle['config']['seeds']}` | **Horizon:** `{bundle['config']['horizon_weeks']}` weeks",
        f"- **Golden Events:** `{len(all_ids)}` total (`{len(dev_ids)}` pre-2025 dev + `{len(post_ids)}` strictly post-cutoff 2025–2026)",
        f"- **Chronos Backend:** `{chronos_resolved}`",
        "",
        "## 1A. Main 5-Family Model Benchmark (All Events vs. Pre-2025 vs. Post-Cutoff 2025–2026)",
        "",
        "| Model / Variant | Split | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Gap | Say–Do Realized Err |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    csv_rows: list[dict[str, Any]] = []
    for var_key, label in table1a_specs:
        for split_label, id_filter in (
            ("All Events", None),
            ("Pre-2025 Dev", dev_ids),
            ("Post-Cutoff 2025–26", post_ids),
        ):
            s = _subset_summary(var_key, id_filter)
            if s["n_events"] == 0:
                continue
            md.append(
                f"| {label} | {split_label} | {s['n_events']} | "
                f"{_fmt_usd(s['wti_rmse'])} | {_fmt_usd(s['crack_rmse'])} | "
                f"{_fmt_pct(s['wti_1w_dir_acc'])} | {_fmt_pct(s['wti_8w_dir_acc'])} | "
                f"{_fmt_signed(s['cot_corr_managed_money'])} | {_fmt_signed(s['cot_corr_mean'])} | "
                f"{_fmt_float(s['say_do_gap'])} | {_fmt_float(s['say_do_realized_error'])} |"
            )
            csv_rows.append({"section": "1A_benchmark", "variant": var_key, "split": split_label, **s})

    # --- Section 1B: Named vs. Anonymized Memorization Audit (All Core Families, Exact Seed Parity) ---
    primary_seed = bundle["config"]["seeds"][0]
    md.extend(
        [
            "",
            f"## 1B. Named vs. Anonymized Memorization Audit (Pre-2025 Events, All Models, `seed={primary_seed}` Parity)",
            "",
            "| Architecture / Model | Named WTI RMSE | Anon WTI RMSE | Δ WTI (Anon − Named) | Named Crack RMSE | Anon Crack RMSE | Δ Crack | Named 8w Dir | Anon 8w Dir |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    mem_specs: list[tuple[str, str, str]] = [
        ("**Full EMWM v2 (Ensemble)**", "emwm_seed0_ensemble", "emwm_anon_ensemble"),
    ]
    for alias in models:
        mem_specs.append((f"Full EMWM v2 (`{alias}`)", f"emwm_seed0:{alias}", f"emwm_anon:{alias}"))
    mem_specs.append(("Direct LLM Baseline (Ensemble)", "direct_seed0_ensemble", "direct_anon_ensemble"))
    for alias in models:
        mem_specs.append((f"Direct LLM (`{alias}`)", f"direct_seed0:{alias}", f"direct_anon:{alias}"))

    for arch_lbl, named_k, anon_k in mem_specs:
        sn = _subset_summary(named_k, dev_ids)
        sa = _subset_summary(anon_k, dev_ids)
        if sn["n_events"] > 0 and sa["n_events"] > 0:
            dwti = round(sa["wti_rmse"] - sn["wti_rmse"], 3)
            dcrk = round(sa["crack_rmse"] - sn["crack_rmse"], 3)
            md.append(
                f"| {arch_lbl} | {_fmt_usd(sn['wti_rmse'])} | {_fmt_usd(sa['wti_rmse'])} | "
                f"{dwti:+.2f} | {_fmt_usd(sn['crack_rmse'])} | {_fmt_usd(sa['crack_rmse'])} | "
                f"{dcrk:+.2f} | {_fmt_pct(sn['wti_8w_dir_acc'])} | {_fmt_pct(sa['wti_8w_dir_acc'])} |"
            )
            csv_rows.append(
                {
                    "section": "1B_memorization_audit",
                    "variant": named_k,
                    "split": "dev_pre2025_named_vs_anon",
                    "n_events": sa["n_events"],
                    "wti_rmse": sa["wti_rmse"],
                    "crack_rmse": sa["crack_rmse"],
                    "named_wti_rmse": sn["wti_rmse"],
                    "anon_wti_rmse": sa["wti_rmse"],
                    "delta_wti_rmse": dwti,
                    "named_crack_rmse": sn["crack_rmse"],
                    "anon_crack_rmse": sa["crack_rmse"],
                    "delta_crack_rmse": dcrk,
                }
            )

    # --- Section 1C: v2 Ablation Progression (Exact Single-Seed Parity on primary_model) ---
    if not bundle["config"]["skip_ablations"]:
        full_seed0_key = f"emwm_seed0:{primary}"
        md.extend(
            [
                "",
                f"## 1C. v2 Grounding, Constraint & Seasonality Ablation Progression (`{primary}`, `seed={primary_seed}` Parity)",
                "",
                "| Variant | Split | WTI RMSE | Δ WTI vs. Full | Crack RMSE | Δ Crack vs. Full | COT Mean Corr | Say–Do Realized Err |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for split_label, id_filter in (
            (f"All {len(all_ids)} Events", None),
            (f"Post-Cutoff 2025–26 (N={len(post_ids)})", post_ids),
        ):
            base = _subset_summary(full_seed0_key, id_filter)
            if base["n_events"] == 0:
                continue
            for v_key, v_lbl in (
                (full_seed0_key, f"**Full EMWM v2 (Grounded + Constrained + Seasonal, seed={primary_seed})**"),
                ("ablation_no_dossiers", "Ablation: `--no-dossiers`"),
                ("ablation_no_constraints", "Ablation: `--no-constraints`"),
                ("ablation_no_seasonality", "Ablation: `--no-seasonality`"),
            ):
                sv = _subset_summary(v_key, id_filter)
                if sv["n_events"] == 0:
                    continue
                dwti = sv["wti_rmse"] - base["wti_rmse"]
                dcrk = sv["crack_rmse"] - base["crack_rmse"]
                md.append(
                    f"| {v_lbl} | {split_label} | {_fmt_usd(sv['wti_rmse'])} | {dwti:+.2f} | "
                    f"{_fmt_usd(sv['crack_rmse'])} | {dcrk:+.2f} | {_fmt_signed(sv['cot_corr_mean'])} | "
                    f"{_fmt_float(sv['say_do_realized_error'])} |"
                )
                csv_rows.append(
                    {
                        "section": "1C_ablations",
                        "variant": v_key,
                        "split": split_label,
                        **sv,
                    }
                )

    # --- Section 1D: v1 -> v2 Progression Table (Apples-to-Apples Shared Core + Full v2) ---
    v1_vs_v2 = _compute_v1_vs_v2_comparison(bundle)
    if v1_vs_v2 is not None:
        md.extend(
            [
                "",
                f"## 1D. v1 → v2 Upgrade Progression (Shared {v1_vs_v2['shared_all']['n']}-Event Core vs. Full {len(all_ids)}-Event v2)",
                "",
                "| Benchmark Split | System | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Realized Err |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for split_lbl, key in (
            ("Shared Core (All)", "shared_all"),
            ("Shared Core (Pre-2025)", "shared_dev"),
            ("Shared Core (Post-Cutoff)", "shared_post"),
        ):
            pair = v1_vs_v2[key]
            if pair["n"] == 0:
                continue
            for sys_lbl, s in (
                ("v1 Frozen Checkpoint (2-Model)", pair["v1"]),
                ("**v2 Full Stack (Ensemble)**", pair["v2"]),
            ):
                md.append(
                    f"| {split_lbl} | {sys_lbl} | {s['n_events']} | "
                    f"{_fmt_usd(s['wti_rmse'])} | {_fmt_usd(s['crack_rmse'])} | "
                    f"{_fmt_pct(s['wti_1w_dir_acc'])} | {_fmt_pct(s['wti_8w_dir_acc'])} | "
                    f"{_fmt_signed(s['cot_corr_managed_money'])} | {_fmt_signed(s['cot_corr_mean'])} | "
                    f"{_fmt_float(s['say_do_realized_error'])} |"
                )
        for full_lbl, s in (
            (f"Full v2 Catalog (All {len(all_ids)})", v1_vs_v2["v2_full_all"]),
            (f"Full v2 Catalog (Post-Cutoff {len(post_ids)})", v1_vs_v2["v2_full_post"]),
        ):
            if s["n_events"] == 0:
                continue
            md.append(
                f"| {full_lbl} | **v2 Full Stack (Ensemble)** | {s['n_events']} | "
                f"{_fmt_usd(s['wti_rmse'])} | {_fmt_usd(s['crack_rmse'])} | "
                f"{_fmt_pct(s['wti_1w_dir_acc'])} | {_fmt_pct(s['wti_8w_dir_acc'])} | "
                f"{_fmt_signed(s['cot_corr_managed_money'])} | {_fmt_signed(s['cot_corr_mean'])} | "
                f"{_fmt_float(s['say_do_realized_error'])} |"
            )

    # --- Section 1E: Model-Scale Comparison (7B/8B/9B vs. 32B/70B on Post-Cutoff 2025-26) ---
    if scale_model and scale_ids:
        md.extend(
            [
                "",
                f"## 1E. Model-Scale Comparison: 7B/8B/9B vs. `{scale_model}` (Post-Cutoff N={len(scale_ids)})",
                "",
                "| Model / Scale Tier | Architecture | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Mean Corr | Say–Do Realized Err |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        scale_rows: list[tuple[str, str, str]] = [
            ("**3-Model Ensemble (7B–9B)**", "Full EMWM v2", "emwm_ensemble"),
        ]
        for alias in models:
            scale_rows.append((f"`{alias}`", "Full EMWM v2", f"emwm:{alias}"))
        scale_rows.append((f"**`{scale_model}` (Large Scale)**", "Full EMWM v2", f"scale_emwm:{scale_model}"))
        scale_rows.append((f"`{primary}`", "Direct LLM", f"direct:{primary}"))
        scale_rows.append((f"`{scale_model}` (Large Scale)", "Direct LLM", f"scale_direct:{scale_model}"))
        for m_lbl, arch_lbl, var_k in scale_rows:
            s = _subset_summary(var_k, scale_ids)
            if s["n_events"] == 0:
                continue
            md.append(
                f"| {m_lbl} | {arch_lbl} | {s['n_events']} | "
                f"{_fmt_usd(s['wti_rmse'])} | {_fmt_usd(s['crack_rmse'])} | "
                f"{_fmt_pct(s['wti_1w_dir_acc'])} | {_fmt_pct(s['wti_8w_dir_acc'])} | "
                f"{_fmt_signed(s['cot_corr_mean'])} | {_fmt_float(s['say_do_realized_error'])} |"
            )
            csv_rows.append({"section": "1E_model_scale", "variant": var_k, "split": "scale_post_cutoff", **s})

    # --- Section 1F: Per-Event Breakdown across All 5 Model Families ---
    md.extend(
        [
            "",
            "## 1F. Per-Event WTI & ULSD Crack-Spread 8-Week RMSE Breakdown (All 5 Model Families)",
            "",
            "| Event ID | Split | Shock | EMWM v2 WTI | Chronos WTI | RSSM WTI | Direct WTI | ARX WTI | EMWM v2 Crack | Chronos Crack | ARX Crack | Epist Std | Stat Std |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ev in bundle["events"]:
        eid = ev.event_id
        m_ens = mv["emwm_ensemble"][eid]
        m_chr = mv["chronos"][eid]
        m_rss = mv["rssm"][eid]
        m_dir = mv["direct_ensemble"][eid]
        m_arx = mv["arx_garch"][eid]
        dec: UncertaintyDecomposition = bundle["decompositions"][eid]
        split_s = "Post-2025" if ev.split == "test_post_cutoff" else "Pre-2025"
        md.append(
            f"| `{eid}` | {split_s} | {ev.initial_supply_shock_mbd:+.2f} | "
            f"${m_ens.wti_rmse_usd:.2f} | ${m_chr.wti_rmse_usd:.2f} | ${m_rss.wti_rmse_usd:.2f} | "
            f"${m_dir.wti_rmse_usd:.2f} | ${m_arx.wti_rmse_usd:.2f} | "
            f"${m_ens.crack_rmse_usd:.2f} | ${m_chr.crack_rmse_usd:.2f} | ${m_arx.crack_rmse_usd:.2f} | "
            f"${dec.wti_path_mean_epistemic_std:.2f} | ${dec.wti_path_mean_stat_std:.2f} |"
        )

    # --- Section 1G: Robustness, Ex-Outlier Sensitivity & Paired Statistical Significance ---
    non_outlier_ids = {eid for eid in all_ids if eid not in EXOGENOUS_OUTLIER_EVENTS}
    sig_baselines: list[tuple[str, str]] = [
        ("direct_ensemble", "Direct LLM (Ensemble)"),
        ("arx_garch", "Classical ARX/GARCH (Expanding)"),
        ("arx_garch_frozen_2021", "Classical ARX/GARCH (Frozen 2010–2021)"),
        ("chronos", f"Chronos TSFM (`{chronos_resolved}`)"),
        ("rssm", "Neural Latent State (ESN-MLP 2010–2021)"),
    ]
    emwm_all_s = _subset_summary("emwm_ensemble", None)
    emwm_exo_s = _subset_summary("emwm_ensemble", non_outlier_ids)
    excluded_present = sorted(eid for eid in all_ids if eid in EXOGENOUS_OUTLIER_EVENTS)
    excluded_note = (
        f"excluding `{', '.join(excluded_present)}`" if excluded_present else "no outlier events in subset"
    )

    md.extend(
        [
            "",
            f"## 1G. Robustness, Ex-Outlier Sensitivity & Paired Statistical Significance (`EMWM v2` vs. Baselines)",
            "",
            f"- **Ex-Outlier Split:** `{len(non_outlier_ids)}/{len(all_ids)}` events ({excluded_note}).",
            "- **Paired Δ RMSE:** `EMWM v2 − Baseline` (negative favors EMWM v2); 95% CI from 2,000-draw paired bootstrap; two-sided sign-flip permutation p-value (4,000 draws).",
            "",
            "| Comparison (`EMWM v2` vs. Baseline) | Base WTI Mean / Med / Ex-Out | WTI Win % | WTI Paired Δ [95% CI] | WTI p | Base Crack Mean / Med / Ex-Out | Crack Win % | Crack Paired Δ [95% CI] | Crack p |",
            "| :--- | :--- | ---: | :--- | ---: | :--- | ---: | :--- | ---: |",
            f"| **`EMWM v2` Reference** | `{_fmt_usd(emwm_all_s['wti_rmse'])}` / `{_fmt_usd(emwm_all_s['wti_median_rmse'])}` / `{_fmt_usd(emwm_exo_s['wti_rmse'])}` | — | — | — | `{_fmt_usd(emwm_all_s['crack_rmse'])}` / `{_fmt_usd(emwm_all_s['crack_median_rmse'])}` / `{_fmt_usd(emwm_exo_s['crack_rmse'])}` | — | — | — |",
        ]
    )

    significance_summary: dict[str, Any] = {
        "excluded_outlier_events": excluded_present,
        "emwm_all": {
            "wti_mean_rmse": emwm_all_s["wti_rmse"],
            "wti_median_rmse": emwm_all_s["wti_median_rmse"],
            "wti_ex_outlier_rmse": emwm_exo_s["wti_rmse"],
            "crack_mean_rmse": emwm_all_s["crack_rmse"],
            "crack_median_rmse": emwm_all_s["crack_median_rmse"],
            "crack_ex_outlier_rmse": emwm_exo_s["crack_rmse"],
        },
        "pairwise": {},
    }

    def _fmt_ci(st: dict[str, float | int | None]) -> str:
        if st["mean_diff"] is None:
            return "—"
        return f"{st['mean_diff']:+.2f} [{st['ci95_low']:+.2f}, {st['ci95_high']:+.2f}]"

    def _fmt_p(val: float | int | None) -> str:
        if val is None:
            return "—"
        return f"{float(val):.4f}"

    emwm_map = mv.get("emwm_ensemble", {})
    for base_key, base_lbl in sig_baselines:
        base_map = mv.get(base_key, {})
        paired_ids = [eid for eid in all_ids if eid in emwm_map and eid in base_map]
        if not paired_ids:
            continue
        base_all_s = _subset_summary(base_key, set(paired_ids))
        base_exo_s = _subset_summary(base_key, set(paired_ids) & non_outlier_ids)
        wti_sig = _paired_significance_stats(
            [emwm_map[eid].wti_rmse_usd for eid in paired_ids],
            [base_map[eid].wti_rmse_usd for eid in paired_ids],
        )
        crk_sig = _paired_significance_stats(
            [emwm_map[eid].crack_rmse_usd for eid in paired_ids],
            [base_map[eid].crack_rmse_usd for eid in paired_ids],
        )
        significance_summary["pairwise"][base_key] = {
            "label": base_lbl,
            "n_pairs": len(paired_ids),
            "base_wti_mean_rmse": base_all_s["wti_rmse"],
            "base_wti_median_rmse": base_all_s["wti_median_rmse"],
            "base_wti_ex_outlier_rmse": base_exo_s["wti_rmse"],
            "base_crack_mean_rmse": base_all_s["crack_rmse"],
            "base_crack_median_rmse": base_all_s["crack_median_rmse"],
            "base_crack_ex_outlier_rmse": base_exo_s["crack_rmse"],
            "wti": wti_sig,
            "crack": crk_sig,
        }
        md.append(
            f"| vs. {base_lbl} | `{_fmt_usd(base_all_s['wti_rmse'])}` / `{_fmt_usd(base_all_s['wti_median_rmse'])}` / `{_fmt_usd(base_exo_s['wti_rmse'])}` | "
            f"{_fmt_pct(wti_sig['win_rate'])} | `{_fmt_ci(wti_sig)}` | `{_fmt_p(wti_sig['p_value'])}` | "
            f"`{_fmt_usd(base_all_s['crack_rmse'])}` / `{_fmt_usd(base_all_s['crack_median_rmse'])}` / `{_fmt_usd(base_exo_s['crack_rmse'])}` | "
            f"{_fmt_pct(crk_sig['win_rate'])} | `{_fmt_ci(crk_sig)}` | `{_fmt_p(crk_sig['p_value'])}` |"
        )
        csv_rows.append(
            {
                "section": "1G_significance",
                "variant": base_key,
                "split": "emwm_vs_baseline_paired",
                "n_events": len(paired_ids),
                "wti_rmse": base_all_s["wti_rmse"],
                "wti_median_rmse": base_all_s["wti_median_rmse"],
                "wti_ex_outlier_rmse": base_exo_s["wti_rmse"],
                "wti_win_rate_emwm": wti_sig["win_rate"],
                "wti_paired_delta": wti_sig["mean_diff"],
                "wti_ci95_low": wti_sig["ci95_low"],
                "wti_ci95_high": wti_sig["ci95_high"],
                "wti_perm_p": wti_sig["p_value"],
                "crack_rmse": base_all_s["crack_rmse"],
                "crack_median_rmse": base_all_s["crack_median_rmse"],
                "crack_ex_outlier_rmse": base_exo_s["crack_rmse"],
                "crack_win_rate_emwm": crk_sig["win_rate"],
                "crack_paired_delta": crk_sig["mean_diff"],
                "crack_ci95_low": crk_sig["ci95_low"],
                "crack_ci95_high": crk_sig["ci95_high"],
                "crack_perm_p": crk_sig["p_value"],
            }
        )

    # --- Section 1H: Shock-Direction Symmetry Breakdown (Cuts/Embargoes vs. Expansions/Unwinds) ---
    cut_ids = {ev.event_id for ev in bundle["events"] if ev.initial_supply_shock_mbd < 0}
    exp_ids = {ev.event_id for ev in bundle["events"] if ev.initial_supply_shock_mbd > 0}
    sym_models: list[tuple[str, str]] = [
        ("emwm_ensemble", "**Full EMWM v2 (Ensemble)**"),
        ("direct_ensemble", "Direct LLM (Ensemble)"),
        ("arx_garch", "Classical ARX/GARCH (Expanding)"),
        ("chronos", f"Chronos TSFM (`{chronos_resolved}`)"),
        ("rssm", "Neural Latent State (ESN-MLP 2010–2021)"),
    ]
    md.extend(
        [
            "",
            f"## 1H. Shock-Direction Symmetry Breakdown (Supply Cuts `shock < 0`, N={len(cut_ids)} vs. Supply Expansions `shock > 0`, N={len(exp_ids)})",
            "",
            "| Model Family | Shock Direction | N | WTI RMSE | WTI Median RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Mean Corr |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for var_k, var_lbl in sym_models:
        for dir_lbl, id_flt in (
            ("Supply Cut / Embargo (`< 0`)", cut_ids),
            ("Supply Expansion / Unwind (`> 0`)", exp_ids),
        ):
            s = _subset_summary(var_k, id_flt)
            if s["n_events"] == 0:
                continue
            md.append(
                f"| {var_lbl} | {dir_lbl} | {s['n_events']} | "
                f"{_fmt_usd(s['wti_rmse'])} | {_fmt_usd(s['wti_median_rmse'])} | "
                f"{_fmt_usd(s['crack_rmse'])} | {_fmt_pct(s['wti_1w_dir_acc'])} | "
                f"{_fmt_pct(s['wti_8w_dir_acc'])} | {_fmt_signed(s['cot_corr_mean'])} |"
            )
            csv_rows.append(
                {
                    "section": "1H_shock_direction",
                    "variant": var_k,
                    "split": "supply_cut" if id_flt is cut_ids else "supply_expansion",
                    **s,
                }
            )

    table1_md_path = out_dir / f"table1_benchmark_and_ablations_{tag}.md"
    table1_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # Write CSV with ordered union of all column names across every section
    table1_csv_path = out_dir / f"table1_benchmark_and_ablations_{tag}.csv"
    if csv_rows:
        fieldnames: list[str] = []
        seen_fields: set[str] = set()
        for row in csv_rows:
            for k in row.keys():
                if k not in seen_fields:
                    seen_fields.add(k)
                    fieldnames.append(k)
        with table1_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(csv_rows)

    # --- Accompanying National Champion Say-Do vs. JODI Realized Markdown Table ---
    sd_lines = [
        f"# National Champion Say–Do vs. JODI/IEA Realized Supply Table (`{tag}`)",
        "",
        f"- **Models (Ensemble):** `{', '.join(models)}` | **Events:** `{len(all_ids)}` | **Seeds:** `{bundle['config']['seeds']}`",
        "",
        "## Aggregate Say–Do Behavior & Realized Physical Error by National Champion",
        "",
        "| National Champion | Actions | Dominant Public Stance | Mean Implied \"Say\" | Mean Sim \"Do\" (% Spare) | Realized (JODI/IEA) | Realized MAE | Mean |Say–Do Gap| | High Redirect % | Mean Confidence |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in bundle["actor_say_do"]:
        sd_lines.append(
            f"| **{row['display_name']}** (`{row['actor']}`) | {row['n_actions']} | `{row['top_stance']}` | "
            f"{row['mean_say']:+.3f} | {row['mean_do']:+.3f} | {_fmt_signed(row.get('mean_realized'))} | "
            f"**{_fmt_float(row.get('mean_realized_error'))}** | {row['mean_abs_gap']:.3f} | "
            f"{row['redirect_high_pct']:.1f}% | {row['mean_confidence']:.3f} |"
        )

    sd_lines.extend(
        [
            "",
            "## Per-Event National Champion Responses",
            "",
            "| Event ID | Actor | Dominant Stance | Mean Say | Mean Do | Realized (JODI/IEA) | Realized |Err| | Mean |Gap| | Redirect Intent | Confidence |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )
    for row in bundle["event_actor_say_do"]:
        sd_lines.append(
            f"| `{row['event_id']}` | `{row['actor']}` | `{row['top_stance']}` | "
            f"{row['mean_say']:+.3f} | {row['mean_do']:+.3f} | {_fmt_signed(row.get('realized_delta'))} | "
            f"{_fmt_float(row.get('realized_error'))} | {row['mean_abs_gap']:.3f} | "
            f"`{row['top_redirect']}` | {row['mean_confidence']:.3f} |"
        )

    say_do_md_path = out_dir / f"table_say_do_{tag}.md"
    say_do_md_path.write_text("\n".join(sd_lines) + "\n", encoding="utf-8")

    return table1_md_path, table1_csv_path, say_do_md_path, v1_vs_v2, significance_summary


def _build_section5_scorecard(bundle: dict[str, Any]) -> list[str]:
    """Build concise Section 5 quantitative success-target scorecard for v2_report_<tag>.md."""
    mv = bundle["metrics_by_variant"]
    post_ids = set(bundle["post_event_ids"])
    primary = bundle["config"]["primary_model"]

    def _s(var: str, flt: set[str] | None = None) -> dict[str, Any]:
        return _summarize_metrics([m for eid, m in mv.get(var, {}).items() if flt is None or eid in flt])

    ens_all = _s("emwm_ensemble")
    arx_all = _s("arx_garch")
    ens_post = _s("emwm_ensemble", post_ids) if post_ids else ens_all
    dir_post = _s("direct_ensemble", post_ids) if post_ids else _s("direct_ensemble")
    arx_post = _s("arx_garch", post_ids) if post_ids else arx_all
    chr_post = _s("chronos", post_ids) if post_ids else _s("chronos")
    rss_post = _s("rssm", post_ids) if post_ids else _s("rssm")

    full_sd = _s(f"emwm_seed0:{primary}").get("say_do_realized_error")
    nd_sd = _s("ablation_no_dossiers").get("say_do_realized_error")
    cal = bundle["uncertainty_calibration"]
    r_epist = cal.get("epistemic_vs_wti_rmse_corr")
    sm = (bundle.get("ucb_dict") or {}).get("summary_metrics")

    lines = [
        "## Day 14 Quantitative Target Scorecard",
        "",
        "| Target Dimension | Measured v2 Value | Reference / Baseline | Status |",
        "| :--- | :--- | :--- | :---: |",
    ]

    # 1. COT Behavioral Realism
    mm_sim, mm_arx = ens_all["cot_corr_managed_money"], arx_all["cot_corr_managed_money"]
    pr_sim, pr_arx = ens_all["cot_corr_producer"], arx_all["cot_corr_producer"]
    cot_ok = (mm_sim is not None and (mm_arx is None or mm_sim >= mm_arx)) and (
        pr_sim is not None and (pr_arx is None or pr_sim >= pr_arx)
    )
    lines.append(
        f"| **COT Flow Realism** | MM `{_fmt_signed(mm_sim)}`, Prod `{_fmt_signed(pr_sim)}` | "
        f"ARX MM `{_fmt_signed(mm_arx)}`, Prod `{_fmt_signed(pr_arx)}` | {'PASS' if cot_ok else 'CHECK'} |"
    )

    # 2. Quantitative Say-Do Grounding
    sd_ok = full_sd is not None and (nd_sd is None or full_sd <= nd_sd)
    lines.append(
        f"| **Quantitative Say–Do (JODI)** | Full MAE `{_fmt_float(full_sd)}` | "
        f"`--no-dossiers` MAE `{_fmt_float(nd_sd)}` | {'PASS' if sd_ok else 'CHECK'} |"
    )

    # 3. Post-Cutoff Generalization (evaluated against all 4 baseline families)
    post_baselines = [
        ("Direct", dir_post),
        ("ARX", arx_post),
        ("Chronos", chr_post),
        ("Neural Latent", rss_post),
    ]
    wti_beats = sum(
        1
        for _, bs in post_baselines
        if ens_post["wti_rmse"] is not None
        and bs["wti_rmse"] is not None
        and ens_post["wti_rmse"] <= bs["wti_rmse"]
    )
    crk_beats = sum(
        1
        for _, bs in post_baselines
        if ens_post["crack_rmse"] is not None
        and bs["crack_rmse"] is not None
        and ens_post["crack_rmse"] <= bs["crack_rmse"]
    )
    post_ok = (
        ens_post["wti_rmse"] is not None
        and dir_post["wti_rmse"] is not None
        and ens_post["wti_rmse"] <= dir_post["wti_rmse"]
        and ens_post["crack_rmse"] <= dir_post["crack_rmse"]
        and wti_beats >= 2
        and crk_beats >= 2
    )
    lines.append(
        f"| **Post-Cutoff 2025–26 RMSE** | WTI `{_fmt_usd(ens_post['wti_rmse'])}`, Crack `{_fmt_usd(ens_post['crack_rmse'])}` "
        f"(beats `{wti_beats}/4` WTI, `{crk_beats}/4` Crack) | "
        f"Direct `{_fmt_usd(dir_post['wti_rmse'])}`/`{_fmt_usd(dir_post['crack_rmse'])}`, "
        f"ARX `{_fmt_usd(arx_post['wti_rmse'])}`, Chronos `{_fmt_usd(chr_post['wti_rmse'])}`, Neural Latent `{_fmt_usd(rss_post['wti_rmse'])}` | "
        f"{'PASS' if post_ok else 'CHECK'} |"
    )

    # 4. Epistemic Calibration (Pearson, Spearman, CRPS & Empirical Coverage)
    rho_epist = cal.get("epistemic_vs_wti_rmse_spearman")
    wti_crps = cal.get("wti_mean_crps")
    wti_cov1 = cal.get("wti_cov_1sigma")
    wti_cov2 = cal.get("wti_cov_2sigma")
    cal_ok = (r_epist is not None and r_epist > 0.0) or (rho_epist is not None and rho_epist > 0.0)
    lines.append(
        f"| **3-Model Epistemic Calibration** | `r={_fmt_signed(r_epist)}`, `ρ={_fmt_signed(rho_epist)}`, CRPS `{_fmt_float(wti_crps)}`, "
        f"Cov `±1σ={_fmt_pct(wti_cov1)}` / `±2σ={_fmt_pct(wti_cov2)}` | "
        f"Target `r > 0` or `ρ > 0` (v1 was `-0.44`) | {'PASS' if cal_ok else 'CHECK'} |"
    )

    # 5. Two-Sided Layer 3 UCB Discovery
    if sm is not None:
        ucb_ok = (
            sm["ucb_auc_recall"] >= sm["random_auc_recall"]
            and sm["ucb_auc_recall"] >= sm["naive_auc_recall"]
            and sm.get("ucb_both_sides_discovered", 0.0) >= 1.0
        )
        lines.append(
            f"| **Two-Sided 40-Grid UCB** | AUC `{sm['ucb_auc_recall']:.3f}`, Upside `{int(sm.get('ucb_upside_top2_found', 0))}/2`, Downside `{int(sm.get('ucb_downside_top2_found', 0))}/2` | "
            f"Naive `{sm['naive_auc_recall']:.3f}`, Random `{sm['random_auc_recall']:.3f}` | {'PASS' if ucb_ok else 'CHECK'} |"
        )
    lines.append("")
    return lines


def save_v2_artifacts(
    bundle: dict[str, Any],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    tag: str = "v2",
) -> dict[str, Path]:
    """Generate and persist all v2 paper figures, tables, summary JSON, report & replay manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    artifacts["fig1"] = generate_fig1_trajectories_v2(bundle, out_dir / f"fig1_trajectories_{tag}.png")
    artifacts["fig2"] = generate_fig2_cot_and_say_do_v2(bundle, out_dir / f"fig2_cot_flows_and_say_do_{tag}.png")
    t1_md, t1_csv, sd_md, v1_vs_v2, significance_summary = generate_tables_v2(bundle, out_dir=out_dir, tag=tag)
    artifacts["table1_md"] = t1_md
    artifacts["table1_csv"] = t1_csv
    artifacts["say_do_md"] = sd_md
    artifacts["fig3"] = generate_fig3_uncertainty_and_ucb_v2(bundle, out_dir / f"fig3_uncertainty_and_ucb_{tag}.png")

    if bundle.get("ucb_report") is not None:
        ucb_json, ucb_md, ucb_png = save_ucb_artifacts(bundle["ucb_report"], out_dir=out_dir, tag=tag)
        artifacts["ucb_json"] = ucb_json
        artifacts["ucb_md"] = ucb_md
        artifacts["ucb_png"] = ucb_png

    # Persist full raw weekly rollout traces (states + champion reflections + trader rationales)
    # so custom paper plots & qualitative Say-Do case studies need no SQLite cache!
    rollouts_payload = {
        "generated_at_utc": bundle["generated_at_utc"],
        "tag": tag,
        "config": bundle["config"],
        "actual_by_event": {
            eid: [st.model_dump(mode="json") for st in states]
            for eid, states in bundle["actual_by_event"].items()
        },
        "emwm_named": {
            eid: {alias: [r.model_dump(mode="json") for r in rs] for alias, rs in m_map.items()}
            for eid, m_map in bundle["emwm_named"].items()
        },
        "emwm_anon": {
            eid: {alias: r.model_dump(mode="json") for alias, r in m_map.items()}
            for eid, m_map in bundle.get("emwm_anon", {}).items()
        },
        "direct_named": {
            eid: {alias: [r.model_dump(mode="json") for r in rs] for alias, rs in m_map.items()}
            for eid, m_map in bundle["direct_named"].items()
        },
        "direct_anon": {
            eid: {alias: r.model_dump(mode="json") for alias, r in m_map.items()}
            for eid, m_map in bundle.get("direct_anon", {}).items()
        },
        "arx_results": {eid: r.model_dump(mode="json") for eid, r in bundle["arx_results"].items()},
        "arx_frozen_results": {
            eid: r.model_dump(mode="json") for eid, r in bundle.get("arx_frozen_results", {}).items()
        },
        "chronos_results": {eid: r.model_dump(mode="json") for eid, r in bundle["chronos_results"].items()},
        "rssm_results": {eid: r.model_dump(mode="json") for eid, r in bundle["rssm_results"].items()},
        "ablation_no_dossiers": {
            eid: r.model_dump(mode="json") for eid, r in bundle.get("ablation_no_dossiers", {}).items()
        },
        "ablation_no_constraints": {
            eid: r.model_dump(mode="json") for eid, r in bundle.get("ablation_no_constraints", {}).items()
        },
        "ablation_no_seasonality": {
            eid: r.model_dump(mode="json") for eid, r in bundle.get("ablation_no_seasonality", {}).items()
        },
        "scale_emwm": {
            eid: [r.model_dump(mode="json") for r in rs]
            for eid, rs in bundle.get("scale_emwm", {}).items()
        },
        "scale_direct": {
            eid: [r.model_dump(mode="json") for r in rs]
            for eid, rs in bundle.get("scale_direct", {}).items()
        },
    }
    rollouts_json_path = out_dir / f"rollouts_{tag}.json"
    rollouts_json_path.write_text(
        json.dumps(rollouts_payload, separators=(",", ":")), encoding="utf-8"
    )
    artifacts["rollouts_json"] = rollouts_json_path

    # Machine-readable summary JSON
    summary_payload = {
        "generated_at_utc": bundle["generated_at_utc"],
        "elapsed_seconds": bundle["elapsed_seconds"],
        "tag": tag,
        "config": bundle["config"],
        "client_stats": bundle["client_stats"],
        "uncertainty_calibration": bundle["uncertainty_calibration"],
        "direct_uncertainty_calibration": bundle.get("direct_uncertainty_calibration"),
        "actor_say_do": bundle["actor_say_do"],
        "no_dossiers_actor_say_do": bundle.get("no_dossiers_actor_say_do", []),
        "v1_vs_v2": v1_vs_v2,
        "significance_summary": significance_summary,
        "metrics_by_variant": {
            var: {eid: asdict(m) for eid, m in ev_map.items()}
            for var, ev_map in bundle["metrics_by_variant"].items()
        },
        "decompositions": {eid: asdict(d) for eid, d in bundle["decompositions"].items()},
        "ucb_summary": bundle["ucb_dict"]["summary_metrics"] if bundle.get("ucb_dict") else None,
        "artifacts": {k: _to_portable_path(v) for k, v in artifacts.items()},
    }
    summary_json_path = out_dir / f"v2_summary_{tag}.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    artifacts["summary_json"] = summary_json_path

    # Unified v2 Markdown Report
    cal = bundle["uncertainty_calibration"]
    report_lines = [
        f"# Energy Market World Model — v2 Benchmark Report (`{tag}`)",
        "",
        f"- **Generated (UTC):** `{bundle['generated_at_utc']}` | **Elapsed:** `{bundle['elapsed_seconds']}s`",
        f"- **Core Models:** `{', '.join(bundle['config']['models'])}` | **Scale Model:** `{bundle['config'].get('scale_model') or 'none'}`",
        f"- **Seeds:** `{bundle['config']['seeds']}` | **Horizon:** `{bundle['config']['horizon_weeks']}` weeks | **Chronos:** `{bundle['config']['chronos_resolved_name']}`",
        f"- **LLM Cache Stats:** `{json.dumps(bundle['client_stats'])}`",
        "",
        "## Generated v2 Paper Artifacts",
        "",
        f"1. **Fig 1 (v2) — 5-Family Trajectory Comparison:** `{artifacts['fig1'].name}`",
        f"2. **Fig 2 (v2) — CFTC COT Flows & Quantitative JODI Say–Do:** `{artifacts['fig2'].name}` + `{artifacts['say_do_md'].name}`",
        f"3. **Table 1 (v2) — Full Benchmark, Ablations, v1→v2 & Scaling:** `{artifacts['table1_md'].name}` (`{artifacts['table1_csv'].name}`)",
        f"4. **Fig 3 (v2) — 3-Model Epistemic Calibration & Two-Sided UCB Landscape:** `{artifacts['fig3'].name}`",
        "",
    ]
    report_lines.extend(_build_section5_scorecard(bundle))
    cal = bundle["uncertainty_calibration"]
    dir_cal = bundle.get("direct_uncertainty_calibration") or {}
    report_lines.extend(
        [
            "## 3-Model Uncertainty Calibration Summary",
            "",
            f"- **Events paired with ground truth:** `{cal.get('n_events')}`",
            f"- **EMWM v2 Mean Epistemic / Stat Std (WTI):** `{cal.get('mean_epistemic_std_wti')}` / `{cal.get('mean_stat_std_wti')}` $/bbl",
            f"- **EMWM v2 WTI Epistemic vs. RMSE:** Pearson `r = {cal.get('epistemic_vs_wti_rmse_corr')}` | Spearman `ρ = {cal.get('epistemic_vs_wti_rmse_spearman')}`",
            f"- **EMWM v2 WTI Total Unc. vs. RMSE:** Pearson `r = {cal.get('total_unc_vs_wti_rmse_corr')}` | Spearman `ρ = {cal.get('total_unc_vs_wti_rmse_spearman')}`",
            f"- **EMWM v2 WTI Probabilistic Calibration:** CRPS = `{cal.get('wti_mean_crps')}` $/bbl | NLL = `{cal.get('wti_mean_nll')}` | Empirical Coverage `±1σ` = `{_fmt_pct(cal.get('wti_cov_1sigma'))}`, `±2σ` = `{_fmt_pct(cal.get('wti_cov_2sigma'))}`",
            f"- **EMWM v2 Crack Spread Calibration:** Epist `r = {cal.get('epistemic_vs_crack_rmse_corr')}`, `ρ = {cal.get('epistemic_vs_crack_rmse_spearman')}` | CRPS = `{cal.get('crack_mean_crps')}` $/bbl | NLL = `{cal.get('crack_mean_nll')}` | Coverage `±1σ` = `{_fmt_pct(cal.get('crack_cov_1sigma'))}`, `±2σ` = `{_fmt_pct(cal.get('crack_cov_2sigma'))}`",
            f"- **Direct LLM Mean Epistemic / Stat Std (WTI):** `{dir_cal.get('mean_epistemic_std_wti')}` / `{dir_cal.get('mean_stat_std_wti')}` $/bbl | `r(epist)={dir_cal.get('epistemic_vs_wti_rmse_corr')}` | `ρ(epist)={dir_cal.get('epistemic_vs_wti_rmse_spearman')}` | CRPS = `{dir_cal.get('wti_mean_crps')}`",
            "",
        ]
    )
    if bundle.get("ucb_dict"):
        sm = bundle["ucb_dict"]["summary_metrics"]
        report_lines.extend(
            [
                "## Layer 3 Two-Sided 40-Scenario UCB Exploration Summary",
                "",
                f"- **UCB Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `{sm.get('ucb_recall_at_4', 0.0)*100:.1f}%` / `{sm['ucb_recall_at_8']*100:.1f}%` / `{sm.get('ucb_recall_at_12', 0.0)*100:.1f}%` / `{sm['ucb_recall_at_budget']*100:.1f}%` / `{sm['ucb_auc_recall']:.3f}`",
                f"- **Naive Largest-Shock Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `{sm.get('naive_recall_at_4', 0.0)*100:.1f}%` / `{sm['naive_recall_at_8']*100:.1f}%` / `{sm.get('naive_recall_at_12', 0.0)*100:.1f}%` / `{sm['naive_recall_at_budget']*100:.1f}%` / `{sm['naive_auc_recall']:.3f}`",
                f"- **Random Selection Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `{sm.get('random_recall_at_4', 0.0)*100:.1f}%` / `{sm['random_recall_at_8']*100:.1f}%` / `{sm.get('random_recall_at_12', 0.0)*100:.1f}%` / `{sm['random_recall_at_budget']*100:.1f}%` / `{sm['random_auc_recall']:.3f}`",
                f"- **Downside Top-2 Recall @ 8:** UCB = `{sm.get('ucb_downside_recall_at_8', 0.0)*100:.1f}%` vs. Naive = `{sm.get('naive_downside_recall_at_8', 0.0)*100:.1f}%` vs. Random = `{sm.get('random_downside_recall_at_8', 0.0)*100:.1f}%`",
                f"- **Two-Sided Discovery (@ Budget):** Upside Top-2 Found = `{int(sm.get('ucb_upside_top2_found', 0))}/2` | Downside Top-2 Found = `{int(sm.get('ucb_downside_top2_found', 0))}/2` | Both Sides = `{bool(sm.get('ucb_both_sides_discovered', 0.0))}`",
                "",
            ]
        )

    report_lines.append(t1_md.read_text(encoding="utf-8"))
    report_md_path = out_dir / f"v2_report_{tag}.md"
    report_md_path.write_text("\n".join(report_lines), encoding="utf-8")
    artifacts["report_md"] = report_md_path

    # Save portable manifest so bare `uv run python scripts/run_v2.py --from-cache` replays cleanly on ANY machine
    manifest = {
        "updated_at_utc": bundle["generated_at_utc"],
        "models": bundle["config"]["models"],
        "scale_model": bundle["config"].get("scale_model"),
        "seeds": bundle["config"]["seeds"],
        "horizon_weeks": bundle["config"]["horizon_weeks"],
        "ucb_seeds": bundle["config"]["ucb_seeds"],
        "ucb_horizon": bundle["config"]["ucb_horizon"],
        "ucb_budget": bundle["config"]["ucb_budget"],
        "ucb_beta": bundle["config"]["ucb_beta"],
        "skip_ablations": bundle["config"]["skip_ablations"],
        "skip_ucb": bundle["config"]["skip_ucb"],
        "ucb_json": bundle["config"].get("ucb_json"),
        "chronos_model_id": bundle["config"]["chronos_model_id"],
        "chronos_backend": bundle["config"]["chronos_backend"],
        "chronos_cache_path": bundle["config"]["chronos_cache_path"],
        "cache_path": bundle["config"]["cache_path"],
        "event_ids": bundle["config"]["event_ids"],
        "tag": tag,
    }
    manifest_path = out_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    artifacts["manifest"] = manifest_path

    return artifacts


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible v2 Energy Market World Model benchmark sweep & generate paper figures/tables."
    )
    parser.add_argument(
        "--preset",
        choices=("5090", "5090-fast", "local"),
        default=None,
        help="Hardware preset: '5090' (3 models x 3 seeds + 32B scale + 40-grid UCB), '5090-fast' (1 seed), or 'local'.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Core model aliases from configs/models.yaml (default: 3 families).",
    )
    parser.add_argument(
        "--scale-model",
        default=None,
        help="Optional large scale-test model alias (e.g. qwen2.5-32b-5090, llama3.3-70b-api, or 'none' to disable).",
    )
    parser.add_argument(
        "--backend",
        choices=("ollama", "mock"),
        default=None,
        help="Convenience shortcut: `--backend mock` runs 3 mock families (`mock`, `mock-alt`, `mock-third`) with tag `mock`.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Rollout seeds (default: [0, 1, 2] for 5090/mock, [42] for local).")
    parser.add_argument("--horizon", type=int, default=None, help="Rollout horizon in weeks (default: 8).")
    parser.add_argument("--events", nargs="+", default=None, help="Optional subset of event IDs from golden_events.yaml.")
    parser.add_argument("--ucb-seeds", nargs="+", type=int, default=None, help="Seeds per scenario for 40-scenario Layer 3 UCB grid.")
    parser.add_argument("--ucb-horizon", type=int, default=None, help="Weeks per UCB counterfactual scenario (default: 4).")
    parser.add_argument("--ucb-budget", type=int, default=None, help="UCB rollout budget out of 40 (default: 16).")
    parser.add_argument("--ucb-beta", type=float, default=None, help="UCB exploration coefficient beta (default: 1.5).")
    parser.add_argument("--ucb-json", type=Path, default=None, help="Optional pre-computed UCB JSON report to plot in Fig 3.")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip --no-dossiers, --no-constraints, and --no-seasonality ablations.")
    parser.add_argument("--skip-ucb", action="store_true", help="Skip Layer 3 two-sided 40-scenario UCB grid evaluation.")
    parser.add_argument("--chronos-model", default=None, help=f"Pretrained Chronos HF model ID (default: {DEFAULT_CHRONOS_MODEL}).")
    parser.add_argument(
        "--chronos-backend",
        choices=("auto", "chronos", "statistical_fallback"),
        default=None,
        help="Chronos execution backend (default: auto).",
    )
    parser.add_argument("--chronos-cache-path", type=Path, default=None, help="JSON cache path for Chronos forecasts.")
    parser.add_argument("--v1-summary", type=Path, default=DEFAULT_V1_SUMMARY_JSON, help="Frozen v1 summary JSON for v1->v2 comparison table.")
    parser.add_argument("--from-cache", action="store_true", help="Strict cache-only replay (<10s, 0 LLM/Chronos API calls).")
    parser.add_argument("--max-workers", type=int, default=None, help="Optional override for within-week LLM concurrency.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for v2 figures and tables.")
    parser.add_argument("--tag", default=None, help="Output filename tag (default: 'v2' or 'mock').")
    parser.add_argument("--cache-path", type=Path, default=None, help="SQLite LLM cache path (default: data/cache/llm_cache_v2.sqlite).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    args = parse_args(argv)
    if args.from_cache:
        logging.getLogger("src.simulation.rollout").setLevel(logging.WARNING)

    # In bare `--from-cache` mode, restore last_run_manifest.json defaults unless overridden via CLI
    manifest: dict[str, Any] = {}
    manifest_path = args.out_dir / MANIFEST_FILENAME
    if args.from_cache and args.models is None and args.backend is None and args.preset is None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        logger.info(
            "Loaded v2 cache replay manifest from %s (tag=%s, models=%s, scale=%s)",
            manifest_path,
            manifest.get("tag"),
            manifest.get("models"),
            manifest.get("scale_model"),
        )

    preset_cfg = PRESET_DEFAULTS.get(args.preset, {}) if args.preset else {}

    if args.models is not None:
        models = list(args.models)
    elif args.backend == "mock":
        models = ["mock", "mock-alt", "mock-third"]
    elif preset_cfg.get("models"):
        models = list(preset_cfg["models"])
    elif manifest.get("models"):
        models = list(manifest["models"])
    else:
        models = ["qwen2.5-7b-v2", "llama3.1-8b-v2", "gemma2-9b-v2"]

    is_mock = args.backend == "mock" or all(m.startswith("mock") for m in models)

    if args.scale_model is not None:
        scale_model = None if args.scale_model.strip().lower() in ("", "none", "null") else args.scale_model
    elif "scale_model" in preset_cfg:
        scale_model = preset_cfg["scale_model"]
    elif manifest and "scale_model" in manifest:
        scale_model = manifest["scale_model"]
    elif is_mock:
        scale_model = "mock-alt"
    else:
        scale_model = None

    seeds = (
        list(args.seeds)
        if args.seeds is not None
        else (
            list(preset_cfg["seeds"])
            if preset_cfg.get("seeds")
            else (list(manifest["seeds"]) if manifest.get("seeds") else ([0, 1, 2] if is_mock else [42]))
        )
    )
    horizon = args.horizon if args.horizon is not None else int(manifest.get("horizon_weeks", 8))
    ucb_seeds = (
        list(args.ucb_seeds)
        if args.ucb_seeds is not None
        else (
            list(preset_cfg["ucb_seeds"])
            if preset_cfg.get("ucb_seeds")
            else (list(manifest["ucb_seeds"]) if manifest.get("ucb_seeds") else ([0, 1] if is_mock else [0]))
        )
    )
    ucb_horizon = (
        args.ucb_horizon
        if args.ucb_horizon is not None
        else int(preset_cfg.get("ucb_horizon", manifest.get("ucb_horizon", 4)))
    )
    ucb_budget = (
        args.ucb_budget
        if args.ucb_budget is not None
        else int(preset_cfg.get("ucb_budget", manifest.get("ucb_budget", 16)))
    )
    ucb_beta = args.ucb_beta if args.ucb_beta is not None else float(manifest.get("ucb_beta", 1.5))
    skip_ablations = bool(args.skip_ablations or (args.from_cache and manifest.get("skip_ablations", False)))
    skip_ucb = bool(args.skip_ucb or (args.from_cache and manifest.get("skip_ucb", False)))
    ucb_json = (
        args.ucb_json
        if args.ucb_json is not None
        else (_from_portable_path(manifest.get("ucb_json")) if args.from_cache else None)
    )
    event_ids = args.events if args.events is not None else (manifest.get("event_ids") if args.from_cache else None)
    tag = (
        args.tag
        if args.tag is not None
        else (preset_cfg.get("tag") or manifest.get("tag") or ("mock" if is_mock else "v2"))
    )

    if args.cache_path is not None:
        cache_path = args.cache_path
    elif args.from_cache and manifest.get("cache_path"):
        cache_path = _from_portable_path(manifest["cache_path"]) or DEFAULT_V2_CACHE_PATH
    elif is_mock:
        cache_path = DEFAULT_V2_MOCK_CACHE_PATH
    else:
        cache_path = DEFAULT_V2_CACHE_PATH

    if args.chronos_cache_path is not None:
        chronos_cache_path = args.chronos_cache_path
    elif args.from_cache and manifest.get("chronos_cache_path"):
        chronos_cache_path = _from_portable_path(manifest["chronos_cache_path"]) or DEFAULT_CHRONOS_CACHE
    elif is_mock:
        chronos_cache_path = DEFAULT_CHRONOS_MOCK_CACHE_PATH
    else:
        chronos_cache_path = DEFAULT_CHRONOS_CACHE

    chronos_model = args.chronos_model or manifest.get("chronos_model_id") or DEFAULT_CHRONOS_MODEL
    chronos_backend: ChronosBackend = (
        args.chronos_backend
        if args.chronos_backend is not None
        else (
            manifest.get("chronos_backend")
            if (args.from_cache and manifest.get("chronos_backend"))
            else ("statistical_fallback" if is_mock else "auto")
        )
    )

    bundle = run_v2_suite(
        models=models,
        scale_model=scale_model,
        seeds=seeds,
        horizon_weeks=horizon,
        ucb_seeds=ucb_seeds,
        ucb_horizon=ucb_horizon,
        ucb_budget=ucb_budget,
        ucb_beta=ucb_beta,
        event_ids=event_ids,
        skip_ablations=skip_ablations,
        skip_ucb=skip_ucb,
        ucb_json_path=ucb_json,
        chronos_model_id=chronos_model,
        chronos_backend=chronos_backend,
        chronos_cache_path=chronos_cache_path,
        v1_summary_path=args.v1_summary,
        cache_path=cache_path,
        cache_only=args.from_cache,
        max_workers=args.max_workers,
    )
    artifacts = save_v2_artifacts(bundle, out_dir=args.out_dir, tag=tag)

    print("\n" + artifacts["table1_md"].read_text(encoding="utf-8"))
    print("Generated v2 artifacts:")
    for key, path in artifacts.items():
        print(f"  - {key:12s}: {path}")
    print(f"Total elapsed: {bundle['elapsed_seconds']}s | LLM Cache Stats: {bundle['client_stats']}")


if __name__ == "__main__":
    main()

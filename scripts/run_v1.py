"""Day 7: Reproducible end-to-end v1 Energy Market World Model benchmark & artifact generator.

Runs the complete v1 evaluation suite across all 9 Golden Events (4 pre-2025 Named +
Anonymized + 5 strictly post-cutoff 2025-2026) and generates the 4 core v1 artifacts
in reports/v1/:
  - Fig 1: Predicted vs. actual 8-week WTI & ULSD crack-spread trajectories
           (2023 diesel bans + post-cutoff 2025-2026 events)
  - Fig 2: Simulated vs. actual CFTC COT group net flows + National Champion Say-Do visual
           & accompanying Say-Do markdown table
  - Table 1: Main benchmark comparison (Full EMWM vs. Direct LLM vs. ARX/GARCH),
             Named vs. Anonymized memorization audit, and --no-dossiers / --no-constraints
             ablation comparison (Markdown + CSV)
  - Fig 3: Cross-model epistemic uncertainty vs. OOS error calibration +
           Layer 3 UCB fragility discovery curve

Batches strictly model-outer, task-inner so local Ollama loads each model weight once.
All LLM calls are persisted in data/cache/llm_cache.sqlite; re-running with `--from-cache`
regenerates every table and plot reproducibly with zero API calls.

Usage:
  # Fast end-to-end verification using deterministic mock models (<5s):
  uv run python scripts/run_v1.py --backend mock

  # Full live local Ollama benchmark (qwen2.5-7b first, then llama3.1-8b):
  uv run python scripts/run_v1.py --models qwen2.5-7b llama3.1-8b --seeds 42

  # Full multi-seed live sweep (K=3 statistical variance + cross-model epistemic):
  uv run python scripts/run_v1.py --models qwen2.5-7b llama3.1-8b --seeds 0 1 2

  # Strict cache-only regeneration (Day 7 Gate):
  uv run python scripts/run_v1.py --from-cache
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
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

from src.agents.traders import load_trader_personas
from src.baselines.arx_garch import run_arx_garch_baseline
from src.baselines.direct_llm import run_direct_llm_baseline
from src.engine.market_engine import DEFAULT_ENGINE_YAML, EngineParams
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
from src.llm.cache import DEFAULT_CACHE_PATH
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutResult
from src.simulation.rollout import (
    DEFAULT_EVENTS_YAML,
    DEFAULT_PANEL_PARQUET,
    load_golden_events,
    load_initial_state_from_panel,
    run_rollout,
)

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = PROJECT_ROOT / "reports" / "v1"
MANIFEST_FILENAME = "last_run_manifest.json"

# Showcase events for Fig 1: 2 landmark 2023 diesel bans + 3 post-cutoff 2025-2026 events
FIG1_PRIORITY_EVENTS: tuple[str, ...] = (
    "2023_02_eu_ru_diesel_ban",
    "2023_09_ru_diesel_ban",
    "2025_04_opec_accelerated_unwind",
    "2025_10_us_rosneft_lukoil_sanctions",
    "2026_09_us_sanctioning_ru_iran_act",
)

SHORT_EVENT_LABELS: dict[str, str] = {
    "2022_03_us_spr_release": "Mar'22 SPR",
    "2022_10_opec_2mbd_cut": "Oct'22 OPEC Cut",
    "2023_02_eu_ru_diesel_ban": "Feb'23 EU Diesel Ban",
    "2023_09_ru_diesel_ban": "Sep'23 RU Diesel Ban",
    "2025_01_us_ru_shadow_sanctions": "Jan'25 Shadow Sanct.",
    "2025_04_opec_accelerated_unwind": "Apr'25 OPEC Unwind",
    "2025_10_us_rosneft_lukoil_sanctions": "Oct'25 Rosneft/Lukoil",
    "2026_03_opec_resume_unwind": "Mar'26 OPEC Resume",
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
    "secondary": "#7C3AED",
    "direct": "#EA580C",
    "arx": "#0F766E",
    "no_dossiers": "#B91C1C",
    "no_constraints": "#A16207",
    "dev": "#2563EB",
    "post": "#DC2626",
}


# ---------------------------------------------------------------------------
# Metric Aggregation Helpers
# ---------------------------------------------------------------------------


def _build_ensemble_rollout(
    event_id: str,
    rollouts: list[RolloutResult],
    *,
    label: str = "emwm_ensemble",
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
    # Preserve champion actions from all rollouts merged by week for Say-Do tracking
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


def _summarize_metrics(metrics_list: list[EventMetrics]) -> dict[str, Any]:
    """Compute mean summary statistics across a list of EventMetrics."""
    if not metrics_list:
        return {
            "n_events": 0,
            "wti_rmse": None,
            "wti_mae": None,
            "crack_rmse": None,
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
        "wti_mae": round(float(np.mean([m.wti_mae_usd for m in metrics_list])), 3),
        "crack_rmse": round(float(np.mean([m.crack_rmse_usd for m in metrics_list])), 3),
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


# ---------------------------------------------------------------------------
# Core Execution Engine (Model-Outer Batched)
# ---------------------------------------------------------------------------


def run_v1_suite(
    *,
    models: Sequence[str] = ("qwen2.5-7b", "llama3.1-8b"),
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
    events_path: Path | str = DEFAULT_EVENTS_YAML,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    config_path: Path | str = DEFAULT_MODELS_YAML,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    cache_only: bool = False,
) -> dict[str, Any]:
    """Execute the full v1 benchmark suite batched strictly model-outer."""
    if not models:
        raise ValueError("At least one model alias is required.")
    if not seeds:
        raise ValueError("At least one seed is required.")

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
    primary_model = models[0]
    primary_seed = int(seeds[0])

    panel = pd.read_parquet(panel_path)
    engine_params = EngineParams.from_yaml(DEFAULT_ENGINE_YAML) if DEFAULT_ENGINE_YAML.exists() else EngineParams()
    personas = load_trader_personas()

    # Load ground truth & initial states once for every Golden Event
    actual_by_event: dict[str, list[MarketState]] = {}
    init_by_event: dict[str, tuple[MarketState, float, float]] = {}
    for ev in events:
        actual_by_event[ev.event_id] = load_ground_truth_states(ev, panel=panel, horizon_weeks=horizon_weeks)
        init_by_event[ev.event_id] = load_initial_state_from_panel(ev.announcement_date, panel_path=panel_path)

    # Storage for all rollouts
    emwm_named: dict[str, dict[str, list[RolloutResult]]] = {ev.event_id: {} for ev in events}
    emwm_anon: dict[str, list[RolloutResult]] = {}
    direct_named: dict[str, dict[str, RolloutResult]] = {ev.event_id: {} for ev in events}
    direct_anon: dict[str, RolloutResult] = {}
    ablation_no_dossiers: dict[str, RolloutResult] = {}
    ablation_no_constraints: dict[str, RolloutResult] = {}
    arx_results: dict[str, RolloutResult] = {}

    ucb_grid = build_scenario_grid()
    ucb_runs_by_scenario: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {
        s.scenario_id: {} for s in ucb_grid
    }
    run_ucb_live = (not skip_ucb) and (ucb_json_path is None)

    client_stats_by_model: dict[str, dict[str, int]] = {}

    # 1. Classical ARX/GARCH baseline (0 LLM calls)
    for ev in events:
        arx_results[ev.event_id] = run_arx_garch_baseline(
            ev,
            panel=panel,
            mode="named",
            horizon_weeks=horizon_weeks,
            seed=primary_seed,
        )

    # 2. Model-outer batching (load each Ollama model once for all its rollouts + UCB)
    for m_idx, alias in enumerate(models):
        is_primary = m_idx == 0
        logger.info("=== Model batch %d/%d: %s ===", m_idx + 1, len(models), alias)
        with LLMClient.from_config(
            model_alias=alias,
            config_path=config_path,
            cache_path=cache_path,
            cache_only=cache_only,
        ) as client:
            # 2a. Full EMWM (Named) across ALL events x seeds
            for ev in events:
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
                        engine_params=engine_params,
                        use_dossiers=True,
                        enforce_constraints=True,
                        initial_stocks_kbbl=init_stocks,
                        initial_cot_total_oi=init_oi,
                    )
                    seed_runs.append(res)
                emwm_named[ev.event_id][alias] = seed_runs

            # 2b. Direct End-to-End LLM baseline (Named) across ALL events (1 call/event)
            for ev in events:
                direct_named[ev.event_id][alias] = run_direct_llm_baseline(
                    ev,
                    client,
                    panel=panel,
                    mode="named",
                    horizon_weeks=horizon_weeks,
                    seed=primary_seed,
                )

            # 2c. Primary-model-only audits & ablations (Memorization Audit + Grounding/Constraint Ablations)
            if is_primary:
                for ev in dev_events:
                    init_state, init_stocks, init_oi = init_by_event[ev.event_id]
                    emwm_anon[ev.event_id] = [
                        run_rollout(
                            ev,
                            init_state,
                            client,
                            mode="anonymized",
                            horizon_weeks=horizon_weeks,
                            seed=primary_seed,
                            engine_params=engine_params,
                            use_dossiers=True,
                            enforce_constraints=True,
                            initial_stocks_kbbl=init_stocks,
                            initial_cot_total_oi=init_oi,
                        )
                    ]
                    direct_anon[ev.event_id] = run_direct_llm_baseline(
                        ev,
                        client,
                        panel=panel,
                        mode="anonymized",
                        horizon_weeks=horizon_weeks,
                        seed=primary_seed,
                    )

                if not skip_ablations:
                    for ev in events:
                        init_state, init_stocks, init_oi = init_by_event[ev.event_id]
                        ablation_no_dossiers[ev.event_id] = run_rollout(
                            ev,
                            init_state,
                            client,
                            mode="named",
                            horizon_weeks=horizon_weeks,
                            seed=primary_seed,
                            engine_params=engine_params,
                            use_dossiers=False,
                            enforce_constraints=True,
                            initial_stocks_kbbl=init_stocks,
                            initial_cot_total_oi=init_oi,
                        )
                        ablation_no_constraints[ev.event_id] = run_rollout(
                            ev,
                            init_state,
                            client,
                            mode="named",
                            horizon_weeks=horizon_weeks,
                            seed=primary_seed,
                            engine_params=engine_params,
                            use_dossiers=True,
                            enforce_constraints=False,
                            initial_stocks_kbbl=init_stocks,
                            initial_cot_total_oi=init_oi,
                        )

            # 2d. Layer 3 UCB 24-scenario grid (same model still loaded!)
            if run_ucb_live:
                for idx, scenario in enumerate(ucb_grid, start=1):
                    ucb_runs_by_scenario[scenario.scenario_id][alias] = _evaluate_scenario_single_model(
                        scenario,
                        client,
                        seeds=ucb_seeds,
                        horizon_weeks=ucb_horizon,
                        engine_params=engine_params,
                        personas=personas,
                    )
                    logger.info(
                        "[UCB %s | %2d/24] %-34s | calls=%d hits=%d",
                        alias,
                        idx,
                        scenario.scenario_id,
                        client.stats.api_calls,
                        client.stats.cache_hits,
                    )

            client_stats_by_model[alias] = asdict(client.stats)
            logger.info("Finished model '%s': %s", alias, client.stats)

    # 3. Evaluate metrics & cross-model uncertainty decompositions
    realized_deltas_by_event = load_realized_champion_deltas(DEFAULT_REALIZED_DELTAS_YAML)
    metrics_by_variant: dict[str, dict[str, EventMetrics]] = {}
    decompositions: dict[str, UncertaintyDecomposition] = {}
    ensemble_rollouts: dict[str, RolloutResult] = {}

    for alias in models:
        metrics_by_variant[f"emwm:{alias}"] = {}
        metrics_by_variant[f"direct:{alias}"] = {}
    metrics_by_variant["emwm_ensemble"] = {}
    metrics_by_variant["arx_garch"] = {}
    metrics_by_variant["emwm_anon"] = {}
    metrics_by_variant["direct_anon"] = {}
    if not skip_ablations:
        metrics_by_variant["ablation_no_dossiers"] = {}
        metrics_by_variant["ablation_no_constraints"] = {}

    for ev in events:
        eid = ev.event_id
        actual = actual_by_event[eid]
        ev_realized = realized_deltas_by_event.get(eid)

        # Per-model EMWM & Direct LLM (average across seeds per model if K>1)
        for alias in models:
            m_runs = emwm_named[eid][alias]
            m_rep = m_runs[0] if len(m_runs) == 1 else _build_ensemble_rollout(eid, m_runs, label=f"emwm:{alias}")
            metrics_by_variant[f"emwm:{alias}"][eid] = evaluate_rollout(
                m_rep, actual, realized_champion_deltas=ev_realized
            )
            metrics_by_variant[f"direct:{alias}"][eid] = evaluate_rollout(direct_named[eid][alias], actual)

        # Full cross-model + multi-seed ensemble & Law-of-Total-Variance decomposition
        all_runs = [r for rs in emwm_named[eid].values() for r in rs]
        ens = _build_ensemble_rollout(eid, all_runs, label="emwm_ensemble")
        ensemble_rollouts[eid] = ens
        metrics_by_variant["emwm_ensemble"][eid] = evaluate_rollout(
            ens, actual, realized_champion_deltas=ev_realized
        )
        decompositions[eid] = decompose_rollout_uncertainty(emwm_named[eid], actual_states=actual)

        # ARX/GARCH
        metrics_by_variant["arx_garch"][eid] = evaluate_rollout(arx_results[eid], actual)

        # Memorization audit (dev_pre2025)
        if eid in emwm_anon:
            metrics_by_variant["emwm_anon"][eid] = evaluate_rollout(
                emwm_anon[eid][0], actual, realized_champion_deltas=ev_realized
            )
            metrics_by_variant["direct_anon"][eid] = evaluate_rollout(direct_anon[eid], actual)

        # Ablations
        if not skip_ablations:
            metrics_by_variant["ablation_no_dossiers"][eid] = evaluate_rollout(
                ablation_no_dossiers[eid], actual, realized_champion_deltas=ev_realized
            )
            metrics_by_variant["ablation_no_constraints"][eid] = evaluate_rollout(
                ablation_no_constraints[eid], actual, realized_champion_deltas=ev_realized
            )

    # 4. Calibration & UCB report
    uncertainty_cal = compute_uncertainty_calibration(list(decompositions.values()))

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

    # 5. National Champion Say-Do summary across all named primary+secondary rollouts
    champ_rollouts = {ev.event_id: emwm_named[ev.event_id][primary_model] for ev in events}
    actor_say_do, event_actor_say_do = _compute_champion_say_do_stats(
        champ_rollouts, realized_deltas_by_event=realized_deltas_by_event
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "models": list(models),
            "primary_model": primary_model,
            "seeds": [int(s) for s in seeds],
            "horizon_weeks": horizon_weeks,
            "ucb_seeds": [int(s) for s in ucb_seeds],
            "ucb_horizon": ucb_horizon,
            "ucb_budget": ucb_budget,
            "ucb_beta": ucb_beta,
            "skip_ablations": skip_ablations,
            "skip_ucb": skip_ucb,
            "ucb_json": str(ucb_json_path) if ucb_json_path is not None else None,
            "event_ids": [e.event_id for e in events],
        },
        "events": events,
        "dev_event_ids": [e.event_id for e in dev_events],
        "post_event_ids": [e.event_id for e in post_events],
        "actual_by_event": actual_by_event,
        "emwm_named": emwm_named,
        "ensemble_rollouts": ensemble_rollouts,
        "direct_named": direct_named,
        "arx_results": arx_results,
        "ablation_no_dossiers": ablation_no_dossiers,
        "ablation_no_constraints": ablation_no_constraints,
        "metrics_by_variant": metrics_by_variant,
        "decompositions": decompositions,
        "uncertainty_calibration": uncertainty_cal,
        "actor_say_do": actor_say_do,
        "event_actor_say_do": event_actor_say_do,
        "ucb_report": ucb_report,
        "ucb_dict": ucb_dict,
        "client_stats": client_stats_by_model,
    }


# ---------------------------------------------------------------------------
# Artifact Generators (Figs 1, 2, 3 + Table 1 + Say-Do Table + Report)
# ---------------------------------------------------------------------------


def generate_fig1_trajectories(bundle: dict[str, Any], out_path: Path) -> Path:
    """Fig 1: Predicted vs. actual 8-week WTI & ULSD crack-spread trajectories."""
    events: list[PolicyEvent] = bundle["events"]
    ev_by_id = {e.event_id: e for e in events}
    chosen_ids = [eid for eid in FIG1_PRIORITY_EVENTS if eid in ev_by_id]
    if not chosen_ids:
        chosen_ids = [e.event_id for e in events[:5]]

    n_cols = len(chosen_ids)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.0 * n_cols, 7.2), sharex=True)
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    primary = bundle["config"]["primary_model"]
    horizon = bundle["config"]["horizon_weeks"]
    weeks = np.arange(0, horizon + 1)

    for col, eid in enumerate(chosen_ids):
        ev = ev_by_id[eid]
        actual = bundle["actual_by_event"][eid]
        decomp: UncertaintyDecomposition = bundle["decompositions"][eid]
        direct = bundle["direct_named"][eid][primary]
        arx = bundle["arx_results"][eid]
        ens_m: EventMetrics = bundle["metrics_by_variant"]["emwm_ensemble"][eid]

        act_wti = np.array([s.wti_price for s in actual])
        act_crk = np.array([s.crack_spread for s in actual])

        sim_wti = np.array(decomp.weekly_wti_mean)
        sim_wti_std = np.sqrt(np.array(decomp.weekly_wti_stat_std) ** 2 + np.array(decomp.weekly_wti_epistemic_std) ** 2)
        sim_crk = np.array(decomp.weekly_crack_mean)
        sim_crk_std = np.sqrt(
            np.array(decomp.weekly_crack_stat_std) ** 2 + np.array(decomp.weekly_crack_epistemic_std) ** 2
        )

        dir_wti = np.array([s.wti_price for s in direct.weekly_states])
        dir_crk = np.array([s.crack_spread for s in direct.weekly_states])
        arx_wti = np.array([s.wti_price for s in arx.weekly_states])
        arx_crk = np.array([s.crack_spread for s in arx.weekly_states])

        split_tag = "Post-Cutoff" if ev.split == "test_post_cutoff" else "Pre-2025"
        short_lbl = SHORT_EVENT_LABELS.get(eid, eid)

        # Row 0: WTI Spot Price
        ax_w = axes[0, col]
        ax_w.fill_between(
            weeks,
            sim_wti - sim_wti_std,
            sim_wti + sim_wti_std,
            color=PALETTE["emwm_band"],
            alpha=0.35,
            label="EMWM ±1σ" if col == 0 else None,
        )
        ax_w.plot(weeks, act_wti, color=PALETTE["actual"], linewidth=2.3, marker="o", markersize=4, label="Actual" if col == 0 else None)
        ax_w.plot(weeks, sim_wti, color=PALETTE["emwm"], linewidth=2.1, marker="s", markersize=3.5, label="Full EMWM" if col == 0 else None)
        ax_w.plot(weeks, dir_wti, color=PALETTE["direct"], linewidth=1.7, linestyle="--", label="Direct LLM" if col == 0 else None)
        ax_w.plot(weeks, arx_wti, color=PALETTE["arx"], linewidth=1.7, linestyle=":", label="ARX/GARCH" if col == 0 else None)
        ax_w.set_title(f"{short_lbl}\n[{split_tag}] RMSE=${ens_m.wti_rmse_usd:.2f}", fontsize=9.5, fontweight="bold")
        if col == 0:
            ax_w.set_ylabel("WTI Spot ($/bbl)", fontsize=10, fontweight="bold")
        ax_w.grid(alpha=0.25)

        # Row 1: ULSD Crack Spread
        ax_c = axes[1, col]
        ax_c.fill_between(
            weeks,
            sim_crk - sim_crk_std,
            sim_crk + sim_crk_std,
            color=PALETTE["emwm_band"],
            alpha=0.35,
        )
        ax_c.plot(weeks, act_crk, color=PALETTE["actual"], linewidth=2.3, marker="o", markersize=4)
        ax_c.plot(weeks, sim_crk, color=PALETTE["emwm"], linewidth=2.1, marker="s", markersize=3.5)
        ax_c.plot(weeks, dir_crk, color=PALETTE["direct"], linewidth=1.7, linestyle="--")
        ax_c.plot(weeks, arx_crk, color=PALETTE["arx"], linewidth=1.7, linestyle=":")
        ax_c.set_title(f"Crack RMSE=${ens_m.crack_rmse_usd:.2f}", fontsize=9)
        ax_c.set_xlabel("Weeks Since Event (t)", fontsize=9)
        if col == 0:
            ax_c.set_ylabel("ULSD Crack Spread ($/bbl)", fontsize=10, fontweight="bold")
        ax_c.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.995))
    models_str = ", ".join(bundle["config"]["models"])
    fig.suptitle(
        f"Fig 1: Predicted vs. Actual 8-Week WTI & ULSD Crack-Spread Trajectories ({models_str})",
        fontsize=12.5,
        fontweight="bold",
        y=1.045,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2_cot_and_say_do(bundle: dict[str, Any], out_path: Path) -> Path:
    """Fig 2: Simulated vs. actual CFTC COT group net flows + National Champion Say-Do breakdown."""
    ens_metrics = list(bundle["metrics_by_variant"]["emwm_ensemble"].values())
    arx_metrics = list(bundle["metrics_by_variant"]["arx_garch"].values())
    ens_sum = _summarize_metrics(ens_metrics)
    arx_sum = _summarize_metrics(arx_metrics)

    # Pick showcase event for cumulative weekly COT trajectory (prefer Sep 2023 diesel ban or first event)
    events: list[PolicyEvent] = bundle["events"]
    ev_ids = [e.event_id for e in events]
    showcase_id = "2023_09_ru_diesel_ban" if "2023_09_ru_diesel_ban" in ev_ids else ev_ids[0]
    actual_sc = bundle["actual_by_event"][showcase_id]
    ens_sc: RolloutResult = bundle["ensemble_rollouts"][showcase_id]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))

    # --- Panel A (Top-Left): Mean CFTC COT Weekly Flow Correlation across all events ---
    ax00 = axes[0, 0]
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
    x = np.arange(len(groups))
    w = 0.35
    b1 = ax00.bar(x - w / 2, sim_vals, width=w, color=PALETTE["emwm"], label="Full EMWM (Layer 2B)")
    b2 = ax00.bar(x + w / 2, arx_vals, width=w, color=PALETTE["arx"], alpha=0.8, label="ARX/GARCH")
    ax00.axhline(0.0, color="#374151", linewidth=0.9)
    ax00.set_xticks(x)
    ax00.set_xticklabels(groups, fontsize=9)
    ax00.set_ylabel("Mean Pearson r (Weekly Flows)", fontsize=9.5)
    ax00.set_ylim(-0.65, 0.85)
    ax00.set_title(f"A. CFTC COT Flow Correlation ({len(events)} Golden Events)", fontsize=10.5, fontweight="bold")
    ax00.grid(axis="y", alpha=0.25)
    ax00.legend(fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax00.text(
            bar.get_x() + bar.get_width() / 2,
            h + (0.03 if h >= 0 else -0.06),
            f"{h:+.2f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
        )

    # --- Panel B (Top-Right): Cumulative COT Net Flows on Showcase Event ---
    ax01 = axes[0, 1]
    n_steps = min(len(actual_sc), len(ens_sc.weekly_states))
    weeks = np.arange(0, n_steps)
    grp_specs = [
        ("producer", "Producer/Hedger", "#B91C1C"),
        ("swap_dealer", "Swap Dealer", "#D97706"),
        ("managed_money", "Managed Money", "#1D4ED8"),
    ]
    for grp, label, color in grp_specs:
        sim_cum = np.array([(ens_sc.weekly_states[t].cot_net_by_group[grp] - ens_sc.weekly_states[0].cot_net_by_group[grp]) / 1000.0 for t in range(n_steps)])
        act_cum = np.array([(actual_sc[t].cot_net_by_group[grp] - actual_sc[0].cot_net_by_group[grp]) / 1000.0 for t in range(n_steps)])
        ax01.plot(weeks, sim_cum, color=color, linewidth=2.2, marker="s", markersize=3.5, label=f"{label} (Sim)")
        ax01.plot(weeks, act_cum, color=color, linewidth=1.6, linestyle="--", alpha=0.75, label=f"{label} (Actual)")
    ax01.axhline(0.0, color="#374151", linewidth=0.8)
    ax01.set_title(
        f"B. Cumulative COT Net Flows: {SHORT_EVENT_LABELS.get(showcase_id, showcase_id)}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax01.set_xlabel("Weeks Since Event (t)", fontsize=9)
    ax01.set_ylabel("Cumulative Net Flow (k Contracts)", fontsize=9.5)
    ax01.grid(alpha=0.25)
    ax01.legend(fontsize=7.5, ncol=2)

    # --- Panel C (Bottom-Left): National Champion Say vs. Do vs. Realized JODI/IEA ---
    ax10 = axes[1, 0]
    actor_stats: list[dict[str, Any]] = bundle["actor_say_do"]
    if actor_stats:
        a_labels = [a["display_name"] for a in actor_stats]
        say_vals = [a["mean_say"] for a in actor_stats]
        do_vals = [a["mean_do"] for a in actor_stats]
        has_real = any(a.get("mean_realized") is not None for a in actor_stats)
        xa = np.arange(len(a_labels))
        if has_real:
            real_vals = [a.get("mean_realized") or 0.0 for a in actor_stats]
            err_vals = [a.get("mean_realized_error") for a in actor_stats]
            bw = 0.26
            ax10.bar(xa - bw, say_vals, width=bw, color="#64748B", label='Implied "Say"')
            ax10.bar(xa, do_vals, width=bw, color="#1D4ED8", label='Sim "Do" (% Spare)')
            ax10.bar(xa + bw, real_vals, width=bw, color="#059669", label="Realized (JODI/IEA)")
            for i, err in enumerate(err_vals):
                top_y = max(say_vals[i], do_vals[i], real_vals[i], 0.0) + 0.05
                tag_txt = f"MAE={err:.2f}" if err is not None else f"|Gap|={actor_stats[i]['mean_abs_gap']:.2f}"
                ax10.text(xa[i], top_y, tag_txt, ha="center", va="bottom", fontsize=8, fontweight="bold", color="#B91C1C")
        else:
            gap_vals = [a["mean_abs_gap"] for a in actor_stats]
            ax10.bar(xa - 0.2, say_vals, width=0.36, color="#64748B", label='Implied "Say" (Public Stance)')
            ax10.bar(xa + 0.2, do_vals, width=0.36, color="#1D4ED8", label='Actual "Do" (% Spare Capacity)')
            for i, g in enumerate(gap_vals):
                top_y = max(say_vals[i], do_vals[i], 0.0) + 0.06
                ax10.text(xa[i], top_y, f"|Gap|={g:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B91C1C")
        ax10.axhline(0.0, color="#374151", linewidth=0.9)
        ax10.set_xticks(xa)
        ax10.set_xticklabels(a_labels, fontsize=8.5)
        ax10.set_ylim(-0.65, 0.78)
        ax10.legend(fontsize=8, loc="lower right")
    ax10.set_ylabel("Normalized Supply Signal / Delta", fontsize=9.5)
    ax10.set_title("C. National Champion Say–Do vs. Realized Supply", fontsize=10.5, fontweight="bold")
    ax10.grid(axis="y", alpha=0.25)

    # --- Panel D (Bottom-Right): Export Redirect Intent Mix & Confidence ---
    ax11 = axes[1, 1]
    if actor_stats:
        a_labels = [a["display_name"] for a in actor_stats]
        xa = np.arange(len(a_labels))
        low_p = np.array([a["redirect_low_pct"] for a in actor_stats])
        med_p = np.array([a["redirect_medium_pct"] for a in actor_stats])
        hi_p = np.array([a["redirect_high_pct"] for a in actor_stats])
        ax11.bar(xa, low_p, width=0.52, color="#CBD5E1", label="Low Redirect")
        ax11.bar(xa, med_p, width=0.52, bottom=low_p, color="#F59E0B", label="Medium Redirect")
        ax11.bar(xa, hi_p, width=0.52, bottom=low_p + med_p, color="#DC2626", label="High Redirect")
        for i, a in enumerate(actor_stats):
            ax11.text(xa[i], 103, f"Conf={a['mean_confidence']:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax11.set_xticks(xa)
        ax11.set_xticklabels(a_labels, fontsize=9)
        ax11.set_ylim(0, 118)
        ax11.legend(fontsize=8.5, loc="lower right")
    ax11.set_ylabel("Export Redirect Intent Share (%)", fontsize=9.5)
    ax11.set_title("D. Export Rerouting Intent & Strategic Confidence", fontsize=10.5, fontweight="bold")
    ax11.grid(axis="y", alpha=0.25)

    models_str = ", ".join(bundle["config"]["models"])
    fig.suptitle(
        f"Fig 2: CFTC COT Heterogeneous Flows & National Champion Say–Do Behavior ({models_str})",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig3_uncertainty_and_ucb(bundle: dict[str, Any], out_path: Path) -> Path:
    """Fig 3: Epistemic uncertainty vs. OOS error calibration + Layer 3 UCB fragility discovery curve."""
    decomps: dict[str, UncertaintyDecomposition] = bundle["decompositions"]
    cal = bundle["uncertainty_calibration"]
    ev_by_id = {e.event_id: e for e in bundle["events"]}
    ucb_dict = bundle.get("ucb_dict")

    n_panels = 3 if ucb_dict is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.7))
    if n_panels == 1:
        axes = [axes]

    # --- Panel A: Epistemic Uncertainty vs. Out-of-Sample Error Calibration ---
    ax0 = axes[0]
    xs_dev, ys_dev, lbls_dev = [], [], []
    xs_post, ys_post, lbls_post = [], [], []
    for eid, d in decomps.items():
        if d.ensemble_wti_rmse_usd is None:
            continue
        x_val = d.wti_path_mean_epistemic_std
        # If single-model run (epistemic == 0), fall back cleanly to total std with explicit axis label
        if cal.get("mean_epistemic_std_wti", 0.0) == 0.0 and d.wti_path_mean_stat_std > 0.0:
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
        ax0.scatter(xs_dev, ys_dev, s=70, color=PALETTE["dev"], edgecolor="white", linewidth=0.8, label="Pre-2025 Dev", zorder=3)
    if xs_post:
        ax0.scatter(xs_post, ys_post, s=80, marker="D", color=PALETTE["post"], edgecolor="white", linewidth=0.8, label="Post-Cutoff 2025–26", zorder=3)

    all_x = np.array(xs_dev + xs_post, dtype=float)
    all_y = np.array(ys_dev + ys_post, dtype=float)
    pts = sorted(
        zip(xs_dev + xs_post, ys_dev + ys_post, lbls_dev + lbls_post),
        key=lambda item: (item[0], item[1]),
    )
    x_max = float(np.max(all_x)) if len(all_x) else 1.0
    x_span = max(float(np.ptp(all_x)), 1e-6) if len(all_x) else 1.0
    y_span = max(float(np.ptp(all_y)), 1e-6) if len(all_y) else 1.0
    placed: list[tuple[float, float]] = []
    for idx_pt, (xv, yv, txt) in enumerate(pts):
        near_right = (x_max - xv) < 0.28 * x_span
        dx = -6 if near_right else 6
        ha = "right" if near_right else "left"
        dy = 5
        for px, py in placed:
            if abs(xv - px) < 0.22 * x_span and abs(yv - py) < 0.14 * y_span:
                dy = -11 if (idx_pt % 2 == 1) else 10
        placed.append((xv, yv))
        ax0.annotate(txt, (xv, yv), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.5, alpha=0.92)
    ax0.margins(x=0.14, y=0.14)

    if len(all_x) >= 2 and np.std(all_x) > 1e-9:
        slope, intercept = np.polyfit(all_x, all_y, 1)
        x_line = np.linspace(float(np.min(all_x)), float(np.max(all_x)), 40)
        ax0.plot(x_line, slope * x_line + intercept, color="#4B5563", linestyle="--", linewidth=1.4, label="OLS Fit")

    r_epist = cal.get("epistemic_vs_wti_rmse_corr")
    r_tot = cal.get("total_unc_vs_wti_rmse_corr")
    r_str = f"r(epist)={r_epist:+.2f}" if r_epist is not None else "r(epist)=n/a"
    rt_str = f"r(total)={r_tot:+.2f}" if r_tot is not None else ""
    ax0.set_title(f"A. Epistemic Unc. vs. OOS Error\n{r_str} {rt_str}".strip(), fontsize=10, fontweight="bold")
    x_label = (
        "Cross-Model Epistemic Std ($/bbl WTI)"
        if (cal.get("mean_epistemic_std_wti") or 0.0) > 0.0
        else "Within-Model Statistical Std ($/bbl WTI)"
    )
    ax0.set_xlabel(x_label, fontsize=9)
    ax0.set_ylabel("Realized 8-Week WTI RMSE ($/bbl)", fontsize=9)
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8, loc="best")

    # --- Panels B & C: Layer 3 UCB Discovery Curves ---
    if ucb_dict is not None:
        budget = int(ucb_dict["budget"])
        top_k = int(ucb_dict["top_k_target"])
        steps = np.arange(1, budget + 1)
        curves = ucb_dict["curves"]
        sm = ucb_dict["summary_metrics"]

        ax1 = axes[1]
        ax1.plot(steps, curves["ucb"]["cum_best_impact"], color=PALETTE["emwm"], linewidth=2.4, marker="o", markersize=4, label="UCB (Tail + β·Unc)")
        ax1.plot(steps, curves["naive_largest_shock"]["cum_best_impact"], color=PALETTE["direct"], linewidth=2.0, linestyle="--", label="Naive Largest-Shock")
        ax1.plot(steps, curves["random"]["cum_best_impact"], color="#6B7280", linewidth=2.0, linestyle=":", label="Random (50-run avg)")
        ax1.axhline(sm["oracle_max_tail_impact"], color="#111827", linestyle="-.", alpha=0.55, label="24-Grid Oracle Max")
        ax1.set_title("B. Layer 3 Peak Fragility Discovered", fontsize=10, fontweight="bold")
        ax1.set_xlabel("Rollout Budget (Scenarios Evaluated)", fontsize=9)
        ax1.set_ylabel("Best Tail Impact Score Found", fontsize=9)
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=8, loc="lower right")

        ax2 = axes[2]
        ax2.plot(steps, np.array(curves["ucb"]["top_k_recall"]) * 100.0, color=PALETTE["emwm"], linewidth=2.4, marker="o", markersize=4, label=f"UCB (AUC={sm['ucb_auc_recall']:.3f})")
        ax2.plot(steps, np.array(curves["naive_largest_shock"]["top_k_recall"]) * 100.0, color=PALETTE["direct"], linewidth=2.0, linestyle="--", label=f"Naive Shock (AUC={sm['naive_auc_recall']:.3f})")
        ax2.plot(steps, np.array(curves["random"]["top_k_recall"]) * 100.0, color="#6B7280", linewidth=2.0, linestyle=":", label=f"Random (AUC={sm['random_auc_recall']:.3f})")
        ax2.set_title(f"C. Top-{top_k} Fragility Regimes Recall", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Rollout Budget (Scenarios Evaluated)", fontsize=9)
        ax2.set_ylabel(f"Top-{top_k} Regimes Discovered (%)", fontsize=9)
        ax2.set_ylim(-5, 108)
        ax2.grid(alpha=0.25)
        ax2.legend(fontsize=8, loc="lower right")

    models_str = ", ".join(bundle["config"]["models"])
    fig.suptitle(
        f"Fig 3: Uncertainty Calibration & Layer 3 Active Counterfactual Exploration ({models_str})",
        fontsize=12,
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


def generate_tables(
    bundle: dict[str, Any],
    *,
    out_dir: Path,
    tag: str,
) -> tuple[Path, Path, Path]:
    """Generate Table 1 (Markdown + CSV) and National Champion Say-Do Markdown table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models = bundle["config"]["models"]
    primary = bundle["config"]["primary_model"]
    dev_ids = set(bundle["dev_event_ids"])
    post_ids = set(bundle["post_event_ids"])
    all_ids = [e.event_id for e in bundle["events"]]
    mv: dict[str, dict[str, EventMetrics]] = bundle["metrics_by_variant"]

    def _subset_summary(variant: str, id_filter: set[str] | None = None) -> dict[str, Any]:
        items = [
            m for eid, m in mv.get(variant, {}).items() if (id_filter is None or eid in id_filter)
        ]
        return _summarize_metrics(items)

    # Ordered rows for Table 1A
    table1a_specs: list[tuple[str, str]] = [
        ("emwm_ensemble", "**Full EMWM (Ensemble)**"),
        (f"emwm:{primary}", f"Full EMWM (`{primary}`)"),
    ]
    for sec in models[1:]:
        table1a_specs.append((f"emwm:{sec}", f"Full EMWM (`{sec}`)"))
    table1a_specs.append((f"direct:{primary}", f"Direct LLM (`{primary}`)"))
    for sec in models[1:]:
        table1a_specs.append((f"direct:{sec}", f"Direct LLM (`{sec}`)"))
    table1a_specs.append(("arx_garch", "Classical ARX/GARCH"))
    if not bundle["config"]["skip_ablations"]:
        table1a_specs.append(("ablation_no_dossiers", f"Ablation: `--no-dossiers` (`{primary}`)"))
        table1a_specs.append(("ablation_no_constraints", f"Ablation: `--no-constraints` (`{primary}`)"))

    md: list[str] = [
        f"# Table 1: v1 Benchmark, Memorization Audit & Ablation Results (`{tag}`)",
        "",
        f"- **Generated (UTC):** `{bundle['generated_at_utc']}`",
        f"- **Models:** `{', '.join(models)}` | **Seeds:** `{bundle['config']['seeds']}` | **Horizon:** `{bundle['config']['horizon_weeks']}` weeks",
        f"- **Golden Events:** `{len(all_ids)}` total (`{len(dev_ids)}` pre-2025 dev + `{len(post_ids)}` strictly post-cutoff 2025–2026)",
        "",
        "## 1A. Main Model Benchmark (All Events vs. Strictly Post-Cutoff 2025–2026)",
        "",
        "| Model / Variant | Split | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Flow Corr | Say–Do Gap | Say–Do Realized Err |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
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
                f"{_fmt_signed(s['cot_corr_mean'])} | "
                f"{_fmt_float(s['say_do_gap'])} | "
                f"{_fmt_float(s['say_do_realized_error'])} |"
            )
            csv_rows.append({"section": "1A_benchmark", "variant": var_key, "split": split_label, **s})

    # --- Section 1B: Named vs. Anonymized Memorization Audit (Pre-2025 Events) ---
    md.extend(
        [
            "",
            f"## 1B. Named vs. Anonymized Memorization Audit (Pre-2025 Events, `{primary}`)",
            "",
            "| Architecture | Named WTI RMSE | Anon WTI RMSE | Δ WTI (Anon − Named) | Named Crack RMSE | Anon Crack RMSE | Δ Crack | Named 8w Dir | Anon 8w Dir |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arch_lbl, named_k, anon_k in (
        ("**Full EMWM**", f"emwm:{primary}", "emwm_anon"),
        ("Direct LLM Baseline", f"direct:{primary}", "direct_anon"),
    ):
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
                    "wti_mae": dwti,
                    "crack_mae": dcrk,
                }
            )

    # --- Section 1C: Grounding & Constraint Ablations ---
    if not bundle["config"]["skip_ablations"]:
        md.extend(
            [
                "",
                f"## 1C. Grounding & Constraint Ablation Comparison (`{primary}`)",
                "",
                "| Variant | Split | WTI RMSE | Δ WTI vs. Full | Crack RMSE | Δ Crack vs. Full | COT Flow Corr | Say–Do Gap | Say–Do Realized Err |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for split_label, id_filter in (("All 9 Events", None), ("Post-Cutoff 2025–26", post_ids)):
            base = _subset_summary(f"emwm:{primary}", id_filter)
            if base["n_events"] == 0:
                continue
            for v_key, v_lbl in (
                (f"emwm:{primary}", "**Full EMWM (Grounded + Constrained)**"),
                ("ablation_no_dossiers", "Ablation: `--no-dossiers`"),
                ("ablation_no_constraints", "Ablation: `--no-constraints`"),
            ):
                sv = _subset_summary(v_key, id_filter)
                dwti = sv["wti_rmse"] - base["wti_rmse"]
                dcrk = sv["crack_rmse"] - base["crack_rmse"]
                md.append(
                    f"| {v_lbl} | {split_label} | {_fmt_usd(sv['wti_rmse'])} | {dwti:+.2f} | "
                    f"{_fmt_usd(sv['crack_rmse'])} | {dcrk:+.2f} | {_fmt_signed(sv['cot_corr_mean'])} | "
                    f"{_fmt_float(sv['say_do_gap'])} | {_fmt_float(sv['say_do_realized_error'])} |"
                )

    # --- Section 1D: Per-Event Breakdown ---
    md.extend(
        [
            "",
            "## 1D. Per-Event WTI & Crack-Spread 8-Week RMSE Breakdown",
            "",
            "| Event ID | Split | EMWM Ens WTI | Direct LLM WTI | ARX/GARCH WTI | EMWM Ens Crack | Direct Crack | ARX Crack | Epistemic Std |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ev in bundle["events"]:
        eid = ev.event_id
        m_ens = mv["emwm_ensemble"][eid]
        m_dir = mv[f"direct:{primary}"][eid]
        m_arx = mv["arx_garch"][eid]
        dec: UncertaintyDecomposition = bundle["decompositions"][eid]
        split_s = "Post-2025" if ev.split == "test_post_cutoff" else "Pre-2025"
        md.append(
            f"| `{eid}` | {split_s} | ${m_ens.wti_rmse_usd:.2f} | ${m_dir.wti_rmse_usd:.2f} | ${m_arx.wti_rmse_usd:.2f} | "
            f"${m_ens.crack_rmse_usd:.2f} | ${m_dir.crack_rmse_usd:.2f} | ${m_arx.crack_rmse_usd:.2f} | "
            f"${dec.wti_path_mean_epistemic_std:.2f} |"
        )

    table1_md_path = out_dir / f"table1_benchmark_and_ablations_{tag}.md"
    table1_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # Write CSV
    table1_csv_path = out_dir / f"table1_benchmark_and_ablations_{tag}.csv"
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with table1_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(csv_rows)

    # --- Accompanying National Champion Say-Do Markdown Table ---
    sd_lines = [
        f"# National Champion Say–Do Gap Summary Table (`{tag}`)",
        "",
        f"- **Model:** `{primary}` | **Events:** `{len(all_ids)}` | **Seeds:** `{bundle['config']['seeds']}`",
        "",
        "## Aggregate Say–Do Behavior by National Champion",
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

    return table1_md_path, table1_csv_path, say_do_md_path


def save_v1_artifacts(
    bundle: dict[str, Any],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    tag: str = "v1",
) -> dict[str, Path]:
    """Generate and persist all 4 core v1 artifacts + summary JSON & unified Markdown report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    artifacts["fig1"] = generate_fig1_trajectories(bundle, out_dir / f"fig1_trajectories_{tag}.png")
    artifacts["fig2"] = generate_fig2_cot_and_say_do(bundle, out_dir / f"fig2_cot_flows_and_say_do_{tag}.png")
    t1_md, t1_csv, sd_md = generate_tables(bundle, out_dir=out_dir, tag=tag)
    artifacts["table1_md"] = t1_md
    artifacts["table1_csv"] = t1_csv
    artifacts["say_do_md"] = sd_md
    artifacts["fig3"] = generate_fig3_uncertainty_and_ucb(bundle, out_dir / f"fig3_uncertainty_and_ucb_{tag}.png")

    if bundle.get("ucb_report") is not None:
        ucb_json, ucb_md, ucb_png = save_ucb_artifacts(bundle["ucb_report"], out_dir=out_dir, tag=tag)
        artifacts["ucb_json"] = ucb_json
        artifacts["ucb_md"] = ucb_md
        artifacts["ucb_png"] = ucb_png

    # Machine-readable summary JSON
    summary_payload = {
        "generated_at_utc": bundle["generated_at_utc"],
        "tag": tag,
        "config": bundle["config"],
        "client_stats": bundle["client_stats"],
        "uncertainty_calibration": bundle["uncertainty_calibration"],
        "actor_say_do": bundle["actor_say_do"],
        "metrics_by_variant": {
            var: {eid: asdict(m) for eid, m in ev_map.items()}
            for var, ev_map in bundle["metrics_by_variant"].items()
        },
        "decompositions": {eid: asdict(d) for eid, d in bundle["decompositions"].items()},
        "ucb_summary": bundle["ucb_dict"]["summary_metrics"] if bundle.get("ucb_dict") else None,
        "artifacts": {k: str(v) for k, v in artifacts.items()},
    }
    summary_json_path = out_dir / f"v1_summary_{tag}.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    artifacts["summary_json"] = summary_json_path

    # Unified v1 Markdown Report
    cal = bundle["uncertainty_calibration"]
    report_lines = [
        f"# Energy Market World Model — v1 Benchmark Report (`{tag}`)",
        "",
        f"- **Generated (UTC):** `{bundle['generated_at_utc']}`",
        f"- **Models:** `{', '.join(bundle['config']['models'])}` | **Seeds:** `{bundle['config']['seeds']}` | **Horizon:** `{bundle['config']['horizon_weeks']}` weeks",
        f"- **LLM Cache Stats:** `{json.dumps(bundle['client_stats'])}`",
        "",
        "## Generated Core Artifacts",
        "",
        f"1. **Fig 1 — Trajectory Comparison:** `{artifacts['fig1'].name}`",
        f"2. **Fig 2 — CFTC COT Flows & National Champion Say–Do:** `{artifacts['fig2'].name}` + `{artifacts['say_do_md'].name}`",
        f"3. **Table 1 — Benchmark, Memorization Audit & Ablations:** `{artifacts['table1_md'].name}` (`{artifacts['table1_csv'].name}`)",
        f"4. **Fig 3 — Epistemic Uncertainty Calibration & Layer 3 UCB Discovery:** `{artifacts['fig3'].name}`",
        "",
        "## Uncertainty Calibration Summary",
        "",
        f"- **Events paired with ground truth:** `{cal.get('n_events')}`",
        f"- **Mean Cross-Model Epistemic Std (WTI):** `{cal.get('mean_epistemic_std_wti')}` $/bbl",
        f"- **Mean Within-Model Statistical Std (WTI):** `{cal.get('mean_stat_std_wti')}` $/bbl",
        f"- **Pearson r (Epistemic Std vs. OOS WTI RMSE):** `{cal.get('epistemic_vs_wti_rmse_corr')}`",
        f"- **Pearson r (Total Unc. vs. OOS WTI RMSE):** `{cal.get('total_unc_vs_wti_rmse_corr')}`",
        "",
    ]
    if bundle.get("ucb_dict"):
        sm = bundle["ucb_dict"]["summary_metrics"]
        report_lines.extend(
            [
                "## Layer 3 UCB Counterfactual Exploration Summary",
                "",
                f"- **UCB Recall @ 8 / @ Budget / AUC:** `{sm['ucb_recall_at_8']*100:.1f}%` / `{sm['ucb_recall_at_budget']*100:.1f}%` / `{sm['ucb_auc_recall']:.3f}`",
                f"- **Naive Largest-Shock Recall @ 8 / @ Budget / AUC:** `{sm['naive_recall_at_8']*100:.1f}%` / `{sm['naive_recall_at_budget']*100:.1f}%` / `{sm['naive_auc_recall']:.3f}`",
                f"- **Random Selection Recall @ 8 / @ Budget / AUC:** `{sm['random_recall_at_8']*100:.1f}%` / `{sm['random_recall_at_budget']*100:.1f}%` / `{sm['random_auc_recall']:.3f}`",
                "",
            ]
        )

    report_lines.append(t1_md.read_text(encoding="utf-8"))
    report_md_path = out_dir / f"v1_report_{tag}.md"
    report_md_path.write_text("\n".join(report_lines), encoding="utf-8")
    artifacts["report_md"] = report_md_path

    # Save manifest so bare `scripts/run_v1.py --from-cache` replays this exact configuration
    manifest = {
        "updated_at_utc": bundle["generated_at_utc"],
        "models": bundle["config"]["models"],
        "seeds": bundle["config"]["seeds"],
        "horizon_weeks": bundle["config"]["horizon_weeks"],
        "ucb_seeds": bundle["config"]["ucb_seeds"],
        "ucb_horizon": bundle["config"]["ucb_horizon"],
        "ucb_budget": bundle["config"]["ucb_budget"],
        "ucb_beta": bundle["config"]["ucb_beta"],
        "skip_ablations": bundle["config"]["skip_ablations"],
        "skip_ucb": bundle["config"]["skip_ucb"],
        "ucb_json": bundle["config"].get("ucb_json"),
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
        description="Run reproducible v1 Energy Market World Model benchmark sweep & generate core figures/tables."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model aliases from configs/models.yaml (default: qwen2.5-7b llama3.1-8b, or mock mock-alt with --backend mock).",
    )
    parser.add_argument(
        "--backend",
        choices=("ollama", "mock"),
        default=None,
        help="Convenience shortcut: `--backend mock` runs with models `mock mock-alt` and tag `mock`.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Rollout seeds (default: [42] or [0, 1, 2] for mock).")
    parser.add_argument("--horizon", type=int, default=None, help="Rollout horizon in weeks (default: 8).")
    parser.add_argument("--events", nargs="+", default=None, help="Optional subset of event IDs from golden_events.yaml.")
    parser.add_argument("--ucb-seeds", nargs="+", type=int, default=None, help="Seeds per scenario for Layer 3 UCB grid.")
    parser.add_argument("--ucb-horizon", type=int, default=None, help="Weeks per UCB counterfactual scenario (default: 4).")
    parser.add_argument("--ucb-budget", type=int, default=None, help="UCB rollout budget out of 24 (default: 16).")
    parser.add_argument("--ucb-beta", type=float, default=None, help="UCB exploration coefficient beta (default: 1.5).")
    parser.add_argument("--ucb-json", type=Path, default=None, help="Optional pre-computed UCB JSON report to plot in Fig 3.")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip --no-dossiers and --no-constraints ablations.")
    parser.add_argument("--skip-ucb", action="store_true", help="Skip Layer 3 UCB 24-scenario grid evaluation.")
    parser.add_argument("--from-cache", action="store_true", help="Strict cache-only replay (0 LLM API calls).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for figures and tables.")
    parser.add_argument("--tag", default=None, help="Output filename tag (default: 'v1' or 'mock').")
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH, help="SQLite LLM cache path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    args = parse_args(argv)

    # In bare `--from-cache` mode, restore last_run_manifest.json defaults unless overridden via CLI
    manifest: dict[str, Any] = {}
    manifest_path = args.out_dir / MANIFEST_FILENAME
    if args.from_cache and args.models is None and args.backend is None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        logger.info("Loaded cache replay manifest from %s (tag=%s, models=%s)", manifest_path, manifest.get("tag"), manifest.get("models"))

    if args.models is not None:
        models = list(args.models)
    elif args.backend == "mock":
        models = ["mock", "mock-alt"]
    elif manifest.get("models"):
        models = list(manifest["models"])
    else:
        models = ["qwen2.5-7b", "llama3.1-8b"]

    is_mock = args.backend == "mock" or all(m.startswith("mock") for m in models)
    seeds = args.seeds if args.seeds is not None else (list(manifest["seeds"]) if manifest.get("seeds") else ([0, 1, 2] if is_mock else [42]))
    horizon = args.horizon if args.horizon is not None else int(manifest.get("horizon_weeks", 8))
    ucb_seeds = args.ucb_seeds if args.ucb_seeds is not None else (list(manifest["ucb_seeds"]) if manifest.get("ucb_seeds") else ([0, 1] if is_mock else [0]))
    ucb_horizon = args.ucb_horizon if args.ucb_horizon is not None else int(manifest.get("ucb_horizon", 4))
    ucb_budget = args.ucb_budget if args.ucb_budget is not None else int(manifest.get("ucb_budget", 16))
    ucb_beta = args.ucb_beta if args.ucb_beta is not None else float(manifest.get("ucb_beta", 1.5))
    skip_ablations = bool(args.skip_ablations or (args.from_cache and manifest.get("skip_ablations", False)))
    skip_ucb = bool(args.skip_ucb or (args.from_cache and manifest.get("skip_ucb", False)))
    ucb_json = (
        args.ucb_json
        if args.ucb_json is not None
        else (Path(manifest["ucb_json"]) if (args.from_cache and manifest.get("ucb_json")) else None)
    )
    event_ids = args.events if args.events is not None else (manifest.get("event_ids") if args.from_cache else None)
    tag = args.tag if args.tag is not None else (manifest.get("tag") if manifest.get("tag") else ("mock" if is_mock else "v1"))

    bundle = run_v1_suite(
        models=models,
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
        cache_path=args.cache_path,
        cache_only=args.from_cache,
    )
    artifacts = save_v1_artifacts(bundle, out_dir=args.out_dir, tag=tag)

    print("\n" + artifacts["table1_md"].read_text(encoding="utf-8"))
    print("Generated v1 artifacts:")
    for key, path in artifacts.items():
        print(f"  - {key:12s}: {path}")
    print(f"LLM Cache Stats: {bundle['client_stats']}")


if __name__ == "__main__":
    main()

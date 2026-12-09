"""Shared evaluation metrics and model-comparison harness (Day 5).

Evaluates any `RolloutResult` (EMWM, Direct LLM, ARX/GARCH, or ablations)
against actual `weekly_panel.parquet` ground truth on:
  - 8-week WTI & ULSD crack-spread RMSE / MAE
  - Weekly & cumulative directional accuracy (WTI & crack)
  - CFTC Disaggregated COT group weekly flow correlations
  - National Champion Say-Do Gap metrics & confidence calibration

Usage:
  uv run python -m src.eval.metrics --event-id 2023_09_ru_diesel_ban --backend mock
  uv run python -m src.eval.metrics --event-id 2023_09_ru_diesel_ban --model qwen2.5-7b
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml

from src.baselines.arx_garch import run_arx_garch_baseline
from src.baselines.chronos_baseline import (
    DEFAULT_CHRONOS_CACHE,
    DEFAULT_CHRONOS_MODEL,
    ChronosBackend,
    run_chronos_baseline,
)
from src.baselines.direct_llm import run_direct_llm_baseline
from src.baselines.rssm_baseline import run_rssm_baseline
from src.engine.market_engine import DEFAULT_ENGINE_V2_YAML, EngineParams
from src.llm.cache import DEFAULT_CACHE_PATH
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutMode, RolloutResult
from src.simulation.rollout import (
    DEFAULT_PANEL_PARQUET,
    DEFAULT_TRADERS_V2_YAML,
    get_event_by_id,
    load_initial_macro_context_from_panel,
    load_initial_state_from_panel,
    run_rollout,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REALIZED_DELTAS_YAML = PROJECT_ROOT / "data" / "processed" / "champion_realized_deltas.yaml"

STANCE_IMPLIED_DELTA: dict[str, float] = {
    "retaliate": -0.50,
    "cut": -0.35,
    "hold_quota": 0.00,
    "expand": 0.35,
    "release_spr": 0.45,
}


def load_realized_champion_deltas(
    path: Path | str = DEFAULT_REALIZED_DELTAS_YAML,
) -> dict[str, dict[str, float]]:
    """Load post-event JODI/OPEC/IEA realized physical deltas (% spare) keyed by event_id -> actor_id.

    Evaluation-only ground truth; returns an empty dict if the file does not exist.
    """
    yaml_path = Path(path)
    if not yaml_path.exists():
        return {}
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    events_map = raw.get("events", raw)
    out: dict[str, dict[str, float]] = {}
    for eid, ev_entry in events_map.items():
        actors_map = ev_entry.get("actors", ev_entry) if isinstance(ev_entry, Mapping) else {}
        parsed_actors: dict[str, float] = {}
        for actor_id, spec in actors_map.items():
            if isinstance(spec, Mapping) and "realized_delta_pct_spare" in spec:
                parsed_actors[str(actor_id)] = float(spec["realized_delta_pct_spare"])
            elif isinstance(spec, (int, float)):
                parsed_actors[str(actor_id)] = float(spec)
        if parsed_actors:
            out[str(eid)] = parsed_actors
    return out


@dataclass
class EventMetrics:
    event_id: str
    mode: RolloutMode
    model_name: str
    seed: int
    horizon_weeks: int
    wti_rmse_usd: float
    wti_mae_usd: float
    wti_end_error_usd: float
    crack_rmse_usd: float
    crack_mae_usd: float
    crack_end_error_usd: float
    wti_weekly_dir_acc: float
    crack_weekly_dir_acc: float
    wti_cum_dir_match: bool
    crack_cum_dir_match: bool
    cot_flow_corr_producer: float | None
    cot_flow_corr_swap_dealer: float | None
    cot_flow_corr_managed_money: float | None
    cot_flow_corr_mean: float | None
    say_do_gap_mean_abs: float | None
    say_do_realized_error: float | None
    mean_champion_confidence: float | None


def load_ground_truth_states(
    event: PolicyEvent,
    panel: pd.DataFrame | None = None,
    *,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    horizon_weeks: int = 8,
) -> list[MarketState]:
    """Extract the exact actual t=0..H MarketState sequence from weekly_panel.parquet."""
    df = panel.copy() if panel is not None else pd.read_parquet(panel_path)
    df = df.sort_values("week_date").reset_index(drop=True)
    pre = df[df["week_date"] <= pd.Timestamp(event.announcement_date)]
    if pre.empty:
        raise ValueError(f"No pre-event observations before {event.announcement_date} for {event.event_id}.")

    start_idx = int(pre.index[-1])
    window = df.iloc[start_idx : start_idx + horizon_weeks + 1]
    if len(window) < horizon_weeks + 1:
        raise ValueError(
            f"Incomplete ground truth for {event.event_id}: expected {horizon_weeks + 1} rows, got {len(window)}."
        )

    states: list[MarketState] = []
    for _, row in window.iterrows():
        states.append(
            MarketState(
                week_date=pd.Timestamp(row["week_date"]).date(),
                wti_price=float(row["wti_price"]),
                ulsd_price=float(row["ulsd_price"]),
                crack_spread=float(row["crack_spread"]),
                distillate_inv_z=float(row["distillate_inv_z"]),
                refinery_util=float(row["refinery_util"]),
                realized_vol=float(row["realized_vol"]),
                cot_net_by_group=COTNetPositions(
                    producer=float(row["cot_producer_net"]),
                    swap_dealer=float(row["cot_swap_dealer_net"]),
                    managed_money=float(row["cot_managed_money_net"]),
                ),
            )
        )
    return states


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return None
    val = float(np.corrcoef(x, y)[0, 1])
    return round(val, 4) if math.isfinite(val) else None


def _dir_acc(pred_diffs: np.ndarray, act_diffs: np.ndarray) -> float:
    if len(pred_diffs) == 0:
        return 0.0
    matches = np.sign(pred_diffs) == np.sign(act_diffs)
    return round(float(np.mean(matches)), 4)


def evaluate_rollout(
    result: RolloutResult,
    actual_states: list[MarketState],
    *,
    realized_champion_deltas: Mapping[str, float] | None = None,
) -> EventMetrics:
    """Compute full standardized metrics for a single RolloutResult against actual_states."""
    n = min(len(result.weekly_states), len(actual_states))
    if n < 2:
        raise ValueError(f"Need at least 2 states (t=0, t=1) to evaluate rollout; got {n}.")

    pred = result.weekly_states[:n]
    act = actual_states[:n]
    horizon = n - 1

    pred_wti = np.array([s.wti_price for s in pred], dtype=float)
    act_wti = np.array([s.wti_price for s in act], dtype=float)
    pred_crk = np.array([s.crack_spread for s in pred], dtype=float)
    act_crk = np.array([s.crack_spread for s in act], dtype=float)

    # Error metrics over post-event steps t=1..H
    wti_err = pred_wti[1:] - act_wti[1:]
    crk_err = pred_crk[1:] - act_crk[1:]

    wti_rmse = float(np.sqrt(np.mean(wti_err ** 2)))
    wti_mae = float(np.mean(np.abs(wti_err)))
    crk_rmse = float(np.sqrt(np.mean(crk_err ** 2)))
    crk_mae = float(np.mean(np.abs(crk_err)))

    # Weekly & cumulative directional accuracy
    wti_dir_acc = _dir_acc(np.diff(pred_wti), np.diff(act_wti))
    crk_dir_acc = _dir_acc(np.diff(pred_crk), np.diff(act_crk))
    wti_cum_match = bool(np.sign(pred_wti[-1] - pred_wti[0]) == np.sign(act_wti[-1] - act_wti[0]))
    crk_cum_match = bool(np.sign(pred_crk[-1] - pred_crk[0]) == np.sign(act_crk[-1] - act_crk[0]))

    # CFTC COT weekly group net-flow correlations
    corrs: dict[str, float | None] = {}
    for grp in ("producer", "swap_dealer", "managed_money"):
        p_flows = np.diff([s.cot_net_by_group[grp] for s in pred])  # type: ignore[index]
        a_flows = np.diff([s.cot_net_by_group[grp] for s in act])   # type: ignore[index]
        corrs[grp] = _safe_corr(p_flows, a_flows)

    valid_corrs = [v for v in corrs.values() if v is not None]
    mean_cot_corr = round(float(np.mean(valid_corrs)), 4) if valid_corrs else None

    # National Champion Say-Do Gap & confidence metrics
    all_champ_actions = [c for week_list in result.champion_actions.values() for c in week_list]
    if all_champ_actions:
        say_do_gaps = [
            abs(STANCE_IMPLIED_DELTA.get(c.public_stance, 0.0) - c.actual_supply_delta_pct_spare)
            for c in all_champ_actions
        ]
        say_do_mean = round(float(np.mean(say_do_gaps)), 4)
        mean_conf = round(float(np.mean([c.confidence for c in all_champ_actions])), 4)

        if realized_champion_deltas:
            by_actor: dict[str, list[float]] = {}
            for c in all_champ_actions:
                if c.actor in realized_champion_deltas:
                    by_actor.setdefault(c.actor, []).append(c.actual_supply_delta_pct_spare)
            errs = [
                abs(float(np.mean(vals)) - float(realized_champion_deltas[actor]))
                for actor, vals in by_actor.items()
            ]
            say_do_real_err = round(float(np.mean(errs)), 4) if errs else None
        else:
            say_do_real_err = None
    else:
        say_do_mean = None
        mean_conf = None
        say_do_real_err = None

    return EventMetrics(
        event_id=result.event_id,
        mode=result.mode,
        model_name=result.model_name,
        seed=result.seed,
        horizon_weeks=horizon,
        wti_rmse_usd=round(wti_rmse, 3),
        wti_mae_usd=round(wti_mae, 3),
        wti_end_error_usd=round(float(wti_err[-1]), 3),
        crack_rmse_usd=round(crk_rmse, 3),
        crack_mae_usd=round(crk_mae, 3),
        crack_end_error_usd=round(float(crk_err[-1]), 3),
        wti_weekly_dir_acc=wti_dir_acc,
        crack_weekly_dir_acc=crk_dir_acc,
        wti_cum_dir_match=wti_cum_match,
        crack_cum_dir_match=crk_cum_match,
        cot_flow_corr_producer=corrs["producer"],
        cot_flow_corr_swap_dealer=corrs["swap_dealer"],
        cot_flow_corr_managed_money=corrs["managed_money"],
        cot_flow_corr_mean=mean_cot_corr,
        say_do_gap_mean_abs=say_do_mean,
        say_do_realized_error=say_do_real_err,
        mean_champion_confidence=mean_conf,
    )


def format_metrics_table(metrics_list: list[EventMetrics]) -> str:
    """Format a list of EventMetrics as a clean GitHub-flavored Markdown comparison table."""
    lines = [
        "| Model | Event | Mode | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Flow Corr | Say-Do Gap | Say-Do Realized Err |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for m in metrics_list:
        cot_s = f"{m.cot_flow_corr_mean:+.3f}" if m.cot_flow_corr_mean is not None else "n/a"
        sd_s = f"{m.say_do_gap_mean_abs:.3f}" if m.say_do_gap_mean_abs is not None else "n/a"
        sdr_s = f"{m.say_do_realized_error:.3f}" if m.say_do_realized_error is not None else "n/a"
        lines.append(
            f"| `{m.model_name}` | `{m.event_id}` | {m.mode} | "
            f"${m.wti_rmse_usd:.2f} | ${m.crack_rmse_usd:.2f} | "
            f"{m.wti_weekly_dir_acc * 100:.1f}% | {'Yes' if m.wti_cum_dir_match else 'No'} | "
            f"{cot_s} | {sd_s} | {sdr_s} |"
        )
    return "\n".join(lines)


def compare_models_on_event(
    event: PolicyEvent,
    llm_client: LLMClient,
    *,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    realized_deltas_path: Path | str = DEFAULT_REALIZED_DELTAS_YAML,
    mode: RolloutMode = "named",
    horizon_weeks: int = 8,
    seed: int = 42,
    include_v2_baselines: bool = False,
    use_v2_emwm: bool = False,
    chronos_model_id: str = DEFAULT_CHRONOS_MODEL,
    chronos_backend: ChronosBackend = "auto",
    chronos_cache_path: Path | str | None = DEFAULT_CHRONOS_CACHE,
    chronos_cache_only: bool = False,
) -> tuple[dict[str, RolloutResult], list[EventMetrics]]:
    """Run EMWM, Direct LLM, ARX/GARCH (and optionally Chronos + RSSM) in one shared harness."""
    panel = pd.read_parquet(panel_path)
    actual_states = load_ground_truth_states(event, panel=panel, horizon_weeks=horizon_weeks)
    init_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date, panel_path=panel_path)
    realized_deltas = load_realized_champion_deltas(realized_deltas_path).get(event.event_id)

    rollout_kwargs: dict[str, object] = {
        "mode": mode,
        "horizon_weeks": horizon_weeks,
        "seed": seed,
        "initial_stocks_kbbl": init_stocks,
        "initial_cot_total_oi": init_oi,
    }
    if use_v2_emwm:
        rollout_kwargs["engine_params"] = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
        rollout_kwargs["traders_yaml"] = DEFAULT_TRADERS_V2_YAML
        rollout_kwargs["init_positions_from_cot"] = True
        rollout_kwargs["expand_v2_champions"] = True
        rollout_kwargs["macro_context"] = load_initial_macro_context_from_panel(
            event.announcement_date, panel_path=panel_path
        )

    res_emwm = run_rollout(
        event,
        init_state,
        llm_client,
        **rollout_kwargs,  # type: ignore[arg-type]
    )
    res_direct = run_direct_llm_baseline(
        event,
        llm_client,
        panel=panel,
        mode=mode,
        horizon_weeks=horizon_weeks,
        seed=seed,
    )
    res_arx = run_arx_garch_baseline(
        event,
        panel=panel,
        mode=mode,
        horizon_weeks=horizon_weeks,
        seed=seed,
    )

    results: dict[str, RolloutResult] = {
        "emwm": res_emwm,
        "direct_llm": res_direct,
        "arx_garch": res_arx,
    }

    if include_v2_baselines:
        results["chronos"] = run_chronos_baseline(
            event,
            panel=panel,
            mode=mode,
            horizon_weeks=horizon_weeks,
            model_id=chronos_model_id,
            backend=chronos_backend,
            seed=seed,
            cache_path=chronos_cache_path,
            cache_only=chronos_cache_only,
        )
        results["rssm"] = run_rssm_baseline(
            event,
            panel=panel,
            mode=mode,
            horizon_weeks=horizon_weeks,
            seed=seed,
        )

    metrics = [
        evaluate_rollout(res, actual_states, realized_champion_deltas=realized_deltas)
        for res in results.values()
    ]
    return results, metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(
        description="Evaluate EMWM, Direct LLM, ARX/GARCH (and v2 Chronos + RSSM) on an event."
    )
    parser.add_argument("--event-id", default="2023_09_ru_diesel_ban", help="Event ID from golden_events.yaml.")
    parser.add_argument("--mode", choices=("named", "anonymized"), default="named", help="Named or anonymized framing.")
    parser.add_argument("--model", default=None, help="Model alias from configs/models.yaml.")
    parser.add_argument("--backend", choices=("openai", "mock"), default=None, help="Override LLM backend.")
    parser.add_argument("--horizon", type=int, default=8, help="Evaluation horizon in weeks (default: 8).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--from-cache", action="store_true", help="Strict cache-only replay.")
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Use full v2 EMWM stack AND include all 5 model families (+ Chronos TSFM + Compact RSSM).",
    )
    parser.add_argument(
        "--include-v2-baselines",
        action="store_true",
        help="Include Chronos TSFM and Compact RSSM baselines (5 model families total).",
    )
    parser.add_argument(
        "--chronos-backend",
        choices=("auto", "chronos", "statistical_fallback"),
        default="auto",
        help="Chronos execution backend (default: auto).",
    )
    parser.add_argument("--max-workers", type=int, default=None, help="Override within-week LLM concurrency workers.")
    parser.add_argument("--cache-path", type=Path, default=None, help="Override SQLite cache path (defaults to model profile).")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save metrics JSON.")
    args = parser.parse_args()

    event = get_event_by_id(args.event_id)
    client_kwargs = {
        "model_alias": args.model,
        "config_path": DEFAULT_MODELS_YAML,
        "backend": args.backend,
        "cache_only": args.from_cache,
        "max_workers": args.max_workers,
    }
    if args.cache_path is not None:
        client_kwargs["cache_path"] = args.cache_path

    with LLMClient.from_config(**client_kwargs) as client:
        _, metrics = compare_models_on_event(
            event,
            client,
            mode=args.mode,
            horizon_weeks=args.horizon,
            seed=args.seed,
            include_v2_baselines=(args.v2 or args.include_v2_baselines),
            use_v2_emwm=args.v2,
            chronos_backend=args.chronos_backend,
            chronos_cache_only=args.from_cache,
        )
        print("\n" + format_metrics_table(metrics) + "\n")
        print(f"LLM Stats: {client.stats}")
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps([asdict(m) for m in metrics], indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    main()

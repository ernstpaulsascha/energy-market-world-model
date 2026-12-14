"""Coupled 8-week world-model rollout loop: PolicyEvent -> Layer 2A -> Layer 2B -> Layer 1.

Supports:
  - Both `--backend mock` (<1s offline test) and local Ollama models (`configs/models.yaml`).
  - Anti-leakage pre-event state lookup (`week_date <= event.announcement_date`) and
    strict dossier date filtering (`as_of_date < event.announcement_date`).
  - Ablation flags: `--no-dossiers` (ungrounded champions) and `--no-constraints`
    (disable Layer 1 physical/VaR bounds).
  - Structured JSONL weekly trace logging for audit and Day 4 diagnostics.

Usage:
  uv run python -m src.simulation.rollout --backend mock
  uv run python -m src.simulation.rollout --model qwen2.5-7b --event-id 2023_02_eu_ru_diesel_ban
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from datetime import date
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import pandas as pd
import yaml

from src.agents.champions import (
    DEFAULT_DOSSIERS_DIR,
    V2_EXTRA_CHAMPION_ACTORS,
    ChampionAgentPopulation,
    compute_export_redirect_mitigation,
    compute_incremental_champion_supply_delta_mbd,
    latest_spare_capacity_mbd,
    load_champion_dossiers,
    should_trigger_champions,
)
from src.agents.traders import (
    DEFAULT_TRADERS_V2_YAML,
    DEFAULT_TRADERS_YAML,
    TraderPopulation,
    infer_initial_trader_positions,
    load_trader_personas,
)
from src.engine.market_engine import (
    DEFAULT_ENGINE_V2_YAML,
    DEFAULT_ENGINE_YAML,
    EngineParams,
    ExplicitMarketEngine,
    SeasonalNorms,
)
from src.llm.cache import DEFAULT_CACHE_PATH
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import (
    COTNetPositions,
    ChampionAction,
    MarketState,
    PolicyEvent,
    RolloutMode,
    RolloutResult,
    TraderAction,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVENTS_YAML = PROJECT_ROOT / "data" / "events" / "golden_events.yaml"
DEFAULT_PANEL_PARQUET = PROJECT_ROOT / "data" / "processed" / "weekly_panel.parquet"


def load_golden_events(path: Path | str = DEFAULT_EVENTS_YAML) -> list[PolicyEvent]:
    """Load and validate PolicyEvent entries from data/events/golden_events.yaml."""
    events_path = Path(path)
    if not events_path.exists():
        raise FileNotFoundError(f"Events file not found: {events_path}")
    raw = yaml.safe_load(events_path.read_text(encoding="utf-8")) or {}
    items = raw.get("events", raw)
    return [PolicyEvent.model_validate(item) for item in items]


def get_event_by_id(event_id: str, path: Path | str = DEFAULT_EVENTS_YAML) -> PolicyEvent:
    events = load_golden_events(path)
    for ev in events:
        if ev.event_id == event_id:
            return ev
    raise KeyError(f"Event '{event_id}' not found in {path}. Available: {[e.event_id for e in events]}")


def load_initial_state_from_panel(
    announcement_date: date,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
) -> tuple[MarketState, float, float]:
    """Load the latest strictly pre-event MarketState (week_date <= announcement_date).

    Returns:
        (initial_state, initial_stocks_kbbl, initial_cot_total_oi)
    """
    df = pd.read_parquet(panel_path)
    pre = df[df["week_date"] <= pd.Timestamp(announcement_date)].sort_values("week_date")
    if pre.empty:
        raise ValueError(f"No panel observations found on or before {announcement_date} in {panel_path}.")
    row = pre.iloc[-1]
    state = MarketState(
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
    return state, float(row["distillate_stocks"]), float(row["cot_total_oi"])


def load_initial_macro_context_from_panel(
    announcement_date: date,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
) -> dict[str, float | None]:
    """Load strictly pre-event (week_date <= announcement_date) macro trend & curve slope features."""
    df = pd.read_parquet(panel_path)
    pre = df[df["week_date"] <= pd.Timestamp(announcement_date)].sort_values("week_date")
    if pre.empty:
        return {}
    row = pre.iloc[-1]
    context: dict[str, float | None] = {}
    for col in ("wti_4w_return", "wti_12w_return", "crack_4w_change", "wti_term_structure_1_4m"):
        if col in row.index and pd.notna(row[col]):
            val = float(row[col])
            context[col] = val if math.isfinite(val) else None
        else:
            context[col] = None
    return context


def run_rollout(
    event: PolicyEvent,
    initial_state: MarketState,
    llm_client: LLMClient,
    *,
    mode: RolloutMode = "named",
    horizon_weeks: int = 8,
    seed: int = 42,
    engine_params: EngineParams | None = None,
    seasonal_norms: SeasonalNorms | None = None,
    dossiers_dir: Path | str = DEFAULT_DOSSIERS_DIR,
    traders_yaml: Path | str | None = None,
    use_dossiers: bool = True,
    enforce_constraints: bool = True,
    use_seasonality: bool | None = None,
    initial_stocks_kbbl: float | None = None,
    initial_cot_total_oi: float | None = None,
    initial_trader_positions: dict[str, float] | None = None,
    init_positions_from_cot: bool = False,
    macro_context: Mapping[str, float | None] | None = None,
    champion_actors: Sequence[str] | None = None,
    expand_v2_champions: bool = False,
    shock_decay: float | None = None,
    champion_supply_scale: float | None = None,
    max_workers: int | None = None,
    log_path: Path | str | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> RolloutResult:
    """Execute a coupled multi-week world-model rollout (Layer 2A -> Layer 2B -> Layer 1)."""
    params = engine_params or (
        EngineParams.from_yaml(DEFAULT_ENGINE_YAML) if DEFAULT_ENGINE_YAML.exists() else EngineParams()
    )
    if use_seasonality is not None:
        params = params.model_copy(update={"use_seasonality": bool(use_seasonality)})
    eff_shock_decay = params.shock_decay if shock_decay is None else float(shock_decay)
    eff_champ_scale = params.champion_supply_scale if champion_supply_scale is None else float(champion_supply_scale)
    if traders_yaml is not None:
        resolved_traders_yaml: Path | str = traders_yaml
    elif llm_client.config.prompt_style == "v2" and DEFAULT_TRADERS_V2_YAML.exists():
        resolved_traders_yaml = DEFAULT_TRADERS_V2_YAML
    else:
        resolved_traders_yaml = DEFAULT_TRADERS_YAML
    personas = load_trader_personas(resolved_traders_yaml)
    # Anti-leakage: strictly exclude every dossier fact dated >= event.announcement_date
    dossiers = load_champion_dossiers(dossiers_dir, cutoff_date=event.announcement_date)

    eff_init_positions = initial_trader_positions
    if eff_init_positions is None and init_positions_from_cot:
        eff_init_positions = infer_initial_trader_positions(initial_state, personas=personas)

    engine = ExplicitMarketEngine(
        params=params,
        enforce_constraints=enforce_constraints,
        trader_personas=personas,
        initial_positions=eff_init_positions,
        seasonal_norms=seasonal_norms,
    )
    champions = ChampionAgentPopulation(
        llm_client, dossiers, use_dossiers=use_dossiers, max_workers=max_workers
    )
    traders = TraderPopulation(llm_client, personas, memory_window=4, max_workers=max_workers)

    resolved_actors: list[str] | None = None
    if champion_actors is not None:
        resolved_actors = list(champion_actors)
    elif expand_v2_champions:
        resolved_actors = list(event.affected_actors) + [
            a for a in V2_EXTRA_CHAMPION_ACTORS if a not in event.affected_actors and a in dossiers
        ]

    weekly_states: list[MarketState] = [initial_state]
    champion_actions_by_week: dict[int, list[ChampionAction]] = {}
    trader_actions_by_week: dict[int, list[TraderAction]] = {}

    current_state = initial_state
    current_stocks = (
        float(initial_stocks_kbbl)
        if initial_stocks_kbbl is not None
        else engine.stocks_from_z(initial_state.distillate_inv_z, week_date=initial_state.week_date)
    )
    initial_wti = initial_state.wti_price
    last_trigger_wti: float | None = None
    last_trigger_week: int | None = None
    active_champion_delta_mbd = 0.0
    active_redirect_mitigation = 0.0
    last_champion_signals: list[ChampionAction] = []
    last_var_clipped: list[str] = []

    log_file = None
    if log_path is not None:
        out_log = Path(log_path)
        out_log.parent.mkdir(parents=True, exist_ok=True)
        log_file = out_log.open("w", encoding="utf-8")

    use_v2_coupling = bool(expand_v2_champions or llm_client.config.prompt_style == "v2")
    primary_actor = event.affected_actors[0] if event.affected_actors else None

    try:
        for week_idx in range(horizon_weeks):
            # 1. Layer 2A: National Champions (triggered at t=0, t=4, or >10% WTI move)
            week_champ_actions: list[ChampionAction] = []
            if should_trigger_champions(
                week_idx,
                initial_wti,
                current_state.wti_price,
                last_trigger_wti=last_trigger_wti,
            ):
                week_champ_actions, champ_delta_mbd = champions.act(
                    event=event,
                    state=current_state,
                    week_idx=week_idx,
                    mode=mode,
                    seed=seed,
                    initial_wti=initial_wti,
                    actors=resolved_actors,
                )
                champion_actions_by_week[week_idx] = week_champ_actions
                if use_v2_coupling:
                    eff_delta_mbd = compute_incremental_champion_supply_delta_mbd(
                        week_champ_actions,
                        dossiers,
                        initial_supply_shock_mbd=event.initial_supply_shock_mbd,
                        primary_actor=primary_actor,
                    )
                    redirect_agg: Literal["max", "weighted"] = "weighted"
                else:
                    eff_delta_mbd = champ_delta_mbd
                    redirect_agg = "max"
                active_champion_delta_mbd = eff_delta_mbd * eff_champ_scale
                active_redirect_mitigation = compute_export_redirect_mitigation(
                    week_champ_actions,
                    max_mitigation=params.export_redirect_max_mitigation,
                    aggregation=redirect_agg,
                )
                last_champion_signals = week_champ_actions
                last_trigger_wti = current_state.wti_price
                last_trigger_week = week_idx

            # 2. Layer 2B: Heterogeneous CFTC COT Traders (see public signals only, not actual Do)
            positions_snapshot = {pid: entry.position for pid, entry in engine.trader_book.items()}
            week_trader_actions = traders.act(
                event=event,
                state=current_state,
                week_idx=week_idx,
                mode=mode,
                seed=seed,
                initial_wti=initial_wti,
                positions_by_persona=positions_snapshot,
                var_clipped_last_week=last_var_clipped,
                recent_champion_signals=week_champ_actions if week_champ_actions else last_champion_signals,
                macro_context=macro_context,
            )
            trader_actions_by_week[week_idx] = week_trader_actions

            # 3. Compute effective weekly supply impulse (policy shock mitigated by rerouting + champion delta)
            if week_idx < event.duration_weeks:
                raw_policy_mbd = event.initial_supply_shock_mbd * (eff_shock_decay ** week_idx)
                if raw_policy_mbd < 0.0:
                    # Trade-flow rerouting mitigates a fraction of negative export/embargo shocks
                    policy_impulse_mbd = raw_policy_mbd * (1.0 - active_redirect_mitigation)
                else:
                    policy_impulse_mbd = raw_policy_mbd
            else:
                policy_impulse_mbd = 0.0

            if last_trigger_week is not None:
                weeks_since_champ = week_idx - last_trigger_week
                champ_impulse_mbd = active_champion_delta_mbd * (eff_shock_decay ** weeks_since_champ)
            else:
                champ_impulse_mbd = 0.0

            net_supply_shock_mbd = policy_impulse_mbd + champ_impulse_mbd

            # 4. Layer 1: Explicit Market Clearing & Accounting Engine
            next_state, diag = engine.step(
                current_state,
                net_supply_shock_mbd=net_supply_shock_mbd,
                trader_actions=week_trader_actions,
                stocks_kbbl=current_stocks,
                cot_total_oi=initial_cot_total_oi,
            )
            weekly_states.append(next_state)

            if log_file is not None or on_step is not None:
                champ_payload = []
                for a in week_champ_actions:
                    spare_mbd = latest_spare_capacity_mbd(dossiers.get(a.actor))
                    d = a.model_dump(mode="json")
                    d["spare_capacity_mbd"] = round(spare_mbd, 3)
                    d["actual_supply_delta_mbd"] = round(a.actual_supply_delta_pct_spare * spare_mbd, 4)
                    champ_payload.append(d)

                record: dict[str, Any] = {
                    "event_id": event.event_id,
                    "mode": mode,
                    "model_name": llm_client.cache_model_key,
                    "seed": seed,
                    "week_idx": week_idx,
                    "use_dossiers": use_dossiers,
                    "enforce_constraints": enforce_constraints,
                    "net_supply_shock_mbd": round(net_supply_shock_mbd, 4),
                    "policy_impulse_mbd": round(policy_impulse_mbd, 4),
                    "champion_impulse_mbd": round(champ_impulse_mbd, 4),
                    "active_redirect_mitigation": round(active_redirect_mitigation, 4),
                    "state_t": current_state.model_dump(mode="json"),
                    "state_next": next_state.model_dump(mode="json"),
                    "champion_actions": champ_payload,
                    "trader_actions": [a.model_dump(mode="json") for a in week_trader_actions],
                    "trader_positions_prev": {k: round(float(v), 4) for k, v in positions_snapshot.items()},
                    "trader_positions_next": {
                        pid: round(float(entry.position), 4) for pid, entry in engine.trader_book.items()
                    },
                    "diagnostics": asdict(diag),
                    "llm_stats": {
                        "api_calls": llm_client.stats.api_calls,
                        "cache_hits": llm_client.stats.cache_hits,
                        "cache_misses": llm_client.stats.cache_misses,
                    },
                }
                if log_file is not None:
                    log_file.write(json.dumps(record) + "\n")
                    log_file.flush()
                if on_step is not None:
                    on_step(record)

            champ_tag = f" | champions={len(week_champ_actions)}" if week_champ_actions else ""
            logger.info(
                "[%s] Week %d/%d (%s): WTI=$%.2f | Crack=$%.2f | InvZ=%+.2f | Vol=%.2f%s | calls=%d hits=%d",
                event.event_id,
                week_idx + 1,
                horizon_weeks,
                next_state.week_date,
                next_state.wti_price,
                next_state.crack_spread,
                next_state.distillate_inv_z,
                next_state.realized_vol,
                champ_tag,
                llm_client.stats.api_calls,
                llm_client.stats.cache_hits,
            )

            current_state = next_state
            current_stocks = diag.next_stocks_kbbl
            last_var_clipped = list(diag.var_clipped_personas)
    finally:
        if log_file is not None:
            log_file.close()

    return RolloutResult(
        event_id=event.event_id,
        mode=mode,
        model_name=llm_client.cache_model_key,
        seed=seed,
        weekly_states=weekly_states,
        champion_actions=champion_actions_by_week,
        trader_actions=trader_actions_by_week,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Run an 8-week Energy Market World Model rollout.")
    parser.add_argument("--event-id", default="2023_02_eu_ru_diesel_ban", help="Event ID from golden_events.yaml.")
    parser.add_argument("--mode", choices=("named", "anonymized"), default="named", help="Named or anonymized framing.")
    parser.add_argument("--model", default=None, help="Model alias from configs/models.yaml.")
    parser.add_argument("--backend", choices=("openai", "mock"), default=None, help="Override LLM backend.")
    parser.add_argument("--horizon", type=int, default=8, help="Number of weekly steps to simulate (default: 8).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--from-cache", action="store_true", help="Strict cache-only replay.")
    parser.add_argument("--no-dossiers", action="store_true", help="Ablation: disable champion dossiers.")
    parser.add_argument("--no-constraints", action="store_true", help="Ablation: disable Layer 1 physical/VaR bounds.")
    parser.add_argument("--no-seasonality", action="store_true", help="Ablation: disable Layer 1 v2 52-week seasonal norms.")
    parser.add_argument("--v2", action="store_true", help="Use Layer 1 v2 (engine_v2.yaml), COT-initialized books, macro cues, and v2 model default.")
    parser.add_argument("--init-cot-positions", action="store_true", help="Initialize Layer 2B trader positions from pre-event CFTC COT z-scores.")
    parser.add_argument("--engine-config", type=Path, default=None, help="Path to Layer 1 engine YAML (e.g., configs/engine_v2.yaml).")
    parser.add_argument("--max-workers", type=int, default=None, help="Override within-week LLM concurrency workers.")
    parser.add_argument("--cache-path", type=Path, default=None, help="Override SQLite cache path (defaults to model profile).")
    parser.add_argument("--log-jsonl", type=Path, default=None, help="Optional JSONL trace output path.")
    args = parser.parse_args()

    event = get_event_by_id(args.event_id)
    initial_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date)
    macro_ctx = load_initial_macro_context_from_panel(event.announcement_date) if args.v2 else None

    if args.engine_config is not None:
        engine_params = EngineParams.from_yaml(args.engine_config)
    elif args.v2 and DEFAULT_ENGINE_V2_YAML.exists():
        engine_params = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
    else:
        engine_params = None

    effective_model = args.model
    if effective_model is None and args.v2 and args.backend != "mock":
        effective_model = "qwen2.5-7b-v2"

    client_kwargs: dict[str, Any] = {
        "model_alias": effective_model,
        "config_path": DEFAULT_MODELS_YAML,
        "backend": args.backend,
        "cache_only": args.from_cache,
        "max_workers": args.max_workers,
    }
    if args.cache_path is not None:
        client_kwargs["cache_path"] = args.cache_path

    t0 = time.perf_counter()
    with LLMClient.from_config(**client_kwargs) as client:
        result = run_rollout(
            event,
            initial_state,
            client,
            mode=args.mode,
            horizon_weeks=args.horizon,
            seed=args.seed,
            engine_params=engine_params,
            use_dossiers=not args.no_dossiers,
            enforce_constraints=not args.no_constraints,
            use_seasonality=(False if args.no_seasonality else None),
            initial_stocks_kbbl=init_stocks,
            initial_cot_total_oi=init_oi,
            init_positions_from_cot=bool(args.v2 or args.init_cot_positions),
            macro_context=macro_ctx,
            expand_v2_champions=bool(args.v2),
            max_workers=args.max_workers,
            log_path=args.log_jsonl,
        )
        elapsed_s = time.perf_counter() - t0
        print(
            f"Rollout complete: event={result.event_id}, mode={result.mode}, "
            f"model={result.model_name}, seed={result.seed}, states={len(result.weekly_states)}, "
            f"workers={client.config.max_workers}, elapsed={elapsed_s:.2f}s"
        )
        print(f"Champion trigger weeks: {sorted(result.champion_actions.keys())}")
        print(f"LLM stats: {client.stats}")
        for idx, st in enumerate(result.weekly_states):
            print(
                f"  t={idx} ({st.week_date}): WTI=${st.wti_price:6.2f} | "
                f"ULSD=${st.ulsd_price:6.2f} | Crack=${st.crack_spread:5.2f} | "
                f"InvZ={st.distillate_inv_z:+.2f} | Util={st.refinery_util:4.1f}% | Vol={st.realized_vol:.2f}"
            )


if __name__ == "__main__":
    main()

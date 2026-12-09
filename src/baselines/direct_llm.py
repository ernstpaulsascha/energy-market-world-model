"""Single-prompt Direct End-to-End LLM Forecaster baseline.

Prompts a single LLM with recent observable weekly history + the PolicyEvent
description (no Layer 2A champions, no Layer 2B COT traders, no Layer 1 explicit
clearing or VaR constraints) and asks it to directly output an 8-week trajectory
of weekly WTI % returns, diesel crack-spread changes, and inventory z-score shifts.

Outputs the exact same frozen `RolloutResult` contract as the Energy Market World Model (EMWM)
and ARX/GARCH baseline for apples-to-apples evaluation.

Usage:
  uv run python -m src.baselines.direct_llm --backend mock --event-id 2023_09_ru_diesel_ban
  uv run python -m src.baselines.direct_llm --model qwen2.5-7b --event-id 2023_09_ru_diesel_ban
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import random
from datetime import timedelta
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.llm.cache import DEFAULT_CACHE_PATH
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutMode, RolloutResult
from src.simulation.rollout import DEFAULT_PANEL_PARQUET, get_event_by_id

logger = logging.getLogger(__name__)

WEEKS_PER_YEAR = 52.0


class DirectLLMForecast(BaseModel):
    """Structured JSON output contract for the single-prompt Direct LLM baseline."""

    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(..., min_length=1, description="Brief 1-2 sentence forecast rationale.")
    weekly_wti_returns_pct: list[float] = Field(
        ...,
        min_length=1,
        max_length=16,
        description="Predicted weekly WTI percentage returns (e.g., 2.5 means +2.5% week-over-week).",
    )
    weekly_crack_changes: list[float] = Field(
        ...,
        min_length=1,
        max_length=16,
        description="Predicted weekly ULSD crack-spread change ($/bbl in named mode; index points in anonymized mode).",
    )
    weekly_inv_z_changes: list[float] = Field(
        ...,
        min_length=1,
        max_length=16,
        description="Predicted weekly change in US distillate inventory z-score.",
    )


def _pad_or_truncate(values: list[float], horizon: int, clamp: float) -> list[float]:
    cleaned = [max(-clamp, min(clamp, float(v))) for v in values[:horizon]]
    while len(cleaned) < horizon:
        cleaned.append(0.0)
    return cleaned


def _build_direct_prompts(
    event: PolicyEvent,
    recent_history: pd.DataFrame,
    *,
    mode: RolloutMode,
    horizon_weeks: int,
) -> tuple[str, str]:
    r0 = recent_history.iloc[-1]
    initial_wti = float(r0["wti_price"])
    scale = 1.0 if mode == "named" else (100.0 / max(initial_wti, 1e-6))

    hist_lines: list[str] = []
    n_hist = len(recent_history)
    for idx, (_, row) in enumerate(recent_history.iterrows()):
        t_label = str(pd.Timestamp(row["week_date"]).date()) if mode == "named" else f"t-{n_hist - 1 - idx}"
        hist_lines.append(
            f"  - {t_label}: WTI={float(row['wti_price']) * scale:.2f}, "
            f"Crack={float(row['crack_spread']) * scale:.2f}, "
            f"InvZ={float(row['distillate_inv_z']):+.2f}, "
            f"Util={float(row['refinery_util']):.1f}%, Vol={float(row['realized_vol']):.2f}"
        )

    unit_note = "$/bbl" if mode == "named" else "index points (where t=0 crude = 100.0)"
    system_prompt = (
        "You are an energy market analyst forecasting weekly WTI crude oil returns, "
        "diesel crack-spread changes, and US distillate inventory z-score changes directly "
        f"for the next {horizon_weeks} weeks following a policy shock.\n"
        f"Provide EXACTLY {horizon_weeks} numbers in each list (`weekly_wti_returns_pct`, "
        f"`weekly_crack_changes` in {unit_note}, and `weekly_inv_z_changes`). "
        "Keep `rationale` concise (1-2 sentences)."
    )

    user_prompt = (
        f"Recent {n_hist}-Week Market History:\n"
        + "\n".join(hist_lines)
        + "\n\n"
        f"Policy Event (framing={event.framing}, initial_shock={event.initial_supply_shock_mbd:+.2f} mb/d, "
        f"expected_duration={event.duration_weeks} weeks):\n"
        f"{event.description_for_mode(mode)}\n\n"
        f"Forecast the next {horizon_weeks} weeks (t=1..{horizon_weeks}) in strict JSON."
    )
    return system_prompt, user_prompt


def _make_mock_direct_payload(event: PolicyEvent, *, horizon_weeks: int, seed: int) -> dict:
    digest = hashlib.sha256(f"direct:{event.event_id}:{seed}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    direction = -1.0 if event.initial_supply_shock_mbd > 0 else 1.0
    mag = min(3.0, abs(event.initial_supply_shock_mbd))
    rets = [round(direction * mag * (0.6 ** t) * 1.4 + rng.uniform(-0.8, 0.8), 2) for t in range(horizon_weeks)]
    crks = [round(direction * mag * (0.6 ** t) * 1.2 + rng.uniform(-0.5, 0.5), 2) for t in range(horizon_weeks)]
    invs = [round(-direction * 0.08 * (0.7 ** t) + rng.uniform(-0.05, 0.05), 3) for t in range(horizon_weeks)]
    return {
        "rationale": f"[mock direct] Single-prompt forecast reacting to {event.initial_supply_shock_mbd:+.2f} mb/d shock.",
        "weekly_wti_returns_pct": rets,
        "weekly_crack_changes": crks,
        "weekly_inv_z_changes": invs,
    }


def run_direct_llm_baseline(
    event: PolicyEvent,
    llm_client: LLMClient,
    panel: pd.DataFrame | None = None,
    *,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    mode: RolloutMode = "named",
    horizon_weeks: int = 8,
    history_weeks: int = 8,
    seed: int = 42,
) -> RolloutResult:
    """Run the single-prompt Direct End-to-End LLM baseline and return a RolloutResult."""
    df = panel.copy() if panel is not None else pd.read_parquet(panel_path)
    df = df.sort_values("week_date").reset_index(drop=True)
    pre = df[df["week_date"] <= pd.Timestamp(event.announcement_date)].reset_index(drop=True)
    if pre.empty:
        raise ValueError(f"No pre-event rows before {event.announcement_date}.")

    recent = pre.iloc[-history_weeks:].copy()
    r0 = recent.iloc[-1]
    initial_wti = float(r0["wti_price"])
    inv_scale = 1.0 if mode == "named" else (initial_wti / 100.0)

    sys_prompt, usr_prompt = _build_direct_prompts(
        event, recent, mode=mode, horizon_weeks=horizon_weeks
    )
    mock_payload = _make_mock_direct_payload(event, horizon_weeks=horizon_weeks, seed=seed)

    forecast = llm_client.complete_structured(
        sys_prompt,
        usr_prompt,
        DirectLLMForecast,
        seed=seed,
        max_tokens=max(llm_client.config.max_tokens, 250),
        mock_context={"mock_payload": mock_payload},
    )

    wti_rets_pct = _pad_or_truncate(forecast.weekly_wti_returns_pct, horizon_weeks, clamp=25.0)
    crack_chgs = _pad_or_truncate(forecast.weekly_crack_changes, horizon_weeks, clamp=25.0)
    inv_z_chgs = _pad_or_truncate(forecast.weekly_inv_z_changes, horizon_weeks, clamp=1.5)

    init_state = MarketState(
        week_date=pd.Timestamp(r0["week_date"]).date(),
        wti_price=initial_wti,
        ulsd_price=float(r0["ulsd_price"]),
        crack_spread=float(r0["crack_spread"]),
        distillate_inv_z=float(r0["distillate_inv_z"]),
        refinery_util=float(r0["refinery_util"]),
        realized_vol=float(r0["realized_vol"]),
        cot_net_by_group=COTNetPositions(
            producer=float(r0["cot_producer_net"]),
            swap_dealer=float(r0["cot_swap_dealer_net"]),
            managed_money=float(r0["cot_managed_money_net"]),
        ),
    )

    states: list[MarketState] = [init_state]
    curr = init_state
    ewma_lambda = 0.94

    for t in range(horizon_weeks):
        ret_frac = wti_rets_pct[t] / 100.0
        log_ret = math.log(max(0.25, 1.0 + ret_frac))
        next_wti = curr.wti_price * math.exp(log_ret)
        crack_delta_usd = crack_chgs[t] * inv_scale
        next_crack = max(1.0, curr.crack_spread + crack_delta_usd)
        next_ulsd = next_wti + next_crack
        next_inv_z = max(-5.0, min(5.0, curr.distillate_inv_z + inv_z_chgs[t]))

        prev_wvar = (curr.realized_vol ** 2) / WEEKS_PER_YEAR
        next_wvar = ewma_lambda * prev_wvar + (1.0 - ewma_lambda) * (log_ret ** 2)
        next_vol = math.sqrt(max(0.0, next_wvar * WEEKS_PER_YEAR))

        next_state = MarketState(
            week_date=curr.week_date + timedelta(days=7),
            wti_price=round(next_wti, 4),
            ulsd_price=round(next_ulsd, 4),
            crack_spread=round(next_ulsd - next_wti, 4),
            distillate_inv_z=round(next_inv_z, 4),
            refinery_util=curr.refinery_util,
            realized_vol=round(next_vol, 5),
            # Direct LLM has no trader agents, so COT positions remain flat
            cot_net_by_group=curr.cot_net_by_group.model_copy(),
        )
        states.append(next_state)
        curr = next_state

    return RolloutResult(
        event_id=event.event_id,
        mode=mode,
        model_name=f"direct_llm:{llm_client.cache_model_key}",
        seed=seed,
        weekly_states=states,
        champion_actions={},
        trader_actions={},
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Run Direct End-to-End LLM forecaster baseline.")
    parser.add_argument("--event-id", default="2023_09_ru_diesel_ban", help="Event ID from golden_events.yaml.")
    parser.add_argument("--mode", choices=("named", "anonymized"), default="named", help="Named or anonymized framing.")
    parser.add_argument("--model", default=None, help="Model alias from configs/models.yaml.")
    parser.add_argument("--backend", choices=("openai", "mock"), default=None, help="Override LLM backend.")
    parser.add_argument("--horizon", type=int, default=8, help="Forecast horizon in weeks.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--from-cache", action="store_true", help="Strict cache-only replay.")
    parser.add_argument("--cache-path", type=Path, default=None, help="Override SQLite cache path (defaults to model profile).")
    args = parser.parse_args()

    event = get_event_by_id(args.event_id)
    client_kwargs = {
        "model_alias": args.model,
        "config_path": DEFAULT_MODELS_YAML,
        "backend": args.backend,
        "cache_only": args.from_cache,
    }
    if args.cache_path is not None:
        client_kwargs["cache_path"] = args.cache_path

    with LLMClient.from_config(**client_kwargs) as client:
        res = run_direct_llm_baseline(
            event, client, mode=args.mode, horizon_weeks=args.horizon, seed=args.seed
        )
        print(f"Direct LLM forecast ({res.model_name}, mode={res.mode}) for {event.event_id}:")
        for i, st in enumerate(res.weekly_states):
            print(
                f"  t={i} ({st.week_date}): WTI=${st.wti_price:6.2f} | "
                f"Crack=${st.crack_spread:5.2f} | InvZ={st.distillate_inv_z:+.2f} | Vol={st.realized_vol:.2f}"
            )


if __name__ == "__main__":
    main()

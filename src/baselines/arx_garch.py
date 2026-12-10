"""Classical action-conditioned ARX + GARCH(1,1)/EWMA baseline.

Trained strictly on pre-event history (`week_date < event.announcement_date`)
from data/processed/weekly_panel.parquet, then rolled forward for H=8 weeks
to produce a forecast in the frozen `RolloutResult` schema.

Usage:
  uv run python -m src.baselines.arx_garch --event-id 2023_09_ru_diesel_ban
"""

from __future__ import annotations

import argparse
import logging
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutMode, RolloutResult
from src.simulation.rollout import DEFAULT_PANEL_PARQUET, get_event_by_id

logger = logging.getLogger(__name__)

WEEKS_PER_YEAR = 52.0


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[float, np.ndarray]:
    std = X.std(axis=0)
    std[std == 0] = 1.0
    reg = Ridge(alpha=alpha * len(X), fit_intercept=True)
    reg.fit(X / std, y)
    return float(reg.intercept_), (reg.coef_ / std)


def run_arx_garch_baseline(
    event: PolicyEvent,
    panel: pd.DataFrame | None = None,
    *,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    mode: RolloutMode = "named",
    horizon_weeks: int = 8,
    seed: int = 42,
    train_end: str | None = None,
    ridge_alpha: float = 0.15,
    shock_wti_beta: float = 0.015,
    shock_crack_beta: float = 1.25,
    shock_decay: float = 0.45,
) -> RolloutResult:
    """Fit a pre-event ARX + GARCH(1,1) model strictly on history <= announcement_date and forecast H weeks.

    When `train_end` is specified (e.g., '2021-12-31'), ARX/GARCH parameters are fitted strictly
    on `week_date <= min(train_end, announcement_date)` for an apples-to-apples frozen-window
    comparison against Layer 1 and the 2010-2021 Neural Latent-State baseline, while still
    initializing state/lags from the latest pre-event row `<= announcement_date`.
    """
    df = panel.copy() if panel is not None else pd.read_parquet(panel_path)
    df = df.sort_values("week_date").reset_index(drop=True)

    # Strict anti-leakage filter: initial state uses ONLY data available <= announcement_date
    hist = df[df["week_date"] <= pd.Timestamp(event.announcement_date)].copy().reset_index(drop=True)
    if len(hist) < 52:
        raise ValueError(f"Insufficient pre-event history ({len(hist)} rows) before {event.announcement_date}.")

    # Build lagged features strictly within pre-event history
    hist["d_inv_z"] = hist["distillate_inv_z"].diff()
    hist["d_util"] = hist["refinery_util"].diff()
    hist["f_prod"] = hist["delta_cot_producer_net"] / hist["cot_total_oi"]
    hist["f_swap"] = hist["delta_cot_swap_dealer_net"] / hist["cot_total_oi"]
    hist["f_mm"] = hist["delta_cot_managed_money_net"] / hist["cot_total_oi"]

    if train_end is not None:
        eff_fit_end = min(pd.Timestamp(train_end), pd.Timestamp(event.announcement_date))
        train_slice = hist[hist["week_date"] <= eff_fit_end].copy()
        if len(train_slice) < 52:
            train_slice = hist.copy()
    else:
        train_slice = hist.copy()

    ref_crack = float(train_slice["crack_spread"].median())
    ref_util = float(train_slice["refinery_util"].mean())
    ref_oi = float(hist["cot_total_oi"].iloc[-1])

    hist["lag1_ret"] = hist["wti_log_return"].shift(1)
    hist["lag2_ret"] = hist["wti_log_return"].shift(2)
    hist["lag1_crk_chg"] = hist["crack_change"].shift(1)
    hist["lag1_crk_gap"] = ref_crack - hist["crack_spread"].shift(1)
    hist["lag1_inv_z"] = hist["distillate_inv_z"].shift(1)
    hist["lag1_d_inv_z"] = hist["d_inv_z"].shift(1)
    hist["lag1_util_gap"] = ref_util - hist["refinery_util"].shift(1)
    hist["lag1_f_prod"] = hist["f_prod"].shift(1)
    hist["lag1_f_swap"] = hist["f_swap"].shift(1)
    hist["lag1_f_mm"] = hist["f_mm"].shift(1)

    req = [
        "wti_log_return",
        "crack_change",
        "d_inv_z",
        "d_util",
        "f_prod",
        "f_swap",
        "f_mm",
        "lag1_ret",
        "lag2_ret",
        "lag1_crk_chg",
        "lag1_crk_gap",
        "lag1_inv_z",
        "lag1_d_inv_z",
        "lag1_util_gap",
        "lag1_f_prod",
        "lag1_f_swap",
        "lag1_f_mm",
    ]
    if train_end is not None:
        eff_fit_end = min(pd.Timestamp(train_end), pd.Timestamp(event.announcement_date))
        fit_source = hist[hist["week_date"] <= eff_fit_end]
        if len(fit_source.dropna(subset=req)) < 52:
            fit_source = hist
    else:
        fit_source = hist
    fit_df = fit_source.dropna(subset=req).copy()
    # Exclude extreme April 2020 crash outliers so linear ARX remains numerically well-conditioned
    fit_df = fit_df[(fit_df["wti_log_return"].abs() < 0.25) & (fit_df["crack_change"].abs() < 15.0)]

    # Fit compact ARX equations on pre-event history
    b0_ret, w_ret = _fit_ridge(
        fit_df[["lag1_ret", "lag2_ret", "lag1_inv_z", "lag1_crk_gap", "lag1_f_mm"]].to_numpy(),
        fit_df["wti_log_return"].to_numpy(),
        alpha=ridge_alpha,
    )
    b0_crk, w_crk = _fit_ridge(
        fit_df[["lag1_crk_chg", "lag1_crk_gap", "lag1_inv_z", "lag1_ret"]].to_numpy(),
        fit_df["crack_change"].to_numpy(),
        alpha=ridge_alpha,
    )
    b0_inv, w_inv = _fit_ridge(
        fit_df[["lag1_inv_z", "lag1_d_inv_z", "lag1_util_gap"]].to_numpy(),
        fit_df["d_inv_z"].to_numpy(),
        alpha=ridge_alpha,
    )
    b0_util, w_util = _fit_ridge(
        fit_df[["lag1_util_gap", "lag1_crk_gap"]].to_numpy(),
        fit_df["d_util"].to_numpy(),
        alpha=ridge_alpha,
    )
    b0_fp, w_fp = _fit_ridge(
        fit_df[["lag1_f_prod", "lag1_ret"]].to_numpy(),
        fit_df["f_prod"].to_numpy(),
        alpha=ridge_alpha,
    )
    b0_fs, w_fs = _fit_ridge(
        fit_df[["lag1_f_swap", "lag1_ret"]].to_numpy(),
        fit_df["f_swap"].to_numpy(),
        alpha=ridge_alpha,
    )
    b0_fm, w_fm = _fit_ridge(
        fit_df[["lag1_f_mm", "lag1_ret"]].to_numpy(),
        fit_df["f_mm"].to_numpy(),
        alpha=ridge_alpha,
    )

    # GARCH(1,1) parameters anchored to pre-event unconditional weekly variance
    uncond_weekly_var = float(fit_df["wti_log_return"].var())
    garch_alpha = 0.06
    garch_beta = 0.90
    garch_omega = max(1e-8, (1.0 - garch_alpha - garch_beta) * uncond_weekly_var)

    # Initialize state from latest pre-event row
    r0 = hist.iloc[-1]
    init_state = MarketState(
        week_date=pd.Timestamp(r0["week_date"]).date(),
        wti_price=float(r0["wti_price"]),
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
    lag1_ret = float(r0["wti_log_return"])
    lag2_ret = float(hist.iloc[-2]["wti_log_return"])
    lag1_crk_chg = float(r0["crack_change"])
    lag1_d_inv_z = float(r0["d_inv_z"]) if pd.notna(r0["d_inv_z"]) else 0.0
    lag1_fp = float(r0["f_prod"]) if pd.notna(r0["f_prod"]) else 0.0
    lag1_fs = float(r0["f_swap"]) if pd.notna(r0["f_swap"]) else 0.0
    lag1_fm = float(r0["f_mm"]) if pd.notna(r0["f_mm"]) else 0.0

    curr = init_state
    curr_weekly_var = (curr.realized_vol ** 2) / WEEKS_PER_YEAR

    for t in range(horizon_weeks):
        crk_gap = ref_crack - curr.crack_spread
        util_gap = ref_util - curr.refinery_util
        shortage_mbd = (-event.initial_supply_shock_mbd * (shock_decay ** t)) if t < event.duration_weeks else 0.0

        pred_ret = float(
            b0_ret
            + np.dot(w_ret, [lag1_ret, lag2_ret, curr.distillate_inv_z, crk_gap, lag1_fm])
            + shock_wti_beta * shortage_mbd
        )
        pred_ret = max(-0.25, min(0.25, pred_ret))

        pred_crk_chg = float(
            b0_crk
            + np.dot(w_crk, [lag1_crk_chg, crk_gap, curr.distillate_inv_z, lag1_ret])
            + shock_crack_beta * shortage_mbd
        )
        pred_d_inv_z = float(b0_inv + np.dot(w_inv, [curr.distillate_inv_z, lag1_d_inv_z, util_gap]))
        pred_d_util = float(b0_util + np.dot(w_util, [util_gap, crk_gap]))

        pred_fp = float(b0_fp + np.dot(w_fp, [lag1_fp, lag1_ret]))
        pred_fs = float(b0_fs + np.dot(w_fs, [lag1_fs, lag1_ret]))
        pred_fm = float(b0_fm + np.dot(w_fm, [lag1_fm, lag1_ret]))

        next_wti = curr.wti_price * math.exp(pred_ret)
        next_crack = max(2.0, min(150.0, curr.crack_spread + pred_crk_chg))
        next_ulsd = next_wti + next_crack
        next_inv_z = max(-4.0, min(4.0, curr.distillate_inv_z + pred_d_inv_z))
        next_util = max(55.0, min(98.5, curr.refinery_util + max(-2.0, min(2.0, pred_d_util))))

        curr_weekly_var = garch_omega + garch_alpha * (pred_ret ** 2) + garch_beta * curr_weekly_var
        next_vol = math.sqrt(max(0.0, curr_weekly_var * WEEKS_PER_YEAR))

        next_cot = COTNetPositions(
            producer=curr.cot_net_by_group.producer + pred_fp * ref_oi,
            swap_dealer=curr.cot_net_by_group.swap_dealer + pred_fs * ref_oi,
            managed_money=curr.cot_net_by_group.managed_money + pred_fm * ref_oi,
        )

        next_state = MarketState(
            week_date=curr.week_date + timedelta(days=7),
            wti_price=round(next_wti, 4),
            ulsd_price=round(next_ulsd, 4),
            crack_spread=round(next_ulsd - next_wti, 4),
            distillate_inv_z=round(next_inv_z, 4),
            refinery_util=round(next_util, 3),
            realized_vol=round(next_vol, 5),
            cot_net_by_group=next_cot,
        )
        states.append(next_state)

        lag2_ret = lag1_ret
        lag1_ret = pred_ret
        lag1_crk_chg = next_state.crack_spread - curr.crack_spread
        lag1_d_inv_z = next_state.distillate_inv_z - curr.distillate_inv_z
        lag1_fp, lag1_fs, lag1_fm = pred_fp, pred_fs, pred_fm
        curr = next_state

    return RolloutResult(
        event_id=event.event_id,
        mode=mode,
        model_name="arx_garch" if train_end is None else f"arx_garch_frozen_{train_end[:4]}",
        seed=seed,
        weekly_states=states,
        champion_actions={},
        trader_actions={},
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run classical ARX + GARCH(1,1) baseline.")
    parser.add_argument("--event-id", default="2023_09_ru_diesel_ban", help="Event ID from golden_events.yaml.")
    parser.add_argument("--horizon", type=int, default=8, help="Forecast horizon in weeks.")
    args = parser.parse_args()

    event = get_event_by_id(args.event_id)
    res = run_arx_garch_baseline(event, horizon_weeks=args.horizon)
    print(f"ARX/GARCH forecast for {event.event_id}:")
    for i, st in enumerate(res.weekly_states):
        print(
            f"  t={i} ({st.week_date}): WTI=${st.wti_price:6.2f} | "
            f"Crack=${st.crack_spread:5.2f} | InvZ={st.distillate_inv_z:+.2f} | Vol={st.realized_vol:.2f}"
        )


if __name__ == "__main__":
    main()

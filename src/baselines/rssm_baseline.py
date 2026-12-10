"""Day 13: Compact Action-Conditioned Neural Latent-State (ESN-MLP / Deterministic RSSM) Baseline.

Implements a lightweight deterministic recurrent latent-state transition model
(PCA-initialized orthogonal recurrent encoder h_t + regularized 2-layer tanh MLP
action-conditioned transition network) trained STRICTLY on 2010-2021 weekly market
transitions (`week_date <= 2021-12-31`, zero 2022-2026 leakage).

Physical unit alignment: global supply shocks (mb/d) are mapped into US distillate
flow units (`global_to_us_distillate_share = 0.25`) to match the 2010-2021 US
distillate inventory-flow action proxy without out-of-distribution extrapolation.

Purpose: Tests EMWM's explicit physical conservation + grounded LLM agents against
a black-box learned neural latent-state model trained on the exact same 2010-2021
window, returning the identical frozen `RolloutResult` contract.

Usage:
  uv run python -m src.baselines.rssm_baseline --event-id 2023_09_ru_diesel_ban
"""

from __future__ import annotations

import argparse
import logging
import math
import warnings
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutMode, RolloutResult
from src.simulation.rollout import DEFAULT_PANEL_PARQUET, get_event_by_id

logger = logging.getLogger(__name__)

TRAIN_END_DATE = "2021-12-31"
WEEKS_PER_YEAR = 52.0
LATENT_DIM = 6
LATENT_DECAY = 0.65
GLOBAL_TO_US_DISTILLATE_SHARE = 0.25

_MODEL_CACHE: dict[tuple[str, int, int, float], CompactRSSM] = {}


@dataclass
class CompactRSSM:
    """Trained action-conditioned recurrent latent-state transition model (2010-2021 only)."""

    train_end: str
    seed: int
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray
    action_scale: float
    w_enc: np.ndarray
    transition_mlp: MLPRegressor

    def encode_step(self, x_norm: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        """Update recurrent latent state h_t in R^LATENT_DIM strictly causally."""
        return LATENT_DECAY * h_prev + (1.0 - LATENT_DECAY) * np.tanh(self.w_enc @ x_norm)

    def predict_next_deltas(
        self,
        x_raw: np.ndarray,
        h_prev: np.ndarray,
        action_mbd: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance latent state and predict next-week state deltas."""
        x_norm = (x_raw - self.x_mean) / self.x_std
        x_norm = np.clip(x_norm, -5.0, 5.0)
        h_curr = self.encode_step(x_norm, h_prev)
        # Convert global mb/d shock to US distillate flow units matching 2010-2021 training proxy
        us_action_mbd = float(action_mbd) * GLOBAL_TO_US_DISTILLATE_SHARE
        act_norm = float(np.clip(us_action_mbd / self.action_scale, -2.5, 2.5))
        feat = np.concatenate([x_norm, h_curr, np.array([act_norm], dtype=float)]).reshape(1, -1)
        y_norm = self.transition_mlp.predict(feat)[0]
        y_raw = y_norm * self.y_std + self.y_mean
        return y_raw, h_curr


def _build_obs_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract 9 observable state features per row (strictly backward-looking)."""
    iso_wk = df["week_date"].dt.isocalendar().week.astype(int).clip(upper=52).to_numpy(dtype=float)
    angle = 2.0 * np.pi * iso_wk / WEEKS_PER_YEAR
    wti_ret = df["wti_log_return"].fillna(0.0).to_numpy(dtype=float)
    wti_4w = (
        df["wti_4w_return"].fillna(0.0).to_numpy(dtype=float)
        if "wti_4w_return" in df.columns
        else np.zeros(len(df), dtype=float)
    )
    crack_log = np.log(df["crack_spread"].clip(lower=1.0).to_numpy(dtype=float))
    inv_z = df["distillate_inv_z"].to_numpy(dtype=float)
    util = df["refinery_util"].to_numpy(dtype=float)
    vol = df["realized_vol"].to_numpy(dtype=float)
    mm_norm = (df["cot_managed_money_net"] / df["cot_total_oi"].clip(lower=1.0)).to_numpy(dtype=float)
    return np.column_stack(
        [wti_ret, crack_log, inv_z, util, vol, wti_4w, mm_norm, np.sin(angle), np.cos(angle)]
    )


def _single_obs_vector(
    *,
    wti_ret: float,
    crack_spread: float,
    inv_z: float,
    util: float,
    vol: float,
    wti_4w_ret: float,
    mm_norm: float,
    iso_week: int,
) -> np.ndarray:
    angle = 2.0 * math.pi * min(52, max(1, iso_week)) / WEEKS_PER_YEAR
    return np.array(
        [
            wti_ret,
            math.log(max(crack_spread, 1.0)),
            inv_z,
            util,
            vol,
            wti_4w_ret,
            mm_norm,
            math.sin(angle),
            math.cos(angle),
        ],
        dtype=float,
    )


def fit_compact_rssm(
    panel: pd.DataFrame,
    *,
    train_end: str = TRAIN_END_DATE,
    seed: int = 42,
) -> CompactRSSM:
    """Train CompactRSSM strictly on panel rows with week_date <= train_end (2010-2021)."""
    df = panel.sort_values("week_date").reset_index(drop=True)
    train = df[df["week_date"] <= pd.Timestamp(train_end)].reset_index(drop=True)
    if len(train) < 60:
        raise ValueError(f"Insufficient training rows ({len(train)}) up to {train_end}.")

    cache_key = (
        train_end,
        int(seed),
        len(train),
        round(float(train["wti_price"].sum() + train["crack_spread"].sum()), 4),
    )
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    X_obs = _build_obs_matrix(train)
    x_mean = X_obs.mean(axis=0)
    x_std = X_obs.std(axis=0)
    x_std[x_std < 1e-6] = 1.0

    # Observable US distillate supply-flow proxy during 2010-2021 training (in US mb/d):
    # Weekly distillate inventory anomaly flow (~delta_inv_z * 14.9M bbl / 7d / 1M).
    # Use lagged (contemporaneous-to-t, NOT t+1 target!) flow proxy during training so
    # the MLP does not overfit an identity mapping onto next_d_inv_z.
    delta_inv_z_series = train["distillate_inv_z"].diff().fillna(0.0).to_numpy(dtype=float)
    action_proxy_mbd = delta_inv_z_series * (14_888.0 / 7_000.0)
    action_scale = max(0.35, float(np.std(action_proxy_mbd)))

    # Data-driven orthogonal PCA recurrent encoder fitted strictly on 2010-2021 X_obs
    # (far better conditioned than pure random Gaussian reservoir weights).
    X_norm_all = np.clip((X_obs - x_mean) / x_std, -5.0, 5.0)
    _, _, vt = np.linalg.svd(X_norm_all, full_matrices=False)
    w_enc = vt[:LATENT_DIM, :].copy()

    # Roll recurrent latent state h_t across 2010-2021 strictly causally
    H_all = np.zeros((len(train), LATENT_DIM), dtype=float)
    h_curr = np.zeros(LATENT_DIM, dtype=float)
    for t in range(len(train)):
        h_curr = LATENT_DECAY * h_curr + (1.0 - LATENT_DECAY) * np.tanh(w_enc @ X_norm_all[t])
        H_all[t] = h_curr

    # Next-step targets: [wti_log_ret_{t+1}, crack_log_ret_{t+1}, d_inv_z_{t+1}, d_util_{t+1}, d_mm_norm_{t+1}]
    next_wti_ret = train["wti_log_return"].shift(-1).to_numpy(dtype=float)
    next_crk_lr = np.log(
        train["crack_spread"].shift(-1).clip(lower=1.0).to_numpy(dtype=float)
        / train["crack_spread"].clip(lower=1.0).to_numpy(dtype=float)
    )
    next_d_inv_z = train["distillate_inv_z"].diff().shift(-1).to_numpy(dtype=float)
    next_d_util = train["refinery_util"].diff().shift(-1).to_numpy(dtype=float)
    mm_norm_all = (train["cot_managed_money_net"] / train["cot_total_oi"].clip(lower=1.0)).to_numpy(dtype=float)
    next_d_mm = pd.Series(mm_norm_all).diff().shift(-1).to_numpy(dtype=float)

    Y_raw = np.column_stack([next_wti_ret, next_crk_lr, next_d_inv_z, next_d_util, next_d_mm])

    valid = (
        np.all(np.isfinite(X_obs), axis=1)
        & np.all(np.isfinite(Y_raw), axis=1)
        & np.isfinite(action_proxy_mbd)
        & (np.abs(next_wti_ret) <= 0.25)
        & (np.abs(next_crk_lr) <= 0.45)
    )
    valid[-1] = False

    X_norm_valid = X_norm_all[valid]
    H_valid = H_all[valid]
    A_valid = np.clip(action_proxy_mbd[valid] / action_scale, -2.5, 2.5).reshape(-1, 1)
    X_feat = np.hstack([X_norm_valid, H_valid, A_valid])

    Y_valid = Y_raw[valid]
    y_mean = Y_valid.mean(axis=0)
    y_std = Y_valid.std(axis=0)
    y_std[y_std < 1e-6] = 1.0
    Y_norm = (Y_valid - y_mean) / y_std

    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="tanh",
        solver="lbfgs",
        alpha=8.0,
        max_iter=400,
        random_state=int(seed),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp.fit(X_feat, Y_norm)

    model = CompactRSSM(
        train_end=train_end,
        seed=int(seed),
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        action_scale=action_scale,
        w_enc=w_enc,
        transition_mlp=mlp,
    )
    _MODEL_CACHE[cache_key] = model
    return model


def run_rssm_baseline(
    event: PolicyEvent,
    panel: pd.DataFrame | None = None,
    *,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    mode: RolloutMode = "named",
    horizon_weeks: int = 8,
    train_end: str = TRAIN_END_DATE,
    seed: int = 42,
) -> RolloutResult:
    """Roll out CompactRSSM from strictly pre-event history (`<= event.announcement_date`)."""
    df = panel.copy() if panel is not None else pd.read_parquet(panel_path)
    df = df.sort_values("week_date").reset_index(drop=True)

    # Fit strictly on <= train_end (and never past event.announcement_date for pre-2022 events!)
    eff_train_end = min(pd.Timestamp(train_end), pd.Timestamp(event.announcement_date))
    model = fit_compact_rssm(df, train_end=str(eff_train_end.date()), seed=seed)

    pre = df[df["week_date"] <= pd.Timestamp(event.announcement_date)].reset_index(drop=True)
    if len(pre) < 4:
        raise ValueError(f"Insufficient pre-event rows ({len(pre)}) before {event.announcement_date}.")

    # Warm up recurrent latent state strictly on pre-event history (last 26 weeks)
    warmup = pre.iloc[-26:]
    X_warm = _build_obs_matrix(warmup)
    h_curr = np.zeros(LATENT_DIM, dtype=float)
    for t in range(len(X_warm) - 1):
        x_norm = np.clip((X_warm[t] - model.x_mean) / model.x_std, -5.0, 5.0)
        h_curr = model.encode_step(x_norm, h_curr)

    r0 = warmup.iloc[-1]
    oi = max(1.0, float(r0["cot_total_oi"]))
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
    wti_hist = [float(v) for v in warmup["wti_price"].iloc[-5:]]
    curr = init_state
    last_wti_ret = float(r0["wti_log_return"]) if pd.notna(r0["wti_log_return"]) else 0.0
    ewma_lambda = 0.94

    for step_idx in range(horizon_weeks):
        action_mbd = (
            event.initial_supply_shock_mbd * (0.5 ** step_idx)
            if step_idx < event.duration_weeks
            else 0.0
        )
        wti_4w_ret = (wti_hist[-1] / max(wti_hist[-5], 1e-6) - 1.0) if len(wti_hist) >= 5 else 0.0
        mm_norm = curr.cot_net_by_group.managed_money / oi
        iso_wk = min(52, max(1, int(curr.week_date.isocalendar().week)))

        x_raw = _single_obs_vector(
            wti_ret=last_wti_ret,
            crack_spread=curr.crack_spread,
            inv_z=curr.distillate_inv_z,
            util=curr.refinery_util,
            vol=curr.realized_vol,
            wti_4w_ret=wti_4w_ret,
            mm_norm=mm_norm,
            iso_week=iso_wk,
        )
        preds, h_curr = model.predict_next_deltas(x_raw, h_curr, action_mbd)

        wti_ret = float(np.clip(preds[0], -0.25, 0.25))
        crk_lr = float(np.clip(preds[1], -0.35, 0.35))
        d_inv_z = float(np.clip(preds[2], -0.75, 0.75))
        d_util = float(np.clip(preds[3], -3.0, 3.0))
        d_mm_norm = float(np.clip(preds[4], -0.05, 0.05))

        next_wti = max(5.0, curr.wti_price * math.exp(wti_ret))
        next_crack = max(2.0, min(150.0, curr.crack_spread * math.exp(crk_lr)))
        next_ulsd = next_wti + next_crack
        next_inv_z = max(-4.0, min(4.0, curr.distillate_inv_z + d_inv_z))
        next_util = max(55.0, min(98.5, curr.refinery_util + d_util))

        prev_wvar = (curr.realized_vol ** 2) / WEEKS_PER_YEAR
        next_wvar = ewma_lambda * prev_wvar + (1.0 - ewma_lambda) * (wti_ret ** 2)
        next_vol = math.sqrt(max(0.0, next_wvar * WEEKS_PER_YEAR))

        mm_flow = d_mm_norm * oi
        next_cot = COTNetPositions(
            producer=curr.cot_net_by_group.producer - 0.5 * mm_flow,
            swap_dealer=curr.cot_net_by_group.swap_dealer - 0.5 * mm_flow,
            managed_money=curr.cot_net_by_group.managed_money + mm_flow,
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
        wti_hist.append(next_wti)
        curr = next_state
        last_wti_ret = wti_ret

    return RolloutResult(
        event_id=event.event_id,
        mode=mode,
        model_name="rssm_neural",
        seed=seed,
        weekly_states=states,
        champion_actions={},
        trader_actions={},
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run compact action-conditioned RSSM neural baseline.")
    parser.add_argument("--event-id", default="2023_09_ru_diesel_ban")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ev = get_event_by_id(args.event_id)
    res = run_rssm_baseline(ev, horizon_weeks=args.horizon, seed=args.seed)
    print(f"RSSM baseline ({res.model_name}) for {ev.event_id}:")
    for i, st in enumerate(res.weekly_states):
        print(
            f"  t={i} ({st.week_date}): WTI=${st.wti_price:6.2f} | "
            f"Crack=${st.crack_spread:5.2f} | InvZ={st.distillate_inv_z:+.2f} | Vol={st.realized_vol:.2f}"
        )


if __name__ == "__main__":
    main()

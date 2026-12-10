"""Calibrate Layer 1 structural elasticities strictly on 2010-2021 and validate on 2022-2024.

Strictly adheres to the anti-leakage split:
  - Train: 2010-01-01 .. 2021-12-31 (Ridge calibration + physical reference means)
  - Standalone OOS validation: 2022-01-01 .. 2024-12-31 (1-step + rolling 8-week stability)
  - Post-cutoff test window (2025-2026): NEVER read or touched by calibration.

Usage:
  uv run python -m src.engine.calibrate
  uv run python -m src.engine.calibrate --alpha 1.0 --out configs/engine.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.agents.champions import (
    DEFAULT_DOSSIERS_DIR,
    compute_export_redirect_mitigation,
    compute_incremental_champion_supply_delta_mbd,
    latest_spare_capacity_mbd,
    load_champion_dossiers,
)
from src.agents.traders import (
    DEFAULT_TRADERS_V2_YAML,
    infer_initial_trader_positions,
    load_trader_personas,
)
from src.engine.market_engine import (
    DEFAULT_ENGINE_V2_YAML,
    DEFAULT_ENGINE_YAML,
    DEFAULT_SEASONAL_NORMS_YAML,
    EngineParams,
    ExplicitMarketEngine,
    SeasonalNorms,
)
from src.schemas import COTNetPositions, ChampionAction, MarketState, PolicyEvent, TraderAction

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PANEL_PARQUET = PROJECT_ROOT / "data" / "processed" / "weekly_panel.parquet"

TRAIN_END_DATE = "2021-12-31"
VAL_START_DATE = "2022-01-01"
VAL_END_DATE = "2024-12-31"


@dataclass
class CalibrationReport:
    train_start: str
    train_end: str
    train_rows_used: int
    train_rows_excluded_outliers: int
    val_start: str
    val_end: str
    val_rows: int
    ridge_alpha: float
    # 1-step OOS metrics on 2022-2024
    oos_1w_wti_ret_rmse: float
    oos_1w_wti_ret_corr: float
    oos_1w_wti_dir_acc: float
    oos_1w_crack_change_rmse: float
    oos_1w_crack_change_corr: float
    # Rolling 8-week standalone stability metrics on 2022-2024
    oos_8w_windows: int
    oos_8w_wti_price_rmse: float
    oos_8w_crack_price_rmse: float
    oos_8w_max_wti_price: float
    oos_8w_min_wti_price: float
    oos_8w_all_finite: bool


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("week_date").copy()
    out["delta_inv_z"] = out["distillate_inv_z"].diff()
    out["prev_crack_spread"] = out["crack_spread"].shift(1)
    out["flow_producer"] = out["delta_cot_producer_net"] / out["cot_total_oi"]
    out["flow_swap_dealer"] = out["delta_cot_swap_dealer_net"] / out["cot_total_oi"]
    out["flow_managed_money"] = out["delta_cot_managed_money_net"] / out["cot_total_oi"]
    return out


def _row_to_state(row: pd.Series) -> MarketState:
    return MarketState(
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


def calibrate_engine_params(
    panel: pd.DataFrame,
    *,
    train_end: str = TRAIN_END_DATE,
    ridge_alpha: float = 0.05,
    wti_outlier_clip: float = 0.25,
    crack_outlier_clip: float = 15.0,
) -> tuple[EngineParams, dict[str, int | str]]:
    """Fit Layer 1 physical means and Ridge clearing elasticities strictly on <= train_end."""
    df = _prepare_features(panel)
    train_all = df[df["week_date"] <= pd.Timestamp(train_end)].copy()
    if len(train_all) < 52:
        raise ValueError(f"Insufficient training rows ({len(train_all)}) up to {train_end}.")

    # Physical & reference scales (strictly from 2010-2021)
    norm_stocks = float(train_all["distillate_stocks"].mean())
    d_stocks_std = float(train_all["distillate_stocks"].diff().dropna().std())
    d_z_std = float(train_all["distillate_inv_z"].diff().dropna().std())
    seasonal_std = d_stocks_std / max(d_z_std, 1e-6)

    base_util = float(train_all["refinery_util"].mean())
    base_demand = float(train_all["distillate_supplied"].mean())
    base_exports = float(train_all["distillate_exports"].mean())
    ref_wti = float(train_all["wti_price"].median())
    ref_crack = float(train_all["crack_spread"].median())
    ref_oi = float(train_all["cot_total_oi"].mean())
    # Scale 1.0 normalized trader move roughly to 1 weekly std of Managed Money flow
    mm_flow_std = float(train_all["delta_cot_managed_money_net"].dropna().std())
    trader_scale = max(10_000.0, round(mm_flow_std, -2))

    # Drop NaNs and exclude extreme April 2020 COVID crash weeks from linear elasticity fit
    req_cols = [
        "wti_log_return",
        "crack_change",
        "delta_inv_z",
        "prev_crack_spread",
        "flow_producer",
        "flow_swap_dealer",
        "flow_managed_money",
    ]
    train_clean = train_all.dropna(subset=req_cols).copy()
    outlier_mask = (
        (train_clean["wti_log_return"].abs() > wti_outlier_clip)
        | (train_clean["crack_change"].abs() > crack_outlier_clip)
    )
    n_outliers = int(outlier_mask.sum())
    fit_df = train_clean.loc[~outlier_mask].copy()

    # 1. WTI weekly log-return Ridge regression (standardized scale via small alpha)
    # Note: flows are O(0.01), so use tiny L2 penalty on unscaled features or fit with scaled alpha
    X_wti = fit_df[["delta_inv_z", "flow_producer", "flow_swap_dealer", "flow_managed_money"]].to_numpy()
    y_wti = fit_df["wti_log_return"].to_numpy()

    # Standardize columns before Ridge so penalty treats delta_inv_z (std ~0.18) and flows (std ~0.01) equally
    x_wti_std = X_wti.std(axis=0)
    x_wti_std[x_wti_std == 0] = 1.0
    reg_wti = Ridge(alpha=ridge_alpha * len(fit_df), fit_intercept=True)
    reg_wti.fit(X_wti / x_wti_std, y_wti)
    wti_coefs = reg_wti.coef_ / x_wti_std

    beta_inv_wti = float(wti_coefs[0])
    lambda_prod_wti = float(wti_coefs[1])
    lambda_swap_wti = float(wti_coefs[2])
    lambda_mm_wti = float(wti_coefs[3])
    # Enforce non-positive inventory slope economically (inventory draw -> higher price)
    beta_inv_wti = min(beta_inv_wti, -0.005)

    # 2. ULSD crack-spread weekly change Ridge regression
    crack_gap = (ref_crack - fit_df["prev_crack_spread"]).to_numpy()
    X_crack = np.column_stack(
        [
            crack_gap,
            fit_df["delta_inv_z"].to_numpy(),
            fit_df["flow_managed_money"].to_numpy(),
        ]
    )
    y_crack = fit_df["crack_change"].to_numpy()

    x_crack_std = X_crack.std(axis=0)
    x_crack_std[x_crack_std == 0] = 1.0
    reg_crack = Ridge(alpha=ridge_alpha * len(fit_df), fit_intercept=True)
    reg_crack.fit(X_crack / x_crack_std, y_crack)
    crack_coefs = reg_crack.coef_ / x_crack_std

    beta_mr_crack = float(np.clip(crack_coefs[0], 0.01, 0.25))
    beta_inv_crack = float(min(crack_coefs[1], -0.25))
    lambda_mm_crack = float(crack_coefs[2])

    params = EngineParams(
        seasonal_norm_stocks_kbbl=round(norm_stocks, 1),
        seasonal_std_stocks_kbbl=round(seasonal_std, 1),
        base_refinery_util_pct=round(base_util, 2),
        base_distillate_demand_kbd=round(base_demand, 1),
        base_distillate_exports_kbd=round(base_exports, 1),
        reference_wti_price=round(ref_wti, 2),
        reference_crack_spread=round(ref_crack, 2),
        reference_cot_oi=round(ref_oi, 1),
        trader_flow_contract_scale=round(trader_scale, 1),
        wti_intercept=round(float(reg_wti.intercept_), 6),
        beta_inv_wti=round(beta_inv_wti, 6),
        beta_shock_wti=0.018,
        lambda_prod_wti=round(lambda_prod_wti, 4),
        lambda_swap_wti=round(lambda_swap_wti, 4),
        lambda_mm_wti=round(lambda_mm_wti, 4),
        crack_intercept=round(float(reg_crack.intercept_), 5),
        beta_mr_crack=round(beta_mr_crack, 5),
        beta_inv_crack=round(beta_inv_crack, 5),
        beta_shock_crack=1.80,
        lambda_mm_crack=round(lambda_mm_crack, 4),
    )

    fit_info: dict[str, int | str] = {
        "train_start": str(fit_df["week_date"].min().date()),
        "train_end": str(fit_df["week_date"].max().date()),
        "train_rows_used": int(len(fit_df)),
        "train_rows_excluded_outliers": n_outliers,
    }
    return params, fit_info


def _circular_smooth_52(series_by_week: dict[int, float]) -> dict[int, float]:
    """Smooth a 52-week seasonal profile with a circular 5-week symmetric kernel."""
    raw = np.array([series_by_week.get(w, np.nan) for w in range(1, 53)], dtype=float)
    if np.isnan(raw).any():
        valid = np.where(~np.isnan(raw))[0]
        if len(valid) == 0:
            raise ValueError("Cannot build seasonal norm from empty week map.")
        # Circular nearest/linear interpolation for any missing ISO week
        raw = np.interp(np.arange(52), valid, raw[valid])
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=float)
    smoothed = np.zeros(52, dtype=float)
    for i in range(52):
        window = np.array([raw[(i + d) % 52] for d in (-2, -1, 0, 1, 2)], dtype=float)
        smoothed[i] = float(np.dot(kernel, window))
    return {w: round(float(smoothed[w - 1]), 3) for w in range(1, 53)}


def fit_seasonal_norms(
    panel: pd.DataFrame,
    *,
    train_end: str = TRAIN_END_DATE,
) -> SeasonalNorms:
    """Fit 52-week circularly smoothed seasonal profiles strictly on <= train_end (2010-2021)."""
    df = panel.sort_values("week_date").copy()
    train = df[df["week_date"] <= pd.Timestamp(train_end)].copy()
    if len(train) < 52:
        raise ValueError(f"Insufficient rows ({len(train)}) to fit 52-week seasonal norms up to {train_end}.")
    train["iso_week"] = train["week_date"].dt.isocalendar().week.astype(int).clip(upper=52)

    return SeasonalNorms(
        distillate_stocks_kbbl=_circular_smooth_52(
            train.groupby("iso_week")["distillate_stocks"].mean().to_dict()
        ),
        refinery_util_pct=_circular_smooth_52(
            train.groupby("iso_week")["refinery_util"].mean().to_dict()
        ),
        distillate_supplied_kbd=_circular_smooth_52(
            train.groupby("iso_week")["distillate_supplied"].mean().to_dict()
        ),
        distillate_exports_kbd=_circular_smooth_52(
            train.groupby("iso_week")["distillate_exports"].mean().to_dict()
        ),
        crack_spread_usd=_circular_smooth_52(
            train.groupby("iso_week")["crack_spread"].mean().to_dict()
        ),
    )


def calibrate_engine_v2_params(
    panel: pd.DataFrame,
    *,
    train_end: str = TRAIN_END_DATE,
    ridge_alpha: float = 0.05,
    wti_outlier_clip: float = 0.25,
    crack_outlier_clip: float = 15.0,
) -> tuple[EngineParams, SeasonalNorms, dict[str, int | str | float]]:
    """Calibrate Layer 1 v2 (52-week seasonality, elastic exports, Working-Curve log-crack ECM) on <= train_end."""
    df = _prepare_features(panel)
    df["iso_week"] = df["week_date"].dt.isocalendar().week.astype(int).clip(upper=52)
    train_all = df[df["week_date"] <= pd.Timestamp(train_end)].copy()
    if len(train_all) < 52:
        raise ValueError(f"Insufficient training rows ({len(train_all)}) up to {train_end}.")

    norms = fit_seasonal_norms(train_all, train_end=train_end)

    # Physical & reference scales (strictly 2010-2021)
    norm_stocks = float(train_all["distillate_stocks"].mean())
    d_stocks_std = float(train_all["distillate_stocks"].diff().dropna().std())
    d_z_std = float(train_all["distillate_inv_z"].diff().dropna().std())
    seasonal_std = d_stocks_std / max(d_z_std, 1e-6)

    base_util = float(train_all["refinery_util"].mean())
    base_demand = float(train_all["distillate_supplied"].mean())
    base_exports = float(train_all["distillate_exports"].mean())
    ref_wti = float(train_all["wti_price"].median())
    ref_crack = float(train_all["crack_spread"].median())
    ref_oi = float(train_all["cot_total_oi"].mean())
    mm_flow_std = float(train_all["delta_cot_managed_money_net"].dropna().std())
    trader_scale = max(10_000.0, round(mm_flow_std, -2))

    # Map seasonal norms onto training rows
    train_all["s_util"] = train_all["iso_week"].map(norms.refinery_util_pct)
    train_all["s_exp"] = train_all["iso_week"].map(norms.distillate_exports_kbd)
    train_all["s_crk"] = train_all["iso_week"].map(norms.crack_spread_usd)
    train_all["prev_s_crk"] = train_all["s_crk"].shift(1)

    # 1. Seasonal turnaround refinery utilization anomaly dynamics (AR(1) + log-crack incentive)
    train_all["u_anom"] = train_all["refinery_util"] - train_all["s_util"]
    train_all["du_anom"] = train_all["u_anom"].diff()
    train_all["prev_u_anom"] = train_all["u_anom"].shift(1)
    train_all["prev_log_crk_gap"] = np.log(
        train_all["prev_crack_spread"].clip(lower=1.0) / train_all["prev_s_crk"].clip(lower=1.0)
    )
    fit_u = train_all.dropna(subset=["du_anom", "prev_u_anom", "prev_log_crk_gap"])
    fit_u = fit_u[fit_u["du_anom"].abs() <= 6.0]
    Xu = np.column_stack([fit_u["prev_u_anom"].to_numpy(), fit_u["prev_log_crk_gap"].to_numpy()])
    bu = np.linalg.lstsq(Xu, fit_u["du_anom"].to_numpy(), rcond=None)[0]
    util_mr = float(np.clip(-bu[0], 0.05, 0.50))
    refinery_log_crk_elast = float(np.clip(bu[1], 0.0, 2.0))

    # 2. Crack-elastic US distillate exports (seasonally adjusted & linearly detrended 2010-2021)
    t_idx = np.arange(len(train_all), dtype=float)
    exp_log_anom = np.log(train_all["distillate_exports"].to_numpy() / train_all["s_exp"].to_numpy())
    exp_detrended = exp_log_anom - np.polyval(np.polyfit(t_idx, exp_log_anom, 1), t_idx)
    crk_log_anom = np.log(train_all["crack_spread"].to_numpy() / train_all["s_crk"].to_numpy())
    export_crk_elast = float(np.clip(np.polyfit(crk_log_anom, exp_detrended, 1)[0], 0.05, 0.40))

    # 3. Working-Curve log-crack equilibrium: log(crack / s_crk(w)) = a0 + a_z * inv_z + a_p * log(wti / ref_wti)
    X_eq = np.column_stack(
        [
            np.ones(len(train_all), dtype=float),
            train_all["distillate_inv_z"].to_numpy(),
            np.log(train_all["wti_price"].clip(lower=1.0).to_numpy() / ref_wti),
        ]
    )
    eq_beta = np.linalg.lstsq(X_eq, crk_log_anom, rcond=None)[0]
    crack_eq_int = float(eq_beta[0])
    crack_eq_z = float(min(eq_beta[1], -0.02))  # Economic sign: tighter inventory -> higher eq crack
    crack_eq_wti = float(np.clip(eq_beta[2], 0.0, 1.0))

    train_all["eq_log_c"] = (
        np.log(train_all["s_crk"].clip(lower=1.0))
        + crack_eq_int
        + crack_eq_z * train_all["distillate_inv_z"]
        + crack_eq_wti * np.log(train_all["wti_price"].clip(lower=1.0) / ref_wti)
    )
    train_all["ecm_gap"] = train_all["eq_log_c"].shift(1) - np.log(train_all["prev_crack_spread"].clip(lower=1.0))
    train_all["seas_log_step"] = np.log(train_all["s_crk"].clip(lower=1.0) / train_all["prev_s_crk"].clip(lower=1.0))
    train_all["crack_log_ret"] = np.log(
        train_all["crack_spread"].clip(lower=1.0) / train_all["prev_crack_spread"].clip(lower=1.0)
    )

    req_cols = [
        "wti_log_return",
        "crack_change",
        "crack_log_ret",
        "delta_inv_z",
        "ecm_gap",
        "seas_log_step",
        "flow_producer",
        "flow_swap_dealer",
        "flow_managed_money",
    ]
    train_clean = train_all.dropna(subset=req_cols).copy()
    outlier_mask = (
        (train_clean["wti_log_return"].abs() > wti_outlier_clip)
        | (train_clean["crack_change"].abs() > crack_outlier_clip)
    )
    n_outliers = int(outlier_mask.sum())
    fit_df = train_clean.loc[~outlier_mask].copy()

    # 4. WTI weekly log-return Ridge regression
    X_wti = fit_df[["delta_inv_z", "flow_producer", "flow_swap_dealer", "flow_managed_money"]].to_numpy()
    y_wti = fit_df["wti_log_return"].to_numpy()
    x_wti_std = X_wti.std(axis=0)
    x_wti_std[x_wti_std == 0] = 1.0
    reg_wti = Ridge(alpha=ridge_alpha * len(fit_df), fit_intercept=True)
    reg_wti.fit(X_wti / x_wti_std, y_wti)
    wti_coefs = reg_wti.coef_ / x_wti_std

    beta_inv_wti = min(float(wti_coefs[0]), -0.005)
    lambda_prod_wti = float(wti_coefs[1])
    lambda_swap_wti = float(wti_coefs[2])
    lambda_mm_wti = float(wti_coefs[3])

    # 5. Working-Curve Log-Crack ECM Ridge regression (uses predicted WTI return to avoid endogeneity)
    wti_pred_fit = (
        float(reg_wti.intercept_)
        + beta_inv_wti * fit_df["delta_inv_z"].to_numpy()
        + lambda_prod_wti * fit_df["flow_producer"].to_numpy()
        + lambda_swap_wti * fit_df["flow_swap_dealer"].to_numpy()
        + lambda_mm_wti * fit_df["flow_managed_money"].to_numpy()
    )
    X_crk = np.column_stack(
        [
            fit_df["ecm_gap"].to_numpy(),
            fit_df["seas_log_step"].to_numpy(),
            fit_df["delta_inv_z"].to_numpy(),
            wti_pred_fit,
            fit_df["flow_managed_money"].to_numpy(),
        ]
    )
    y_crk = fit_df["crack_log_ret"].to_numpy()
    x_crk_std = X_crk.std(axis=0)
    x_crk_std[x_crk_std == 0] = 1.0
    reg_crk = Ridge(alpha=ridge_alpha * len(fit_df), fit_intercept=True)
    reg_crk.fit(X_crk / x_crk_std, y_crk)
    crk_coefs = reg_crk.coef_ / x_crk_std

    beta_mr_crack = float(np.clip(crk_coefs[0], 0.01, 0.25))
    beta_seas_crack = float(np.clip(crk_coefs[1], 0.50, 1.50))
    beta_inv_crack = float(min(crk_coefs[2], -0.015))
    beta_wti_ret_crack = float(crk_coefs[3])
    lambda_mm_crack = float(crk_coefs[4])

    params = EngineParams(
        seasonal_norm_stocks_kbbl=round(norm_stocks, 1),
        seasonal_std_stocks_kbbl=round(seasonal_std, 1),
        base_refinery_util_pct=round(base_util, 2),
        refinery_util_mean_reversion=round(util_mr, 4),
        base_distillate_demand_kbd=round(base_demand, 1),
        base_distillate_exports_kbd=round(base_exports, 1),
        reference_wti_price=round(ref_wti, 2),
        reference_crack_spread=round(ref_crack, 2),
        reference_cot_oi=round(ref_oi, 1),
        trader_flow_contract_scale=round(trader_scale, 1),
        wti_intercept=round(float(reg_wti.intercept_), 6),
        beta_inv_wti=round(beta_inv_wti, 6),
        beta_shock_wti=0.018,
        lambda_prod_wti=round(lambda_prod_wti, 4),
        lambda_swap_wti=round(lambda_swap_wti, 4),
        lambda_mm_wti=round(lambda_mm_wti, 4),
        crack_intercept=round(float(reg_crk.intercept_), 6),
        beta_mr_crack=round(beta_mr_crack, 5),
        beta_inv_crack=round(beta_inv_crack, 5),
        beta_shock_crack=1.25,
        lambda_mm_crack=round(lambda_mm_crack, 4),
        # v2 flags & structural parameters
        # Rescale champion_supply_scale from 0.30 (4 v1 actors) -> 0.22 (6 v2 actors, ~+36% total spare capacity)
        champion_supply_scale=0.22,
        use_seasonality=True,
        use_log_crack_ecm=True,
        export_crack_elasticity=round(export_crk_elast, 4),
        refinery_log_crack_elasticity=round(refinery_log_crk_elast, 4),
        crack_eq_intercept=round(crack_eq_int, 5),
        crack_eq_inv_z=round(crack_eq_z, 5),
        crack_eq_log_wti=round(crack_eq_wti, 5),
        beta_seas_crack=round(beta_seas_crack, 4),
        beta_wti_ret_crack=round(beta_wti_ret_crack, 4),
        beta_shock_crack_log=0.06,
        commercial_hedge_rolloff=0.10,
    )

    fit_info: dict[str, int | str | float] = {
        "train_start": str(fit_df["week_date"].min().date()),
        "train_end": str(fit_df["week_date"].max().date()),
        "train_rows_used": int(len(fit_df)),
        "train_rows_excluded_outliers": n_outliers,
        "export_crack_elasticity": round(export_crk_elast, 4),
    }
    return params, norms, fit_info


def evaluate_standalone_oos(
    panel: pd.DataFrame,
    params: EngineParams,
    *,
    seasonal_norms: SeasonalNorms | None = None,
    val_start: str = VAL_START_DATE,
    val_end: str = VAL_END_DATE,
    horizon_weeks: int = 8,
) -> dict[str, float | int | bool | str]:
    """Validate calibrated Layer 1 standalone on 2022-2024 using historical COT flows."""
    df = _prepare_features(panel)
    val = df[
        (df["week_date"] >= pd.Timestamp(val_start)) & (df["week_date"] <= pd.Timestamp(val_end))
    ].reset_index(drop=True)
    if len(val) <= horizon_weeks + 1:
        raise ValueError(f"Insufficient validation rows ({len(val)}) in {val_start}..{val_end}.")

    engine = ExplicitMarketEngine(params=params, enforce_constraints=True, seasonal_norms=seasonal_norms)

    # 1. One-step-ahead accuracy across 2022-2024 using historical weekly COT flows
    pred_wti_rets: list[float] = []
    actual_wti_rets: list[float] = []
    pred_crack_chg: list[float] = []
    actual_crack_chg: list[float] = []

    for i in range(len(val) - 1):
        curr_row = val.iloc[i]
        next_row = val.iloc[i + 1]
        state_t = _row_to_state(curr_row)
        flows = {
            "producer": float(next_row["delta_cot_producer_net"]),
            "swap_dealer": float(next_row["delta_cot_swap_dealer_net"]),
            "managed_money": float(next_row["delta_cot_managed_money_net"]),
        }
        _, diag = engine.step(
            state_t,
            net_supply_shock_mbd=0.0,
            exogenous_cot_flows=flows,
            stocks_kbbl=float(curr_row["distillate_stocks"]),
            cot_total_oi=float(next_row["cot_total_oi"]),
        )
        pred_wti_rets.append(diag.wti_log_return)
        actual_wti_rets.append(float(next_row["wti_log_return"]))
        pred_crack_chg.append(diag.crack_change)
        actual_crack_chg.append(float(next_row["crack_change"]))

    p_wti = np.asarray(pred_wti_rets)
    a_wti = np.asarray(actual_wti_rets)
    p_crk = np.asarray(pred_crack_chg)
    a_crk = np.asarray(actual_crack_chg)

    oos_1w_wti_rmse = float(np.sqrt(np.mean((p_wti - a_wti) ** 2)))
    oos_1w_wti_corr = float(np.corrcoef(p_wti, a_wti)[0, 1])
    oos_1w_wti_dir = float(np.mean(np.sign(p_wti) == np.sign(a_wti)))
    oos_1w_crk_rmse = float(np.sqrt(np.mean((p_crk - a_crk) ** 2)))
    oos_1w_crk_corr = float(np.corrcoef(p_crk, a_crk)[0, 1])

    # 2. Rolling 8-week multi-step standalone rollouts (stability + multi-week RMSE)
    sq_err_wti: list[float] = []
    sq_err_crk: list[float] = []
    sq_err_crk_2324: list[float] = []
    all_wti_preds: list[float] = []
    all_finite = True
    n_windows = len(val) - horizon_weeks

    for start_idx in range(n_windows):
        start_year = int(pd.Timestamp(val.iloc[start_idx]["week_date"]).year)
        state = _row_to_state(val.iloc[start_idx])
        stocks = float(val.iloc[start_idx]["distillate_stocks"])
        for h in range(1, horizon_weeks + 1):
            target_row = val.iloc[start_idx + h]
            flows = {
                "producer": float(target_row["delta_cot_producer_net"]),
                "swap_dealer": float(target_row["delta_cot_swap_dealer_net"]),
                "managed_money": float(target_row["delta_cot_managed_money_net"]),
            }
            state, diag = engine.step(
                state,
                net_supply_shock_mbd=0.0,
                exogenous_cot_flows=flows,
                stocks_kbbl=stocks,
                cot_total_oi=float(target_row["cot_total_oi"]),
            )
            stocks = diag.next_stocks_kbbl
            if not (np.isfinite(state.wti_price) and np.isfinite(state.crack_spread)):
                all_finite = False
            all_wti_preds.append(state.wti_price)
            sq_err_wti.append((state.wti_price - float(target_row["wti_price"])) ** 2)
            crk_e2 = (state.crack_spread - float(target_row["crack_spread"])) ** 2
            sq_err_crk.append(crk_e2)
            if start_year >= 2023:
                sq_err_crk_2324.append(crk_e2)

    return {
        "val_start": str(val["week_date"].min().date()),
        "val_end": str(val["week_date"].max().date()),
        "val_rows": int(len(val)),
        "oos_1w_wti_ret_rmse": round(oos_1w_wti_rmse, 5),
        "oos_1w_wti_ret_corr": round(oos_1w_wti_corr, 4),
        "oos_1w_wti_dir_acc": round(oos_1w_wti_dir, 4),
        "oos_1w_crack_change_rmse": round(oos_1w_crk_rmse, 4),
        "oos_1w_crack_change_corr": round(oos_1w_crk_corr, 4),
        "oos_8w_windows": int(n_windows),
        "oos_8w_wti_price_rmse": round(float(np.sqrt(np.mean(sq_err_wti))), 3),
        "oos_8w_crack_price_rmse": round(float(np.sqrt(np.mean(sq_err_crk))), 3),
        "oos_8w_crack_price_rmse_2023_2024": round(float(np.sqrt(np.mean(sq_err_crk_2324))), 3)
        if sq_err_crk_2324
        else 0.0,
        "oos_8w_max_wti_price": round(float(max(all_wti_preds)), 2),
        "oos_8w_min_wti_price": round(float(min(all_wti_preds)), 2),
        "oos_8w_all_finite": all_finite,
    }


def _replay_trace_rmse(
    panel_pre_test: pd.DataFrame,
    event: PolicyEvent,
    trace_records: list[dict],
    params: EngineParams,
) -> tuple[float, float]:
    """Replay Layer 1 using recorded agent actions from a dev-event JSONL trace."""
    indexed = panel_pre_test.sort_values("week_date").reset_index(drop=True)
    pre_rows = indexed[indexed["week_date"] <= pd.Timestamp(event.announcement_date)]
    if pre_rows.empty:
        raise ValueError(f"No pre-event state for {event.event_id}")
    start_idx = int(pre_rows.index[-1])
    horizon = len(trace_records)
    actual_window = indexed.iloc[start_idx : start_idx + horizon + 1].reset_index(drop=True)

    use_v2_coupling = bool(params.use_seasonality or params.use_log_crack_ecm)
    personas = (
        load_trader_personas(DEFAULT_TRADERS_V2_YAML)
        if (use_v2_coupling and DEFAULT_TRADERS_V2_YAML.exists())
        else load_trader_personas()
    )
    dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=event.announcement_date)

    state = _row_to_state(actual_window.iloc[0])
    init_positions = (
        infer_initial_trader_positions(state, personas=personas) if use_v2_coupling else None
    )
    engine = ExplicitMarketEngine(
        params=params,
        enforce_constraints=True,
        trader_personas=personas,
        initial_positions=init_positions,
    )
    stocks = float(actual_window.iloc[0]["distillate_stocks"])
    oi = float(actual_window.iloc[0]["cot_total_oi"])

    active_champ_delta_mbd = 0.0
    active_redirect = 0.0
    last_trigger_week: int | None = None
    primary_actor = event.affected_actors[0] if event.affected_actors else None

    wti_sq_errs: list[float] = []
    crack_sq_errs: list[float] = []

    for week_idx, rec in enumerate(trace_records):
        champ_actions = [ChampionAction.model_validate(c) for c in rec.get("champion_actions", [])]
        trader_actions = [TraderAction.model_validate(t) for t in rec.get("trader_actions", [])]

        if champ_actions:
            if use_v2_coupling:
                raw_champ_mbd = compute_incremental_champion_supply_delta_mbd(
                    champ_actions,
                    dossiers,
                    initial_supply_shock_mbd=event.initial_supply_shock_mbd,
                    primary_actor=primary_actor,
                )
                redirect_agg = "weighted"
            else:
                raw_champ_mbd = sum(
                    c.actual_supply_delta_pct_spare * latest_spare_capacity_mbd(dossiers.get(c.actor))
                    for c in champ_actions
                )
                redirect_agg = "max"
            active_champ_delta_mbd = raw_champ_mbd * params.champion_supply_scale
            active_redirect = compute_export_redirect_mitigation(
                champ_actions,
                max_mitigation=params.export_redirect_max_mitigation,
                aggregation=redirect_agg,  # type: ignore[arg-type]
            )
            last_trigger_week = week_idx

        if week_idx < event.duration_weeks:
            raw_pol = event.initial_supply_shock_mbd * (params.shock_decay ** week_idx)
            pol_mbd = raw_pol * (1.0 - active_redirect) if raw_pol < 0.0 else raw_pol
        else:
            pol_mbd = 0.0

        champ_mbd = (
            active_champ_delta_mbd * (params.shock_decay ** (week_idx - last_trigger_week))
            if last_trigger_week is not None
            else 0.0
        )

        state, diag = engine.step(
            state,
            net_supply_shock_mbd=pol_mbd + champ_mbd,
            trader_actions=trader_actions,
            stocks_kbbl=stocks,
            cot_total_oi=oi,
        )
        stocks = diag.next_stocks_kbbl

        target_row = actual_window.iloc[week_idx + 1]
        wti_sq_errs.append((state.wti_price - float(target_row["wti_price"])) ** 2)
        crack_sq_errs.append((state.crack_spread - float(target_row["crack_spread"])) ** 2)

    return float(np.sqrt(np.mean(wti_sq_errs))), float(np.sqrt(np.mean(crack_sq_errs)))


def tune_layer1_layer2_adapters(
    panel_pre_test: pd.DataFrame,
    base_params: EngineParams,
    dev_events: list[PolicyEvent],
    trace_paths: dict[str, Path],
) -> tuple[EngineParams, dict[str, float | int | list[str]]]:
    """Tune ONLY Layer 1 <-> Layer 2 scaling adapters on strictly pre-2025 dev events.

    Never touches 2025-2026 test events or Ridge-calibrated 2010-2021 elasticities.
    """
    dev_only = [
        ev for ev in dev_events
        if ev.split == "dev_pre2025" and ev.event_id in trace_paths and trace_paths[ev.event_id].exists()
    ]
    if not dev_only:
        raise ValueError("No pre-2025 dev event JSONL traces found for adapter tuning.")

    has_neg = any(ev.initial_supply_shock_mbd < 0.0 for ev in dev_only)
    has_pos = any(ev.initial_supply_shock_mbd > 0.0 for ev in dev_only)
    if not (has_neg and has_pos):
        logger.warning(
            "Dev traces for adapter tuning are not shock-sign balanced (has_neg=%s, has_pos=%s); "
            "provide both negative cuts and positive unwinds/SPR releases to avoid directional bias.",
            has_neg,
            has_pos,
        )

    traces: dict[str, list[dict]] = {
        ev.event_id: [
            json.loads(line)
            for line in trace_paths[ev.event_id].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for ev in dev_only
    }

    use_log_crack = bool(base_params.use_log_crack_ecm)
    # Baseline score before adapter tuning
    pre_day4_params = base_params.model_copy(
        update={
            "beta_shock_wti": 0.040,
            "beta_shock_crack": 3.50,
            "beta_shock_crack_log": 0.12,
            "shock_decay": 0.55,
            "champion_supply_scale": 0.40,
            "export_redirect_max_mitigation": 0.0,
        }
    )
    before_scores = [_replay_trace_rmse(panel_pre_test, ev, traces[ev.event_id], pre_day4_params) for ev in dev_only]
    before_wti_rmse = float(np.mean([s[0] for s in before_scores]))
    before_crack_rmse = float(np.mean([s[1] for s in before_scores]))

    # Compact, economically bounded grid (preserves positive shock elasticities for monotonicity)
    if use_log_crack:
        grid = itertools.product(
            (0.014, 0.018, 0.024),    # beta_shock_wti
            (0.04, 0.06, 0.09),       # beta_shock_crack_log (v2 log-crack ECM)
            (0.35, 0.45, 0.55),       # shock_decay
            (0.15, 0.22, 0.30),       # champion_supply_scale (scaled for 6 v2 actors)
            (0.45,),                  # export_redirect_max_mitigation
        )
    else:
        grid = itertools.product(
            (0.015, 0.020, 0.025),    # beta_shock_wti
            (1.25, 1.75, 2.25),       # beta_shock_crack (v1 linear crack)
            (0.35, 0.45, 0.55),       # shock_decay
            (0.20, 0.30, 0.40),       # champion_supply_scale (v1 4 actors)
            (0.45,),                  # export_redirect_max_mitigation
        )

    best_loss = float("inf")
    best_params = base_params
    best_wti_rmse = before_wti_rmse
    best_crack_rmse = before_crack_rmse

    for b_wti, b_crk, decay, c_scale, redir_cap in grid:
        update_dict: dict[str, float] = {
            "beta_shock_wti": b_wti,
            "shock_decay": decay,
            "champion_supply_scale": c_scale,
            "export_redirect_max_mitigation": redir_cap,
        }
        if use_log_crack:
            update_dict["beta_shock_crack_log"] = b_crk
        else:
            update_dict["beta_shock_crack"] = b_crk
        cand = base_params.model_copy(update=update_dict)
        scores = [_replay_trace_rmse(panel_pre_test, ev, traces[ev.event_id], cand) for ev in dev_only]
        mean_wti = float(np.mean([s[0] for s in scores]))
        mean_crk = float(np.mean([s[1] for s in scores]))
        # Equal-weighted relative objective (WTI ~$80, Crack ~$45)
        loss = mean_wti + mean_crk
        if loss < best_loss:
            best_loss = loss
            best_params = cand
            best_wti_rmse = mean_wti
            best_crack_rmse = mean_crk

    summary: dict[str, float | int | bool | list[str]] = {
        "dev_events_used": [ev.event_id for ev in dev_only],
        "shock_sign_balanced": bool(has_neg and has_pos),
        "before_dev_wti_rmse": round(before_wti_rmse, 3),
        "before_dev_crack_rmse": round(before_crack_rmse, 3),
        "after_dev_wti_rmse": round(best_wti_rmse, 3),
        "after_dev_crack_rmse": round(best_crack_rmse, 3),
    }
    return best_params, summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Calibrate Layer 1 engine on 2010-2021, optionally tune Layer 1-2 adapters on pre-2025 dev events, and validate on 2022-2024."
    )
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL_PARQUET, help="Input weekly_panel.parquet.")
    parser.add_argument("--out", type=Path, default=None, help="Output engine YAML (default: engine.yaml or engine_v2.yaml for --v2).")
    parser.add_argument(
        "--seasonal-out",
        type=Path,
        default=DEFAULT_SEASONAL_NORMS_YAML,
        help="Output 52-week seasonal norms YAML when --v2 is set.",
    )
    parser.add_argument("--v2", action="store_true", help="Calibrate Layer 1 v2 (52-week seasonality + elastic exports + Working-Curve ECM).")
    parser.add_argument("--alpha", type=float, default=0.05, help="Normalized Ridge L2 regularization strength.")
    parser.add_argument(
        "--tune-dev-adapters",
        action="store_true",
        help="Also tune Layer 1 <-> Layer 2 scaling adapters strictly on pre-2025 dev event traces.",
    )
    parser.add_argument(
        "--dev-traces",
        nargs="+",
        default=None,
        help="Optional list of event_id=path/to/trace.jsonl pairs for balanced pre-2025 dev adapter tuning.",
    )
    args = parser.parse_args()

    out_path = args.out if args.out is not None else (DEFAULT_ENGINE_V2_YAML if args.v2 else DEFAULT_ENGINE_YAML)

    panel = pd.read_parquet(args.panel)
    # Hard anti-leakage guard: drop 2025+ immediately so calibration/validation never sees test split
    panel_pre_test = panel[panel["week_date"] <= pd.Timestamp(VAL_END_DATE)].copy()

    seasonal_norms: SeasonalNorms | None = None
    if args.v2:
        params, seasonal_norms, fit_info = calibrate_engine_v2_params(panel_pre_test, ridge_alpha=args.alpha)
        seasonal_norms.to_yaml(
            args.seasonal_out,
            metadata={
                "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
                "train_end": TRAIN_END_DATE,
                "smoothing": "5-week circular symmetric kernel [0.1, 0.2, 0.4, 0.2, 0.1]",
                "note": "Fitted strictly on 2010-2021; 2022-2026 untouched.",
            },
        )
        logger.info("Saved 52-week seasonal norms to %s", args.seasonal_out)
    else:
        params, fit_info = calibrate_engine_params(panel_pre_test, ridge_alpha=args.alpha)

    adapter_tuning_summary: dict | None = None
    if args.tune_dev_adapters:
        from src.simulation.rollout import load_golden_events

        dev_events = load_golden_events()
        if args.dev_traces:
            trace_paths: dict[str, Path] = {}
            for spec in args.dev_traces:
                eid, raw_p = spec.split("=", 1)
                trace_paths[eid.strip()] = Path(raw_p.strip())
        else:
            trace_paths = {
                "2023_02_eu_ru_diesel_ban": PROJECT_ROOT / "reports" / "v1" / "day3_feb2023_qwen.jsonl",
                "2023_09_ru_diesel_ban": PROJECT_ROOT / "reports" / "v1" / "day3_sep2023_qwen.jsonl",
            }
        params, adapter_tuning_summary = tune_layer1_layer2_adapters(
            panel_pre_test, params, dev_events, trace_paths
        )

    oos = evaluate_standalone_oos(panel_pre_test, params, seasonal_norms=seasonal_norms)

    report = CalibrationReport(
        train_start=str(fit_info["train_start"]),
        train_end=str(fit_info["train_end"]),
        train_rows_used=int(fit_info["train_rows_used"]),
        train_rows_excluded_outliers=int(fit_info["train_rows_excluded_outliers"]),
        val_start=str(oos["val_start"]),
        val_end=str(oos["val_end"]),
        val_rows=int(oos["val_rows"]),
        ridge_alpha=args.alpha,
        oos_1w_wti_ret_rmse=float(oos["oos_1w_wti_ret_rmse"]),
        oos_1w_wti_ret_corr=float(oos["oos_1w_wti_ret_corr"]),
        oos_1w_wti_dir_acc=float(oos["oos_1w_wti_dir_acc"]),
        oos_1w_crack_change_rmse=float(oos["oos_1w_crack_change_rmse"]),
        oos_1w_crack_change_corr=float(oos["oos_1w_crack_change_corr"]),
        oos_8w_windows=int(oos["oos_8w_windows"]),
        oos_8w_wti_price_rmse=float(oos["oos_8w_wti_price_rmse"]),
        oos_8w_crack_price_rmse=float(oos["oos_8w_crack_price_rmse"]),
        oos_8w_max_wti_price=float(oos["oos_8w_max_wti_price"]),
        oos_8w_min_wti_price=float(oos["oos_8w_min_wti_price"]),
        oos_8w_all_finite=bool(oos["oos_8w_all_finite"]),
    )

    metadata: dict = {
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v2" if args.v2 else "v1",
        "note": "Fitted strictly on 2010-2021; standalone OOS validated on 2022-2024; 2025-2026 untouched.",
        "calibration_report": asdict(report),
        "oos_8w_crack_price_rmse_2023_2024": float(oos["oos_8w_crack_price_rmse_2023_2024"]),
    }
    if adapter_tuning_summary is not None:
        metadata["dev_adapter_tuning"] = adapter_tuning_summary

    params.to_yaml(out_path, metadata=metadata)

    logger.info("Saved calibrated Layer 1 parameters to %s", out_path)
    output_payload: dict = {"params": params.model_dump(), "report": asdict(report)}
    if adapter_tuning_summary is not None:
        output_payload["dev_adapter_tuning"] = adapter_tuning_summary
    print(json.dumps(output_payload, indent=2))


if __name__ == "__main__":
    main()

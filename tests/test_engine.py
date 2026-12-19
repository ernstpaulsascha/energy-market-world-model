"""Unit tests for Layer 1 ExplicitMarketEngine and Ridge calibration."""

from datetime import date
from pathlib import Path

import math
import pandas as pd

from src.engine.calibrate import (
    calibrate_engine_params,
    calibrate_engine_v2_params,
    evaluate_standalone_oos,
)
from src.engine.market_engine import (
    DEFAULT_ENGINE_V2_YAML,
    DEFAULT_ENGINE_YAML,
    DEFAULT_SEASONAL_NORMS_YAML,
    EngineParams,
    ExplicitMarketEngine,
    SeasonalNorms,
    iso_week_key,
)
from src.schemas import COTNetPositions, MarketState, TraderAction, TraderPersonaConfig


def _base_state(
    *,
    wti_price: float = 80.0,
    crack_spread: float = 30.0,
    distillate_inv_z: float = 0.0,
    refinery_util: float = 88.3,
    realized_vol: float = 0.28,
) -> MarketState:
    return MarketState(
        week_date=date(2023, 2, 3),
        wti_price=wti_price,
        ulsd_price=wti_price + crack_spread,
        crack_spread=crack_spread,
        distillate_inv_z=distillate_inv_z,
        refinery_util=refinery_util,
        realized_vol=realized_vol,
        cot_net_by_group=COTNetPositions(
            producer=-120_000.0,
            swap_dealer=-180_000.0,
            managed_money=210_000.0,
        ),
    )


def test_exact_physical_inventory_conservation_and_price_identity() -> None:
    engine = ExplicitMarketEngine(params=EngineParams(), enforce_constraints=True)
    state = _base_state()

    next_state, diag = engine.step(state, net_supply_shock_mbd=-1.0)

    assert not diag.inventory_clamped
    assert math.isclose(diag.conservation_residual_kbbl, 0.0, abs_tol=1e-6)
    expected_next = (
        diag.prev_stocks_kbbl
        + diag.production_kbbl
        + diag.supply_shock_kbbl
        - diag.demand_kbbl
        - diag.exports_kbbl
    )
    assert math.isclose(diag.next_stocks_kbbl, expected_next, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(next_state.ulsd_price - next_state.wti_price, next_state.crack_spread, abs_tol=1e-3)
    assert next_state.week_date == date(2023, 2, 10)


def test_hard_physical_bounds_when_constraints_enabled() -> None:
    params = EngineParams()
    engine = ExplicitMarketEngine(params=params, enforce_constraints=True)

    # Extreme refinery util & extreme supply loss should stay inside hard physical bounds
    state = _base_state(crack_spread=95.0, distillate_inv_z=-3.5, refinery_util=98.0)
    next_state, diag = engine.step(state, net_supply_shock_mbd=-20.0)

    assert params.min_refinery_util_pct <= next_state.refinery_util <= params.max_refinery_util_pct
    assert diag.next_stocks_kbbl >= params.min_distillate_stocks_kbbl
    assert diag.inventory_clamped
    assert abs(diag.wti_log_return) <= params.max_weekly_wti_log_return + 1e-9


def test_var_volatility_stop_forces_liquidation_and_amplifies_selloff() -> None:
    cta_persona = TraderPersonaConfig(
        persona_id="cta_trend_1",
        name="Trend CTA",
        cot_group="managed_money",
        mandate="Momentum following with strict VaR stop.",
        risk_budget=2.0,
        var_limit=0.05,  # tight 99% weekly VaR limit
        horizon_weeks=4,
    )
    # High realized vol (0.70 annual -> ~0.097 weekly -> 99% VaR of 1.0 pos is ~0.226 >> 0.05)
    high_vol_state = _base_state(realized_vol=0.70)
    # CTA tries to hold flat (delta = 0) while already crowded long (+0.95)
    hold_action = [
        TraderAction(
            persona_id="cta_trend_1",
            cot_group="managed_money",
            rationale="Holding existing long position.",
            target_position_delta=0.0,
            conviction=1.0,
        )
    ]

    constrained = ExplicitMarketEngine(
        params=EngineParams(),
        enforce_constraints=True,
        trader_personas=[cta_persona],
        initial_positions={"cta_trend_1": 0.95},
    )
    unconstrained = ExplicitMarketEngine(
        params=EngineParams(),
        enforce_constraints=False,
        trader_personas=[cta_persona],
        initial_positions={"cta_trend_1": 0.95},
    )

    s_con, diag_con = constrained.step(high_vol_state, trader_actions=hold_action)
    s_unc, diag_unc = unconstrained.step(high_vol_state, trader_actions=hold_action)

    assert "cta_trend_1" in diag_con.var_clipped_personas
    assert diag_con.forced_liquidation_by_group["managed_money"] < 0.0
    assert constrained.trader_book["cta_trend_1"].position < 0.95
    # Forced Managed Money liquidation pushes WTI lower than unconstrained hold
    assert s_con.wti_price < s_unc.wti_price
    assert diag_unc.var_clipped_personas == []


def test_monotonicity_and_inventory_tightness_nonlinearity() -> None:
    engine = ExplicitMarketEngine(params=EngineParams(), enforce_constraints=True)
    base = _base_state(distillate_inv_z=0.0)

    # 1. Monotonicity across shock sizes (-0.5, -1.5, -3.0 mb/d)
    s_small, _ = engine.step(base, net_supply_shock_mbd=-0.5)
    s_med, _ = engine.step(base, net_supply_shock_mbd=-1.5)
    s_large, _ = engine.step(base, net_supply_shock_mbd=-3.0)

    assert base.wti_price < s_small.wti_price < s_med.wti_price < s_large.wti_price
    assert s_small.crack_spread < s_med.crack_spread < s_large.crack_spread

    # 2. Inventory tightness nonlinearity (-1.5 sigma vs +1.5 sigma)
    tight_state = _base_state(distillate_inv_z=-1.5)
    ample_state = _base_state(distillate_inv_z=+1.5)

    _, d_tight = engine.step(tight_state, net_supply_shock_mbd=-1.5)
    _, d_ample = engine.step(ample_state, net_supply_shock_mbd=-1.5)

    assert d_tight.tightness_multiplier > d_ample.tightness_multiplier
    assert d_tight.wti_log_return > d_ample.wti_log_return
    assert d_tight.crack_change > d_ample.crack_change


def test_eight_week_standalone_stability() -> None:
    params = EngineParams.from_yaml(DEFAULT_ENGINE_YAML) if DEFAULT_ENGINE_YAML.exists() else EngineParams()
    engine = ExplicitMarketEngine(params=params, enforce_constraints=True)

    state = _base_state(wti_price=85.0, crack_spread=40.0, distillate_inv_z=-1.2, realized_vol=0.35)
    stocks = engine.stocks_from_z(state.distillate_inv_z)

    for week in range(8):
        shock = -1.2 if week < 4 else 0.0
        state, diag = engine.step(state, net_supply_shock_mbd=shock, stocks_kbbl=stocks)
        stocks = diag.next_stocks_kbbl
        assert math.isfinite(state.wti_price) and 10.0 < state.wti_price < 500.0
        assert math.isfinite(state.ulsd_price) and 15.0 < state.ulsd_price < 700.0
        assert params.min_crack_spread_usd <= state.crack_spread <= params.max_crack_spread_usd
        assert 0.0 <= state.realized_vol < 5.0


def test_calibration_on_real_panel_if_present() -> None:
    panel_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "weekly_panel.parquet"
    if not panel_path.exists():
        return

    panel = pd.read_parquet(panel_path)
    pre_test = panel[panel["week_date"] <= "2024-12-31"].copy()
    params, fit_info = calibrate_engine_params(pre_test)
    oos = evaluate_standalone_oos(pre_test, params)

    assert fit_info["train_end"] <= "2021-12-31"
    assert params.lambda_mm_wti > 0.0  # Managed Money buying lifts WTI
    assert params.beta_inv_crack < 0.0  # Inventory draw widens diesel crack
    assert oos["oos_8w_all_finite"] is True
    assert oos["oos_1w_wti_ret_corr"] > 0.25  # Historical COT flows track OOS WTI returns well
    assert 20.0 < float(oos["oos_8w_min_wti_price"]) < float(oos["oos_8w_max_wti_price"]) < 250.0


def test_v2_seasonal_exact_conservation_and_zero_phantom_drift_all_quarters() -> None:
    """Layer 1 v2 must keep exact conservation (residual == 0.0) and |drift| <= 0.25σ across all 4 quarters."""
    if not (DEFAULT_ENGINE_V2_YAML.exists() and DEFAULT_SEASONAL_NORMS_YAML.exists()):
        return

    params = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
    norms = SeasonalNorms.from_yaml(DEFAULT_SEASONAL_NORMS_YAML)
    engine = ExplicitMarketEngine(params=params, enforce_constraints=True, seasonal_norms=norms)

    quarter_starts = (
        date(2023, 1, 13),   # Q1 winter draw / spring turnaround entry
        date(2023, 4, 14),   # Q2 spring turnaround exit
        date(2023, 7, 14),   # Q3 high-utilization summer peak
        date(2023, 10, 13),  # Q4 autumn harvest / heating build
    )

    for start_dt in quarter_starts:
        wk0 = iso_week_key(start_dt)
        state = MarketState(
            week_date=start_dt,
            wti_price=params.reference_wti_price,
            ulsd_price=params.reference_wti_price + norms.crack_spread_usd[wk0],
            crack_spread=norms.crack_spread_usd[wk0],
            distillate_inv_z=0.0,
            refinery_util=norms.refinery_util_pct[wk0],
            realized_vol=0.25,
            cot_net_by_group=COTNetPositions(producer=-100_000.0, swap_dealer=-150_000.0, managed_money=180_000.0),
        )
        stocks = engine.stocks_from_z(state.distillate_inv_z, week_date=start_dt)
        max_abs_drift = 0.0
        for _ in range(8):
            state, diag = engine.step(state, net_supply_shock_mbd=0.0, stocks_kbbl=stocks)
            stocks = diag.next_stocks_kbbl
            assert not diag.inventory_clamped
            assert math.isclose(diag.conservation_residual_kbbl, 0.0, abs_tol=1e-6)
            expected_next = (
                diag.prev_stocks_kbbl
                + diag.production_kbbl
                + diag.supply_shock_kbbl
                - diag.demand_kbbl
                - diag.exports_kbbl
            )
            assert math.isclose(diag.next_stocks_kbbl, expected_next, rel_tol=1e-9, abs_tol=1e-6)
            max_abs_drift = max(max_abs_drift, abs(state.distillate_inv_z))

        assert max_abs_drift <= 0.25, f"Phantom drift {max_abs_drift:.3f}σ exceeded ±0.25σ starting {start_dt}"


def test_v2_crack_elastic_exports_and_shock_monotonicity() -> None:
    """Higher diesel cracks must lift US distillate exports; supply cuts must monotonically raise WTI & cracks."""
    if not (DEFAULT_ENGINE_V2_YAML.exists() and DEFAULT_SEASONAL_NORMS_YAML.exists()):
        return

    params = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
    norms = SeasonalNorms.from_yaml(DEFAULT_SEASONAL_NORMS_YAML)
    engine = ExplicitMarketEngine(params=params, enforce_constraints=True, seasonal_norms=norms)

    assert params.use_seasonality is True
    assert params.use_log_crack_ecm is True
    assert params.export_crack_elasticity > 0.0

    low_crk = _base_state(crack_spread=18.0)
    high_crk = _base_state(crack_spread=55.0)
    _, d_low = engine.step(low_crk, net_supply_shock_mbd=0.0)
    _, d_high = engine.step(high_crk, net_supply_shock_mbd=0.0)
    assert d_high.exports_kbbl > d_low.exports_kbbl

    # Monotonicity across supply cuts and tightness amplification
    base = _base_state(distillate_inv_z=0.0)
    s_small, _ = engine.step(base, net_supply_shock_mbd=-0.5)
    s_med, _ = engine.step(base, net_supply_shock_mbd=-1.5)
    s_large, _ = engine.step(base, net_supply_shock_mbd=-3.0)
    assert s_small.wti_price < s_med.wti_price < s_large.wti_price
    assert s_small.crack_spread < s_med.crack_spread < s_large.crack_spread

    _, d_tight = engine.step(_base_state(distillate_inv_z=-1.5), net_supply_shock_mbd=-1.5)
    _, d_ample = engine.step(_base_state(distillate_inv_z=+1.5), net_supply_shock_mbd=-1.5)
    assert d_tight.wti_log_return > d_ample.wti_log_return
    assert d_tight.crack_change > d_ample.crack_change


def test_v2_calibration_improves_standalone_oos_over_v1() -> None:
    panel_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "weekly_panel.parquet"
    if not panel_path.exists():
        return

    panel = pd.read_parquet(panel_path)
    pre_test = panel[panel["week_date"] <= "2024-12-31"].copy()

    v1_params, _ = calibrate_engine_params(pre_test)
    v1_oos = evaluate_standalone_oos(pre_test, v1_params)

    v2_params, v2_norms, fit_info = calibrate_engine_v2_params(pre_test)
    v2_oos = evaluate_standalone_oos(pre_test, v2_params, seasonal_norms=v2_norms)

    assert str(fit_info["train_end"]) <= "2021-12-31"
    assert float(v2_oos["oos_1w_wti_dir_acc"]) >= 0.72
    assert float(v2_oos["oos_1w_crack_change_corr"]) > 0.15
    assert float(v2_oos["oos_1w_crack_change_corr"]) > float(v1_oos["oos_1w_crack_change_corr"])
    assert float(v2_oos["oos_8w_crack_price_rmse"]) < float(v1_oos["oos_8w_crack_price_rmse"])
    assert v2_oos["oos_8w_all_finite"] is True


def test_commercial_hedge_rolloff_prevents_book_saturation() -> None:
    """10%/wk physical delivery roll-off decays maturing commercial shorts without decaying Managed Money."""
    hedger = TraderPersonaConfig(
        persona_id="hedger_producer_1",
        name="Producer Hedger",
        cot_group="producer",
        mandate="Delta-conditioned rolling hedger.",
        risk_budget=1.0,
        var_limit=0.16,
        horizon_weeks=12,
    )
    cta = TraderPersonaConfig(
        persona_id="mm_trend_cta_1",
        name="Trend CTA",
        cot_group="managed_money",
        mandate="Momentum fund.",
        risk_budget=1.5,
        var_limit=0.20,
        horizon_weeks=4,
    )
    params = EngineParams(commercial_hedge_rolloff=0.10)
    engine = ExplicitMarketEngine(
        params=params,
        enforce_constraints=True,
        trader_personas=[hedger, cta],
        initial_positions={"hedger_producer_1": -0.80, "mm_trend_cta_1": 0.60},
    )

    # Hold both flat (delta = 0): producer rolls off -0.80 -> -0.72 (+0.08 flow); CTA stays at +0.60
    hold_actions = [
        TraderAction(
            persona_id="hedger_producer_1",
            cot_group="producer",
            rationale="Hold.",
            target_position_delta=0.0,
            conviction=1.0,
        ),
        TraderAction(
            persona_id="mm_trend_cta_1",
            cot_group="managed_money",
            rationale="Hold.",
            target_position_delta=0.0,
            conviction=1.0,
        ),
    ]
    flows, _, _ = engine.process_trader_actions(hold_actions, realized_vol_annual=0.25)
    assert math.isclose(engine.trader_book["hedger_producer_1"].position, -0.72, abs_tol=1e-9)
    assert math.isclose(engine.trader_book["mm_trend_cta_1"].position, 0.60, abs_tol=1e-9)
    assert flows["producer"] > 0.0  # Maturing shorts rolling off create positive covering flow
    assert math.isclose(flows["managed_money"], 0.0, abs_tol=1e-9)

    # Repeated modest selling (-0.08/wk) stays strictly above -1.0 without book saturation
    sell_action = [
        TraderAction(
            persona_id="hedger_producer_1",
            cot_group="producer",
            rationale="Sell fresh hedge.",
            target_position_delta=-0.08,
            conviction=1.0,
        )
    ]
    for _ in range(12):
        engine.process_trader_actions(sell_action, realized_vol_annual=0.25)
    assert -0.85 < engine.trader_book["hedger_producer_1"].position < -0.70

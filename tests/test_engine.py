"""Unit tests for Layer 1 ExplicitMarketEngine and Ridge calibration."""

from datetime import date
from pathlib import Path

import math
import pandas as pd

from src.engine.calibrate import calibrate_engine_params, evaluate_standalone_oos
from src.engine.market_engine import DEFAULT_ENGINE_YAML, EngineParams, ExplicitMarketEngine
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

"""Layer 1: Explicit Market Clearing & Accounting Engine ("Game Engine").

Enforces:
  1. Exact physical distillate inventory conservation with hard refinery utilization
     and tank capacity bounds (disableable via enforce_constraints=False for Day 6 ablation).
  2. Per-trader position book with VaR volatility stops that force partial liquidation
     when realized volatility spikes (producing nonlinear VaR cascade dynamics).
  3. Compact, calibrated clearing equations for WTI log-return, ULSD diesel crack-spread
     change, and RiskMetrics EWMA volatility driven by inventory tightness, physical supply
     shocks (policy + Layer 2A national champions), and weighted CFTC COT group flows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas import COTGroup, COTNetPositions, MarketState, TraderAction, TraderPersonaConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE_YAML = PROJECT_ROOT / "configs" / "engine.yaml"
DEFAULT_ENGINE_V2_YAML = PROJECT_ROOT / "configs" / "engine_v2.yaml"
DEFAULT_SEASONAL_NORMS_YAML = PROJECT_ROOT / "configs" / "seasonal_norms.yaml"

VAR_Z_99 = 2.3263478740408408
WEEKS_PER_YEAR = 52.0
DAYS_PER_WEEK = 7.0
KBBL_PER_MB = 1000.0


def iso_week_key(d: date) -> int:
    """Map any calendar date to an ISO week index in 1..52 (merging rare week 53 into 52)."""
    return min(52, max(1, int(d.isocalendar().week)))


_SEASONAL_NORMS_CACHE: dict[tuple[Path, int], SeasonalNorms] = {}


class SeasonalNorms(BaseModel):
    """52-week smoothed seasonal reference profiles fitted strictly on 2010-2021."""

    model_config = ConfigDict(extra="forbid")

    distillate_stocks_kbbl: dict[int, float]
    refinery_util_pct: dict[int, float]
    distillate_supplied_kbd: dict[int, float]
    distillate_exports_kbd: dict[int, float]
    crack_spread_usd: dict[int, float]

    @field_validator(
        "distillate_stocks_kbbl",
        "refinery_util_pct",
        "distillate_supplied_kbd",
        "distillate_exports_kbd",
        "crack_spread_usd",
        mode="before",
    )
    @classmethod
    def _coerce_week_keys(cls, v: object) -> dict[int, float]:
        if not isinstance(v, Mapping):
            raise TypeError("Seasonal profile must be a mapping from ISO week (1..52) to float.")
        out = {int(k): float(val) for k, val in v.items()}
        missing = [w for w in range(1, 53) if w not in out]
        if missing:
            raise ValueError(f"Seasonal profile missing ISO weeks: {missing[:5]}")
        return out

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_SEASONAL_NORMS_YAML) -> SeasonalNorms:
        p = Path(path)
        cache_key = (p.resolve(), p.stat().st_mtime_ns)
        cached = _SEASONAL_NORMS_CACHE.get(cache_key)
        if cached is not None:
            return cached
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        norms_dict = raw.get("norms", raw)
        norms = cls.model_validate(norms_dict)
        _SEASONAL_NORMS_CACHE[cache_key] = norms
        return norms

    def to_yaml(self, path: Path | str, metadata: dict | None = None) -> None:
        payload: dict = {}
        if metadata:
            payload["metadata"] = metadata
        payload["norms"] = self.model_dump()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


class EngineParams(BaseModel):
    """Interpretable structural parameters for Layer 1 (persisted in configs/engine.yaml)."""

    model_config = ConfigDict(extra="forbid")

    # --- Physical inventory & refinery accounting (calibrated means/bounds on 2010-2021) ---
    seasonal_norm_stocks_kbbl: float = Field(default=138_978.0, gt=0.0)
    seasonal_std_stocks_kbbl: float = Field(default=14_888.0, gt=0.0)
    min_distillate_stocks_kbbl: float = Field(default=85_000.0, gt=0.0)
    max_distillate_stocks_kbbl: float = Field(default=200_000.0, gt=0.0)

    base_refinery_util_pct: float = Field(default=88.3, ge=0.0, le=100.0)
    min_refinery_util_pct: float = Field(default=55.0, ge=0.0, le=100.0)
    max_refinery_util_pct: float = Field(default=98.5, ge=0.0, le=100.0)
    max_weekly_util_step_pct: float = Field(default=1.5, gt=0.0)
    refinery_crack_elasticity: float = Field(default=0.025, ge=0.0)
    refinery_util_mean_reversion: float = Field(default=0.08, ge=0.0, le=1.0)

    base_distillate_demand_kbd: float = Field(default=3_868.0, gt=0.0)
    base_distillate_exports_kbd: float = Field(default=1_101.0, gt=0.0)
    demand_price_elasticity: float = Field(default=-0.08, le=0.0)
    global_to_us_distillate_share: float = Field(default=0.25, ge=0.0, le=1.0)

    # --- Reference market scales & Layer 1 <-> Layer 2 scaling adapters ---
    reference_wti_price: float = Field(default=72.0, gt=0.0)
    reference_crack_spread: float = Field(default=24.5, gt=0.0)
    reference_cot_oi: float = Field(default=2_238_550.0, gt=0.0)
    # Scaling adapter: how many COT contracts correspond to a full 1.0 risk-budget move
    trader_flow_contract_scale: float = Field(default=22_000.0, gt=0.0)
    shock_decay: float = Field(default=0.40, gt=0.0, le=1.0)
    champion_supply_scale: float = Field(default=0.30, ge=0.0, le=2.0)
    export_redirect_max_mitigation: float = Field(default=0.45, ge=0.0, le=0.9)

    # --- Calibrated WTI log-return clearing elasticities ---
    wti_intercept: float = Field(default=0.0)
    beta_inv_wti: float = Field(default=-0.015)
    beta_shock_wti: float = Field(default=0.018, ge=0.0)
    lambda_prod_wti: float = Field(default=-0.40)
    lambda_swap_wti: float = Field(default=-0.30)
    lambda_mm_wti: float = Field(default=1.40)

    # --- Calibrated ULSD crack-spread change ($/bbl) elasticities ---
    crack_intercept: float = Field(default=0.0)
    beta_mr_crack: float = Field(default=0.06, ge=0.0, le=1.0)
    beta_inv_crack: float = Field(default=-1.20)
    beta_shock_crack: float = Field(default=1.80, ge=0.0)
    lambda_mm_crack: float = Field(default=15.0)

    # --- Nonlinear tightness convexity & risk/stability bounds ---
    tightness_convexity: float = Field(default=0.30, ge=0.0, le=1.5)
    ewma_lambda: float = Field(default=0.94, gt=0.0, lt=1.0)
    max_weekly_wti_log_return: float = Field(default=0.30, gt=0.0)
    min_crack_spread_usd: float = Field(default=2.0, ge=0.0)
    max_crack_spread_usd: float = Field(default=150.0, gt=0.0)

    # --- Layer 1 v2 extensions (default False/0.0 to preserve frozen v1 configs/engine.yaml) ---
    use_seasonality: bool = Field(default=False)
    use_log_crack_ecm: bool = Field(default=False)
    export_crack_elasticity: float = Field(default=0.0, ge=0.0, le=1.0)
    refinery_log_crack_elasticity: float = Field(default=0.0, ge=0.0, le=5.0)
    crack_eq_intercept: float = Field(default=0.0)
    crack_eq_inv_z: float = Field(default=0.0)
    crack_eq_log_wti: float = Field(default=0.0)
    beta_seas_crack: float = Field(default=1.0, ge=0.0, le=2.0)
    beta_wti_ret_crack: float = Field(default=0.0)
    beta_shock_crack_log: float = Field(default=0.06, ge=0.0)
    max_weekly_crack_log_return: float = Field(default=0.40, gt=0.0)
    # Weekly physical delivery roll-off on commercial producer/refiner hedge books (0.0 in v1, ~0.10 in v2)
    commercial_hedge_rolloff: float = Field(default=0.0, ge=0.0, le=0.50)

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_ENGINE_YAML) -> EngineParams:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        params_dict = raw.get("params", raw)
        return cls.model_validate(params_dict)

    def to_yaml(self, path: Path | str, metadata: dict | None = None) -> None:
        payload: dict = {}
        if metadata:
            payload["metadata"] = metadata
        payload["params"] = self.model_dump()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


@dataclass
class TraderBookEntry:
    """Mutable per-persona position and risk limit tracked inside Layer 1."""

    persona_id: str
    cot_group: COTGroup
    risk_budget: float
    var_limit: float
    position: float = 0.0  # normalized position in [-1, 1] of risk_budget


@dataclass
class StepDiagnostics:
    """Audit record returned for every Layer 1 weekly transition."""

    prev_stocks_kbbl: float
    next_stocks_kbbl: float
    production_kbbl: float
    demand_kbbl: float
    exports_kbbl: float
    supply_shock_kbbl: float
    conservation_residual_kbbl: float
    inventory_clamped: bool
    tightness_multiplier: float
    wti_log_return: float
    crack_change: float
    realized_cot_flows: dict[COTGroup, float] = field(default_factory=dict)
    forced_liquidation_by_group: dict[COTGroup, float] = field(default_factory=dict)
    var_clipped_personas: list[str] = field(default_factory=list)


class ExplicitMarketEngine:
    """Layer 1 explicit physical & financial clearing engine."""

    def __init__(
        self,
        params: EngineParams | None = None,
        *,
        enforce_constraints: bool = True,
        trader_personas: list[TraderPersonaConfig] | None = None,
        initial_positions: Mapping[str, float] | None = None,
        seasonal_norms: SeasonalNorms | None = None,
    ) -> None:
        self.params = params or EngineParams()
        self.enforce_constraints = enforce_constraints
        if seasonal_norms is not None:
            self.seasonal_norms: SeasonalNorms | None = seasonal_norms
        elif self.params.use_seasonality and DEFAULT_SEASONAL_NORMS_YAML.exists():
            self.seasonal_norms = SeasonalNorms.from_yaml(DEFAULT_SEASONAL_NORMS_YAML)
        else:
            self.seasonal_norms = None
        self.trader_book: dict[str, TraderBookEntry] = {}
        if trader_personas:
            self.reset_trader_book(trader_personas, initial_positions=initial_positions)

    def reset_trader_book(
        self,
        trader_personas: list[TraderPersonaConfig],
        initial_positions: Mapping[str, float] | None = None,
    ) -> None:
        """Initialize or reset the per-trader position book before a rollout."""
        init_pos = initial_positions or {}
        self.trader_book = {
            p.persona_id: TraderBookEntry(
                persona_id=p.persona_id,
                cot_group=p.cot_group,
                risk_budget=p.risk_budget,
                var_limit=p.var_limit,
                position=float(max(-1.0, min(1.0, init_pos.get(p.persona_id, 0.0)))),
            )
            for p in trader_personas
        }

    def stocks_from_z(self, distillate_inv_z: float, week_date: date | None = None) -> float:
        p = self.params
        if self.seasonal_norms is not None and p.use_seasonality and week_date is not None:
            norm = self.seasonal_norms.distillate_stocks_kbbl[iso_week_key(week_date)]
        else:
            norm = p.seasonal_norm_stocks_kbbl
        return norm + distillate_inv_z * p.seasonal_std_stocks_kbbl

    def z_from_stocks(self, stocks_kbbl: float, week_date: date | None = None) -> float:
        p = self.params
        if self.seasonal_norms is not None and p.use_seasonality and week_date is not None:
            norm = self.seasonal_norms.distillate_stocks_kbbl[iso_week_key(week_date)]
        else:
            norm = p.seasonal_norm_stocks_kbbl
        return (stocks_kbbl - norm) / p.seasonal_std_stocks_kbbl

    def tightness_multiplier(self, distillate_inv_z: float) -> float:
        """Nonlinear storage-tightness amplification factor m(z_t) > 0."""
        if not self.enforce_constraints:
            return 1.0
        clipped_z = max(-3.0, min(3.0, float(distillate_inv_z)))
        return math.exp(-self.params.tightness_convexity * clipped_z)

    def max_var_position(self, var_limit: float, realized_vol_annual: float) -> float:
        """Maximum permissible |position| in [0, 1] under 99% weekly VaR constraint."""
        weekly_vol = max(realized_vol_annual / math.sqrt(WEEKS_PER_YEAR), 1e-4)
        max_pos = var_limit / (weekly_vol * VAR_Z_99)
        return max(0.0, min(1.0, max_pos))

    def process_trader_actions(
        self,
        trader_actions: list[TraderAction],
        realized_vol_annual: float,
    ) -> tuple[dict[COTGroup, float], dict[COTGroup, float], list[str]]:
        """Update per-trader book, enforce VaR stops, and aggregate COT contract flows.

        Returns:
            realized_flows: Net weekly contract flow delta by COT group.
            forced_liquidations: Portion of contract flow caused by VaR clipping/forced stops.
            clipped_personas: Persona IDs whose position was constrained by VaR this step.
        """
        realized_flows: dict[COTGroup, float] = {
            "producer": 0.0,
            "swap_dealer": 0.0,
            "managed_money": 0.0,
        }
        forced_liq: dict[COTGroup, float] = {
            "producer": 0.0,
            "swap_dealer": 0.0,
            "managed_money": 0.0,
        }
        clipped_personas: list[str] = []
        actions_by_id = {a.persona_id: a for a in trader_actions}

        # Ensure any ad-hoc trader action not yet in the book gets a default entry
        for action in trader_actions:
            if action.persona_id not in self.trader_book:
                self.trader_book[action.persona_id] = TraderBookEntry(
                    persona_id=action.persona_id,
                    cot_group=action.cot_group,
                    risk_budget=1.0,
                    var_limit=0.10,
                    position=0.0,
                )

        # Process every tracked trader (including silent ones who may still be VaR-stopped!)
        for persona_id, entry in self.trader_book.items():
            action = actions_by_id.get(persona_id)
            raw_delta = (action.target_position_delta * action.conviction) if action is not None else 0.0
            prev_pos = entry.position
            # Commercial hedgers experience weekly physical delivery roll-off on maturing hedges
            if entry.cot_group == "producer" and self.params.commercial_hedge_rolloff > 0.0:
                effective_prev_pos = prev_pos * (1.0 - self.params.commercial_hedge_rolloff)
            else:
                effective_prev_pos = prev_pos

            if self.enforce_constraints:
                desired_pos = max(-1.0, min(1.0, effective_prev_pos + raw_delta))
                var_cap = self.max_var_position(entry.var_limit, realized_vol_annual)
                if abs(desired_pos) > var_cap:
                    new_pos = math.copysign(var_cap, desired_pos)
                    clipped_personas.append(persona_id)
                else:
                    new_pos = desired_pos
            else:
                desired_pos = effective_prev_pos + raw_delta
                new_pos = desired_pos

            realized_delta_norm = new_pos - prev_pos
            forced_delta_norm = new_pos - desired_pos
            entry.position = new_pos

            scale = entry.risk_budget * self.params.trader_flow_contract_scale
            realized_flows[entry.cot_group] += realized_delta_norm * scale
            if forced_delta_norm != 0.0:
                forced_liq[entry.cot_group] += forced_delta_norm * scale

        return realized_flows, forced_liq, clipped_personas

    def step(
        self,
        state: MarketState,
        *,
        net_supply_shock_mbd: float = 0.0,
        trader_actions: list[TraderAction] | None = None,
        exogenous_cot_flows: Mapping[COTGroup, float] | None = None,
        stocks_kbbl: float | None = None,
        cot_total_oi: float | None = None,
    ) -> tuple[MarketState, StepDiagnostics]:
        """Advance the market state by exactly 1 week with physical & VaR accounting.

        Supply-shock convention:
            net_supply_shock_mbd < 0 means a supply disruption / export ban / OPEC cut.
            net_supply_shock_mbd > 0 means a supply expansion / SPR release.

        Order-flow convention:
            Provide either `trader_actions` (coupled Layer 2B rollout) or
            `exogenous_cot_flows` (standalone historical validation on 2022-2024).
        """
        p = self.params

        # ------------------------------------------------------------------
        # 1. Exact Physical Inventory Balance & Refinery Utilization
        # ------------------------------------------------------------------
        next_week_date = state.week_date + timedelta(days=7)
        use_seas = bool(p.use_seasonality and self.seasonal_norms is not None)
        prev_stocks = (
            float(stocks_kbbl)
            if stocks_kbbl is not None
            else self.stocks_from_z(state.distillate_inv_z, week_date=state.week_date)
        )

        if use_seas:
            assert self.seasonal_norms is not None
            wk_curr = iso_week_key(state.week_date)
            wk_next = iso_week_key(next_week_date)
            s_stocks_curr = self.seasonal_norms.distillate_stocks_kbbl[wk_curr]
            s_stocks_next = self.seasonal_norms.distillate_stocks_kbbl[wk_next]
            s_util_curr = self.seasonal_norms.refinery_util_pct[wk_curr]
            s_util_next = self.seasonal_norms.refinery_util_pct[wk_next]
            s_dem_curr = self.seasonal_norms.distillate_supplied_kbd[wk_curr]
            s_exp_curr = self.seasonal_norms.distillate_exports_kbd[wk_curr]
            s_crk_curr = self.seasonal_norms.crack_spread_usd[wk_curr]
            s_crk_next = self.seasonal_norms.crack_spread_usd[wk_next]

            # Refinery utilization follows seasonal turnaround schedule + anomaly reversion + log-crack incentive
            u_anom = state.refinery_util - s_util_curr
            next_u_anom = (1.0 - p.refinery_util_mean_reversion) * u_anom + (
                p.refinery_log_crack_elasticity * math.log(max(state.crack_spread / max(s_crk_curr, 1.0), 0.2))
            )
            raw_util_delta = (s_util_next + next_u_anom) - state.refinery_util
            if self.enforce_constraints:
                util_delta = max(-p.max_weekly_util_step_pct, min(p.max_weekly_util_step_pct, raw_util_delta))
                next_util = max(p.min_refinery_util_pct, min(p.max_refinery_util_pct, state.refinery_util + util_delta))
            else:
                next_util = max(0.0, min(100.0, state.refinery_util + raw_util_delta))

            # Equilibrium seasonal production absorbs normal weekly seasonal stock build/draw (zero phantom drift)
            eq_seasonal_build_kbd = (s_stocks_next - s_stocks_curr) / DAYS_PER_WEEK
            base_prod_kbd = max(0.0, s_dem_curr + s_exp_curr + eq_seasonal_build_kbd)
            prod_kbd = max(0.0, base_prod_kbd * (next_util / max(s_util_next, 1e-6)))

            # Price-responsive demand & crack-elastic US distillate exports
            ref_ulsd = p.reference_wti_price + s_crk_curr
            price_ratio = max(state.ulsd_price / max(ref_ulsd, 1.0), 0.2)
            demand_kbd = s_dem_curr * (price_ratio ** p.demand_price_elasticity)
            crack_ratio = max(state.crack_spread / max(s_crk_curr, 1.0), 0.2)
            exports_kbd = s_exp_curr * (crack_ratio ** p.export_crack_elasticity)
        else:
            s_stocks_curr = p.seasonal_norm_stocks_kbbl
            s_stocks_next = p.seasonal_norm_stocks_kbbl
            s_crk_curr = p.reference_crack_spread
            s_crk_next = p.reference_crack_spread

            # v1 path: Refinery utilization responds smoothly to crack-spread incentives with annual mean reversion
            raw_util_delta = (
                p.refinery_crack_elasticity * (state.crack_spread - p.reference_crack_spread)
                + p.refinery_util_mean_reversion * (p.base_refinery_util_pct - state.refinery_util)
            )
            if self.enforce_constraints:
                util_delta = max(-p.max_weekly_util_step_pct, min(p.max_weekly_util_step_pct, raw_util_delta))
                next_util = max(p.min_refinery_util_pct, min(p.max_refinery_util_pct, state.refinery_util + util_delta))
            else:
                next_util = max(0.0, min(100.0, state.refinery_util + raw_util_delta))

            # Exact weekly physical flows (in thousand barrels, kbbl = kb/d * 7)
            base_prod_kbd = p.base_distillate_demand_kbd + p.base_distillate_exports_kbd
            prod_kbd = base_prod_kbd * (next_util / p.base_refinery_util_pct)

            # Price-responsive weekly US distillate demand & optional crack-elastic exports
            ref_ulsd = p.reference_wti_price + p.reference_crack_spread
            price_ratio = max(state.ulsd_price / ref_ulsd, 0.2)
            demand_kbd = p.base_distillate_demand_kbd * (price_ratio ** p.demand_price_elasticity)
            crack_ratio = max(state.crack_spread / max(p.reference_crack_spread, 1.0), 0.2)
            exports_kbd = p.base_distillate_exports_kbd * (crack_ratio ** p.export_crack_elasticity)

        prod_kbbl = prod_kbd * DAYS_PER_WEEK
        demand_kbbl = demand_kbd * DAYS_PER_WEEK
        exports_kbbl = exports_kbd * DAYS_PER_WEEK
        supply_shock_kbbl = (
            float(net_supply_shock_mbd) * KBBL_PER_MB * p.global_to_us_distillate_share * DAYS_PER_WEEK
        )

        unclamped_next_stocks = prev_stocks + prod_kbbl + supply_shock_kbbl - demand_kbbl - exports_kbbl
        inventory_clamped = False
        if self.enforce_constraints:
            next_stocks = max(
                p.min_distillate_stocks_kbbl,
                min(p.max_distillate_stocks_kbbl, unclamped_next_stocks),
            )
            inventory_clamped = not math.isclose(next_stocks, unclamped_next_stocks, rel_tol=0.0, abs_tol=1e-9)
        else:
            next_stocks = unclamped_next_stocks

        # Conservation residual is 0.0 whenever inside physical storage bounds
        conservation_residual = next_stocks - (
            prev_stocks + prod_kbbl + supply_shock_kbbl - demand_kbbl - exports_kbbl
        )

        if use_seas:
            delta_inv_z = ((next_stocks - prev_stocks) - (s_stocks_next - s_stocks_curr)) / p.seasonal_std_stocks_kbbl
            next_inv_z = state.distillate_inv_z + delta_inv_z
        else:
            next_inv_z = self.z_from_stocks(next_stocks)
            delta_inv_z = next_inv_z - state.distillate_inv_z

        # ------------------------------------------------------------------
        # 2. COT Trader Flows & VaR Volatility Stops
        # ------------------------------------------------------------------
        if exogenous_cot_flows is not None:
            realized_flows: dict[COTGroup, float] = {
                "producer": float(exogenous_cot_flows.get("producer", 0.0)),
                "swap_dealer": float(exogenous_cot_flows.get("swap_dealer", 0.0)),
                "managed_money": float(exogenous_cot_flows.get("managed_money", 0.0)),
            }
            forced_liq: dict[COTGroup, float] = {
                "producer": 0.0,
                "swap_dealer": 0.0,
                "managed_money": 0.0,
            }
            clipped_personas: list[str] = []
        else:
            realized_flows, forced_liq, clipped_personas = self.process_trader_actions(
                trader_actions or [],
                realized_vol_annual=state.realized_vol,
            )

        oi = float(cot_total_oi) if (cot_total_oi is not None and cot_total_oi > 0) else p.reference_cot_oi
        f_prod = realized_flows["producer"] / oi
        f_swap = realized_flows["swap_dealer"] / oi
        f_mm = realized_flows["managed_money"] / oi

        next_cot = COTNetPositions(
            producer=state.cot_net_by_group.producer + realized_flows["producer"],
            swap_dealer=state.cot_net_by_group.swap_dealer + realized_flows["swap_dealer"],
            managed_money=state.cot_net_by_group.managed_money + realized_flows["managed_money"],
        )

        # ------------------------------------------------------------------
        # 3. Price, Crack-Spread & EWMA Volatility Clearing
        # ------------------------------------------------------------------
        tight_mult = self.tightness_multiplier(state.distillate_inv_z)
        shortage_mbd = -float(net_supply_shock_mbd)  # positive when supply is cut

        raw_wti_ret = (
            p.wti_intercept
            + p.beta_inv_wti * delta_inv_z
            + p.beta_shock_wti * tight_mult * shortage_mbd
            + p.lambda_prod_wti * f_prod
            + p.lambda_swap_wti * f_swap
            + p.lambda_mm_wti * f_mm
        )
        if self.enforce_constraints:
            wti_ret = max(-p.max_weekly_wti_log_return, min(p.max_weekly_wti_log_return, raw_wti_ret))
        else:
            wti_ret = raw_wti_ret

        next_wti = state.wti_price * math.exp(wti_ret)

        if p.use_log_crack_ecm:
            # Working-Curve log-crack equilibrium + seasonal cycle + short-run WTI passthrough
            curr_crack_safe = max(state.crack_spread, 1.0)
            eq_log_crack = (
                math.log(max(s_crk_curr, 1.0))
                + p.crack_eq_intercept
                + p.crack_eq_inv_z * state.distillate_inv_z
                + p.crack_eq_log_wti * math.log(max(state.wti_price, 1.0) / p.reference_wti_price)
            )
            ecm_gap = eq_log_crack - math.log(curr_crack_safe)
            seas_log_step = math.log(max(s_crk_next, 1.0) / max(s_crk_curr, 1.0))
            raw_crack_log_ret = (
                p.crack_intercept
                + p.beta_mr_crack * ecm_gap
                + p.beta_seas_crack * seas_log_step
                + p.beta_inv_crack * delta_inv_z
                + p.beta_wti_ret_crack * wti_ret
                + p.lambda_mm_crack * f_mm
                + p.beta_shock_crack_log * tight_mult * shortage_mbd
            )
            if self.enforce_constraints:
                crack_log_ret = max(
                    -p.max_weekly_crack_log_return,
                    min(p.max_weekly_crack_log_return, raw_crack_log_ret),
                )
                next_crack = max(
                    p.min_crack_spread_usd,
                    min(p.max_crack_spread_usd, curr_crack_safe * math.exp(crack_log_ret)),
                )
            else:
                crack_log_ret = max(-2.0, min(2.0, raw_crack_log_ret))
                next_crack = curr_crack_safe * math.exp(crack_log_ret)
        else:
            raw_crack_change = (
                p.crack_intercept
                + p.beta_mr_crack * (p.reference_crack_spread - state.crack_spread)
                + p.beta_inv_crack * delta_inv_z
                + p.beta_shock_crack * tight_mult * shortage_mbd
                + p.lambda_mm_crack * f_mm
            )
            if self.enforce_constraints:
                next_crack = max(
                    p.min_crack_spread_usd,
                    min(p.max_crack_spread_usd, state.crack_spread + raw_crack_change),
                )
            else:
                next_crack = state.crack_spread + raw_crack_change

        actual_crack_change = next_crack - state.crack_spread
        next_ulsd = max(1e-3, next_wti + next_crack)
        # Ensure exact schema identity crack_spread == ulsd_price - wti_price even if unconstrained
        actual_crack = next_ulsd - next_wti

        # RiskMetrics EWMA annualized volatility update
        prev_weekly_var = (state.realized_vol ** 2) / WEEKS_PER_YEAR
        next_weekly_var = p.ewma_lambda * prev_weekly_var + (1.0 - p.ewma_lambda) * (wti_ret ** 2)
        next_vol = math.sqrt(max(0.0, next_weekly_var * WEEKS_PER_YEAR))

        next_state = MarketState(
            week_date=next_week_date,
            wti_price=round(next_wti, 4),
            ulsd_price=round(next_ulsd, 4),
            crack_spread=round(actual_crack, 4),
            distillate_inv_z=round(next_inv_z, 4),
            refinery_util=round(next_util, 3),
            realized_vol=round(next_vol, 5),
            cot_net_by_group=next_cot,
        )

        diag = StepDiagnostics(
            prev_stocks_kbbl=prev_stocks,
            next_stocks_kbbl=next_stocks,
            production_kbbl=prod_kbbl,
            demand_kbbl=demand_kbbl,
            exports_kbbl=exports_kbbl,
            supply_shock_kbbl=supply_shock_kbbl,
            conservation_residual_kbbl=conservation_residual,
            inventory_clamped=inventory_clamped,
            tightness_multiplier=tight_mult,
            wti_log_return=wti_ret,
            crack_change=actual_crack_change,
            realized_cot_flows=realized_flows,
            forced_liquidation_by_group=forced_liq,
            var_clipped_personas=clipped_personas,
        )
        return next_state, diag

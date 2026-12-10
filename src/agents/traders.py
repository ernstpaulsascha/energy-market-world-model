"""Layer 2B: Heterogeneous CFTC COT Trader Population (6 personas).

Loads trader persona specs from configs/traders.yaml, maintains a 4-week rolling
memory of market states, weekly realized PnL, VaR-stop feedback, and prior
actions/reflections, queries the LLM for weekly bounded positioning deltas,
and provides category flow aggregation utilities.
"""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml

from src.agents.champions import ANONYMIZED_ACTOR_LABELS
from src.llm.client import LLMClient
from src.schemas import (
    COTGroup,
    ChampionAction,
    MarketState,
    PolicyEvent,
    RolloutMode,
    TraderAction,
    TraderPersonaConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRADERS_YAML = PROJECT_ROOT / "configs" / "traders.yaml"
DEFAULT_TRADERS_V2_YAML = PROJECT_ROOT / "configs" / "traders_v2.yaml"


@dataclass(frozen=True)
class COTPositionStats:
    """Mean and standard deviation of CFTC COT net positions fitted strictly on 2010-2021."""

    producer_mean: float = -186_538.1
    producer_std: float = 112_156.0
    swap_dealer_mean: float = -200_875.7
    swap_dealer_std: float = 202_924.2
    managed_money_mean: float = 240_366.5
    managed_money_std: float = 107_463.8


# Exact 2010-2021 CFTC combined (WTI + ULSD) net-position normalization stats (zero post-2021 leakage)
DEFAULT_COT_POSITION_STATS_2010_2021 = COTPositionStats()

# Strictly 2010-2021 (|ts| < 0.25 outlier-filtered) Working-curve convenience-yield regression
# predicting (C1 - C4) / C4 from (1, distillate_inv_z, wti_4w_return, wti_12w_return).
# Validated OOS on 2022-2024: r = 0.581, 76.7% backwardation/contango sign accuracy.
# Used post-April-2024 where EIA officially discontinued NYMEX RCLC1/RCLC4 tracking.
TERM_STRUCTURE_PROXY_COEFS_2010_2021: tuple[float, float, float, float] = (
    -0.01187,  # intercept
    -0.01406,  # distillate_inv_z (tight stocks -> backwardation)
    +0.00469,  # wti_4w_return
    +0.01367,  # wti_12w_return
)


def estimate_storage_implied_term_structure(
    *,
    distillate_inv_z: float,
    wti_4w_return: float,
    wti_12w_return: float,
) -> float:
    """Estimate WTI 1m-4m futures slope (C1-C4)/C4 from 2010-2021 Working-curve storage model."""
    b0, b_z, b_4w, b_12w = TERM_STRUCTURE_PROXY_COEFS_2010_2021
    est = b0 + b_z * float(distillate_inv_z) + b_4w * float(wti_4w_return) + b_12w * float(wti_12w_return)
    return max(-0.15, min(0.15, est))


def compute_cot_position_stats(panel: Any, *, train_end: str = "2021-12-31") -> COTPositionStats:
    """Fit CFTC COT net-position mean/std strictly on panel rows <= train_end (2010-2021)."""
    import pandas as pd

    train = panel[panel["week_date"] <= pd.Timestamp(train_end)]
    if len(train) < 52:
        raise ValueError(f"Insufficient rows ({len(train)}) to fit COT stats up to {train_end}.")
    return COTPositionStats(
        producer_mean=float(train["cot_producer_net"].mean()),
        producer_std=max(1.0, float(train["cot_producer_net"].std())),
        swap_dealer_mean=float(train["cot_swap_dealer_net"].mean()),
        swap_dealer_std=max(1.0, float(train["cot_swap_dealer_net"].std())),
        managed_money_mean=float(train["cot_managed_money_net"].mean()),
        managed_money_std=max(1.0, float(train["cot_managed_money_net"].std())),
    )


def infer_initial_trader_positions(
    state: MarketState,
    panel_stats: COTPositionStats | Mapping[str, tuple[float, float]] | None = None,
    *,
    personas: list[TraderPersonaConfig] | None = None,
    bound: float = 0.85,
) -> dict[str, float]:
    """Map strictly pre-event CFTC COT net-position z-scores into bounded starting books in [-0.85, +0.85].

    Uses 2010-2021 normalization statistics so historical crowded-long / washed-out positioning
    initializes realistic Layer 2B trader books and VaR sensitivity with zero future leakage.
    """
    if isinstance(panel_stats, Mapping):
        p_mean, p_std = panel_stats["producer"]
        s_mean, s_std = panel_stats["swap_dealer"]
        m_mean, m_std = panel_stats["managed_money"]
        stats = COTPositionStats(
            producer_mean=float(p_mean),
            producer_std=max(1.0, float(p_std)),
            swap_dealer_mean=float(s_mean),
            swap_dealer_std=max(1.0, float(s_std)),
            managed_money_mean=float(m_mean),
            managed_money_std=max(1.0, float(m_std)),
        )
    else:
        stats = panel_stats or DEFAULT_COT_POSITION_STATS_2010_2021

    lim = max(0.0, min(0.95, float(bound)))
    z_prod = (state.cot_net_by_group.producer - stats.producer_mean) / stats.producer_std
    z_swap = (state.cot_net_by_group.swap_dealer - stats.swap_dealer_mean) / stats.swap_dealer_std
    z_mm = (state.cot_net_by_group.managed_money - stats.managed_money_mean) / stats.managed_money_std

    def _clip(val: float) -> float:
        return round(max(-lim, min(lim, float(val))), 4)

    # Commercial hedgers hold a structural short baseline (-0.25) that deepens when z_prod < 0
    prod_base = -0.25 + 0.30 * math.tanh(z_prod / 1.5)
    refiner_adj = -0.05 if state.crack_spread >= 35.0 else 0.0
    # Swap dealers intermediate symmetrically around neutral
    swap_base = 0.45 * math.tanh(z_swap / 1.5)
    # Managed Money is structurally net long (+0.25 at z=0), crowding toward +0.85 when z_mm >> 0
    mm_base = 0.25 + 0.55 * math.tanh(z_mm / 1.25)

    known_offsets: dict[str, float] = {
        "hedger_producer_1": prod_base,
        "hedger_refiner_1": prod_base + refiner_adj,
        "swap_dealer_1": swap_base,
        "mm_trend_cta_1": mm_base + 0.08,
        "mm_fundamental_1": mm_base,
        "mm_macro_1": mm_base - 0.05,
    }

    if personas is None:
        return {pid: _clip(val) for pid, val in known_offsets.items()}

    positions: dict[str, float] = {}
    for p in personas:
        if p.persona_id in known_offsets:
            positions[p.persona_id] = _clip(known_offsets[p.persona_id])
        elif p.cot_group == "producer":
            positions[p.persona_id] = _clip(prod_base)
        elif p.cot_group == "swap_dealer":
            positions[p.persona_id] = _clip(swap_base)
        else:
            positions[p.persona_id] = _clip(mm_base)
    return positions


_PERSONAS_CACHE: dict[tuple[Path, int], list[TraderPersonaConfig]] = {}


def load_trader_personas(
    config_path: Path | str = DEFAULT_TRADERS_YAML,
) -> list[TraderPersonaConfig]:
    """Load and validate the CFTC COT trader personas from configs/traders.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Trader config file not found: {path}")
    cache_key = (path.resolve(), path.stat().st_mtime_ns)
    cached = _PERSONAS_CACHE.get(cache_key)
    if cached is None:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entries = raw.get("personas", raw)
        cached = [TraderPersonaConfig.model_validate(item) for item in entries]
        _PERSONAS_CACHE[cache_key] = cached
    return list(cached)


def aggregate_desired_flows_by_group(
    actions: list[TraderAction],
    personas: list[TraderPersonaConfig] | None = None,
) -> dict[COTGroup, float]:
    """Aggregate conviction-weighted desired position deltas by CFTC COT group."""
    budgets = {p.persona_id: p.risk_budget for p in (personas or [])}
    totals: dict[COTGroup, float] = {
        "producer": 0.0,
        "swap_dealer": 0.0,
        "managed_money": 0.0,
    }
    for action in actions:
        budget = budgets.get(action.persona_id, 1.0)
        totals[action.cot_group] += action.target_position_delta * action.conviction * budget
    return totals


class TraderPopulation:
    """Manages the 6 CFTC COT trader personas with 4-week rolling state, action & PnL memory."""

    def __init__(
        self,
        llm_client: LLMClient,
        personas: list[TraderPersonaConfig],
        *,
        memory_window: int = 4,
        max_workers: int | None = None,
        prompt_style: Literal["v1", "v2"] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.personas = list(personas)
        self.memory_window = max(1, int(memory_window))
        self.max_workers = max(1, int(llm_client.config.max_workers if max_workers is None else max_workers))
        self.prompt_style: Literal["v1", "v2"] = (
            llm_client.config.prompt_style if prompt_style is None else prompt_style
        )
        self.state_history: deque[MarketState] = deque(maxlen=self.memory_window)
        self.action_history: dict[str, deque[TraderAction]] = defaultdict(
            lambda: deque(maxlen=self.memory_window)
        )
        self.pnl_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.memory_window)
        )
        self.cum_pnl: dict[str, float] = defaultdict(float)

    def reset(self) -> None:
        self.state_history.clear()
        self.action_history.clear()
        self.pnl_history.clear()
        self.cum_pnl.clear()

    def _record_weekly_pnl(
        self,
        current_state: MarketState,
        positions_by_persona: Mapping[str, float],
    ) -> None:
        """Compute mark-to-market weekly PnL from the previous state to current_state."""
        if not self.state_history:
            return
        prev_state = self.state_history[-1]
        if prev_state.wti_price <= 0:
            return
        wti_ret = (current_state.wti_price - prev_state.wti_price) / prev_state.wti_price
        for persona in self.personas:
            pos = float(positions_by_persona.get(persona.persona_id, 0.0))
            wk_pnl = pos * wti_ret
            self.pnl_history[persona.persona_id].append(wk_pnl)
            self.cum_pnl[persona.persona_id] += wk_pnl

    def _archetype_cue(
        self,
        persona: TraderPersonaConfig,
        *,
        event: PolicyEvent,
        state: MarketState,
        week_idx: int,
        mode: RolloutMode,
        initial_wti: float,
        ret_1w_pct: float | None,
        ret_win_pct: float | None,
        crack_1w_chg: float | None,
        crack_1w_chg_usd: float | None,
        inv_z_1w_chg: float | None,
        current_position: float,
        was_var_clipped: bool,
        recent_champion_signals: list[ChampionAction],
        macro_context: Mapping[str, float | None] | None = None,
    ) -> str:
        """Compute a crisp, state-dependent quantitative desk cue tailored to each archetype."""
        pid = persona.persona_id
        r1 = 0.0 if ret_1w_pct is None else ret_1w_pct
        rw = 0.0 if ret_win_pct is None else ret_win_pct
        c1_disp = 0.0 if crack_1w_chg is None else crack_1w_chg
        c1_usd = 0.0 if crack_1w_chg_usd is None else crack_1w_chg_usd
        dz = 0.0 if inv_z_1w_chg is None else inv_z_1w_chg
        mm_net = state.cot_net_by_group.managed_money
        cum_pnl_pct = self.cum_pnl[pid] * 100.0
        high_redirect = any(c.export_redirect_intent == "high" for c in recent_champion_signals)
        is_positive_shock = event.initial_supply_shock_mbd > 0.0

        # v2 delta-conditioned & shock-symmetric desk cues
        if self.prompt_style == "v2":
            mc = macro_context or {}
            stats = DEFAULT_COT_POSITION_STATS_2010_2021
            z_mm = (mm_net - stats.managed_money_mean) / stats.managed_money_std
            wti_4w_pct = (
                float(mc["wti_4w_return"]) * 100.0
                if (mc.get("wti_4w_return") is not None and math.isfinite(float(mc["wti_4w_return"])))
                else rw
            )
            crack_4w_usd = (
                float(mc["crack_4w_change"])
                if (mc.get("crack_4w_change") is not None and math.isfinite(float(mc["crack_4w_change"])))
                else c1_usd
            )

            if pid == "hedger_producer_1":
                if r1 <= -1.5 or (week_idx == 0 and is_positive_shock):
                    return (
                        f"Desk signal: Crude weakness / supply expansion (1w={r1:+.1f}%) "
                        "-> FAVOR LIFTING/COVERING SHORT HEDGES (positive delta)."
                    )
                if current_position <= -0.80 and r1 < 2.0:
                    return (
                        f"Desk signal: Short hedge book already heavily hedged ({current_position:+.2f}) "
                        "-> HOLD (0.0) and let maturing hedges roll off."
                    )
                if r1 >= 1.0 or (week_idx == 0 and not is_positive_shock and wti_4w_pct >= 4.0):
                    return (
                        f"Desk signal: Crude rally impulse (1w={r1:+.1f}%, 4w={wti_4w_pct:+.1f}%) "
                        "-> FAVOR SELLING FRESH HEDGES (negative delta)."
                    )
                return "Desk signal: Crude stable -> HOLD (0.0) so existing hedges roll off naturally."

            if pid == "hedger_refiner_1":
                # Compare strictly in USD/bbl so named & anonymized modes share identical thresholds
                if c1_usd <= -1.5 or (week_idx == 0 and is_positive_shock):
                    return (
                        f"Desk signal: Diesel crack compressing ({c1_disp:+.2f} 1w) / supply addition "
                        "-> FAVOR LIFTING SHORT CRACK HEDGES (positive delta)."
                    )
                if current_position <= -0.80 and c1_usd < 3.0:
                    return (
                        f"Desk signal: Refiner hedge book already near limit ({current_position:+.2f}) "
                        "-> HOLD (0.0) and let maturing hedges roll off."
                    )
                if c1_usd >= 1.5 or (week_idx == 0 and not is_positive_shock and crack_4w_usd >= 4.0):
                    return (
                        f"Desk signal: Diesel crack widening ({c1_disp:+.2f} 1w) "
                        "-> FAVOR LOCKING IN MARGIN BY SELLING HEDGES (negative delta)."
                    )
                return "Desk signal: Diesel crack stable -> HOLD (0.0) so existing hedges roll off naturally."

            if pid == "swap_dealer_1":
                # Regime-invariant 2010-2021 COT z-score thresholds (anonymized-safe)
                mm_label = f"{mm_net:,.0f} net, z={z_mm:+.2f}σ" if mode == "named" else f"z={z_mm:+.2f}σ"
                if r1 > 1.0 or z_mm > 0.50:
                    return (
                        f"Desk signal: Managed Money crowded long ({mm_label}) / price up {r1:+.1f}% "
                        "-> INTERMEDIATE AS CONTRARIAN SELLER (negative delta)."
                    )
                if r1 < -1.0 or z_mm < -0.75:
                    return (
                        f"Desk signal: Speculative selling / washed-out longs ({mm_label}) "
                        "-> ABSORB FLOW AS BUYER (positive delta)."
                    )
                return "Desk signal: Balanced OTC flow -> stay near neutral (0.0)."

            if pid == "mm_trend_cta_1":
                if was_var_clipped or state.realized_vol >= 0.50:
                    return f"Desk signal: Volatility spike (Vol={state.realized_vol:.2f}) / VaR stop -> DELEVERAGE TOWARD 0.0."
                eff_trend = wti_4w_pct if week_idx == 0 else rw
                if r1 > 1.0 or rw > 2.5 or (week_idx == 0 and event.initial_supply_shock_mbd < 0) or (
                    week_idx == 0 and event.initial_supply_shock_mbd == 0.0 and wti_4w_pct > 2.5
                ):
                    return (
                        f"Desk signal: Positive trend impulse (1w={r1:+.1f}%, 4w={eff_trend:+.1f}%) "
                        "-> MECHANICAL BUY (positive delta)."
                    )
                if r1 < -1.0 or rw < -2.5 or (week_idx == 0 and is_positive_shock) or (
                    week_idx == 0 and event.initial_supply_shock_mbd == 0.0 and wti_4w_pct < -2.5
                ):
                    return (
                        f"Desk signal: Negative trend impulse / supply expansion (1w={r1:+.1f}%, 4w={eff_trend:+.1f}%) "
                        "-> MECHANICAL SELL (negative delta)."
                    )
                return "Desk signal: Flat trend -> hold current position (0.0)."

            if pid == "mm_fundamental_1":
                if is_positive_shock and (
                    week_idx == 0 or (week_idx <= 3 and state.distillate_inv_z > -1.25 and rw > -8.0)
                ):
                    return (
                        f"Desk signal: Bearish supply expansion ({event.initial_supply_shock_mbd:+.2f} mb/d, "
                        f"InvZ={state.distillate_inv_z:+.2f}) -> BEARISH FADE / SHORT (negative delta)."
                    )
                if dz > 0.10 or state.distillate_inv_z > 0.25:
                    return (
                        f"Desk signal: Distillate stocks rebuilding (InvZ={state.distillate_inv_z:+.2f}, ΔInvZ={dz:+.2f}) "
                        "-> FADE RALLY / TAKE PROFITS (negative delta)."
                    )
                if state.distillate_inv_z < -0.5 and dz <= 0.05:
                    size_note = "modest size (temporary shock)" if event.framing == "temporary" else "high conviction (permanent shock)"
                    return f"Desk signal: Tight inventories (InvZ={state.distillate_inv_z:+.2f}) -> BULLISH {size_note} (positive delta)."
                return "Desk signal: Mixed physical balance -> hold or trim."

            if pid == "mm_macro_1":
                if is_positive_shock:
                    if week_idx <= 2 and current_position > -0.6:
                        return (
                            f"Desk signal: Early bearish supply expansion ({event.initial_supply_shock_mbd:+.2f} mb/d) "
                            "-> ESTABLISH TACTICAL SHORT / UNWIND LONGS (negative delta)."
                        )
                    if cum_pnl_pct >= 2.5 or week_idx >= max(3, event.duration_weeks):
                        return (
                            f"Desk signal: Supply-expansion shock maturing (week t={week_idx}, cum_PnL={cum_pnl_pct:+.1f}%) "
                            "-> COVER SHORTS / ROTATE TOWARD NEUTRAL (positive delta)."
                        )
                    return "Desk signal: Monitor bearish supply overhang -> hold or trim."
                if week_idx <= 2 and current_position < 0.6:
                    if event.framing == "permanent":
                        return "Desk signal: Early permanent geopolitical shock -> ESTABLISH TAIL-RISK LONG (positive delta)."
                    return "Desk signal: Early temporary policy ban -> MODEST TACTICAL LONG (+0.10 to +0.25)."
                if high_redirect or cum_pnl_pct >= 2.5 or week_idx >= max(3, event.duration_weeks):
                    return (
                        f"Desk signal: Shock aging / rerouting active (week t={week_idx}, cum_PnL={cum_pnl_pct:+.1f}%) "
                        "-> TAKE PROFITS / ROTATE OUT (negative delta)."
                    )
                return "Desk signal: Monitor macro tail risk -> hold or trim."

            return "Desk signal: Follow your mandate and risk limits."

        # v1 frozen desk cues (preserved byte-for-byte for --from-cache reproducibility)
        if pid == "hedger_producer_1":
            if state.wti_price >= 72.0 and (week_idx == 0 or r1 >= 0.5):
                level = f"${state.wti_price:.1f}/bbl" if mode == "named" else f"{(state.wti_price / max(initial_wti, 1e-6)) * 100:.1f} idx"
                return f"Desk signal: Crude ({level}) is well above producer breakeven -> FAVOR SELLING HEDGES (negative delta)."
            if r1 <= -2.0 or state.wti_price < 66.0:
                return "Desk signal: Crude weakness -> FAVOR COVERING/LIFTING SHORT HEDGES (positive delta)."
            return "Desk signal: Crude stable -> maintain hedge ratio (small or zero delta)."

        if pid == "hedger_refiner_1":
            if state.crack_spread >= 32.0:
                return "Desk signal: Diesel crack margin is historically elevated -> FAVOR LOCKING IN MARGINS BY SELLING (negative delta)."
            if state.crack_spread <= 22.0:
                return "Desk signal: Diesel crack margin compressed -> FAVOR LIFTING SHORT HEDGES (positive delta)."
            return "Desk signal: Mid-range crack spread -> modest hedging adjustment."

        if pid == "swap_dealer_1":
            if r1 > 1.0 or mm_net > 180_000.0:
                return (
                    f"Desk signal: Managed Money crowded long ({mm_net:,.0f} net) / price up {r1:+.1f}% "
                    "-> INTERMEDIATE AS CONTRARIAN SELLER (negative delta)."
                )
            if r1 < -1.0 or mm_net < 120_000.0:
                return "Desk signal: Speculative selling / de-risking -> ABSORB FLOW AS BUYER (positive delta)."
            return "Desk signal: Balanced OTC flow -> stay near neutral."

        if pid == "mm_trend_cta_1":
            if was_var_clipped or state.realized_vol >= 0.50:
                return f"Desk signal: Volatility spike (Vol={state.realized_vol:.2f}) / VaR stop -> DELEVERAGE TOWARD 0.0."
            if r1 > 1.0 or rw > 2.5 or (week_idx == 0 and event.initial_supply_shock_mbd < 0):
                return f"Desk signal: Positive trend impulse (1w={r1:+.1f}%, win={rw:+.1f}%) -> MECHANICAL BUY (positive delta)."
            if r1 < -1.0 or rw < -2.5 or (week_idx == 0 and event.initial_supply_shock_mbd > 0):
                return f"Desk signal: Negative trend impulse (1w={r1:+.1f}%, win={rw:+.1f}%) -> MECHANICAL SELL (negative delta)."
            return "Desk signal: Flat trend -> hold current position (0.0)."

        if pid == "mm_fundamental_1":
            if dz > 0.10 or state.distillate_inv_z > 0.0:
                return (
                    f"Desk signal: Distillate stocks rebuilding (InvZ={state.distillate_inv_z:+.2f}, ΔInvZ={dz:+.2f}) "
                    "-> FADE RALLY / TAKE PROFITS (negative delta)."
                )
            if state.distillate_inv_z < -0.5 and dz <= 0.05:
                size_note = "modest size (temporary shock)" if event.framing == "temporary" else "high conviction (permanent shock)"
                return f"Desk signal: Tight inventories (InvZ={state.distillate_inv_z:+.2f}) -> BULLISH {size_note} (positive delta)."
            return "Desk signal: Mixed physical balance -> hold or trim."

        if pid == "mm_macro_1":
            if week_idx <= 2 and current_position < 0.6:
                if event.framing == "permanent":
                    return "Desk signal: Early permanent geopolitical shock -> ESTABLISH TAIL-RISK LONG (positive delta)."
                return "Desk signal: Early temporary policy ban -> MODEST TACTICAL LONG (+0.10 to +0.25)."
            if high_redirect or cum_pnl_pct >= 2.5 or week_idx >= max(3, event.duration_weeks):
                return (
                    f"Desk signal: Shock aging / rerouting active (week t={week_idx}, cum_PnL={cum_pnl_pct:+.1f}%) "
                    "-> TAKE PROFITS / ROTATE OUT (negative delta)."
                )
            return "Desk signal: Monitor macro tail risk -> hold or trim."

        return "Desk signal: Follow your mandate and risk limits."

    def _format_macro_context_line(
        self,
        persona: TraderPersonaConfig,
        *,
        state: MarketState,
        week_idx: int,
        initial_wti: float,
        macro_context: Mapping[str, float | None] | None,
    ) -> str:
        """Format zero-lookahead rolling 4w/12w WTI trend & futures curve slope for Macro & Fundamental desks (v2)."""
        if self.prompt_style != "v2" or persona.persona_id not in ("mm_macro_1", "mm_fundamental_1"):
            return ""
        mc = macro_context or {}
        sim_cum_ret = (state.wti_price / max(initial_wti, 1e-6)) - 1.0

        raw_4w = mc.get("wti_4w_return")
        raw_12w = mc.get("wti_12w_return")
        raw_curve = mc.get("wti_term_structure_1_4m")

        # True rolling 4-week return: once 4 simulated weeks exist in state_history, use exact 4w window;
        # during t=0..3, linearly phase out the pre-event 4w component as simulated weeks replace it.
        if len(self.state_history) >= 4:
            wti_4w_frac = (state.wti_price / max(self.state_history[0].wti_price, 1e-6)) - 1.0
        elif raw_4w is not None and math.isfinite(float(raw_4w)):
            pre_w4 = max(0.0, (4.0 - float(len(self.state_history))) / 4.0)
            wti_4w_frac = (1.0 + float(raw_4w) * pre_w4) * (1.0 + sim_cum_ret) - 1.0
        else:
            wti_4w_frac = sim_cum_ret
        t4_str = f"{wti_4w_frac * 100.0:+.1f}%"

        # Smoothly rolled 12-week return phasing out pre-event component across weeks t=0..H
        if raw_12w is not None and math.isfinite(float(raw_12w)):
            pre_w12 = max(0.0, (12.0 - float(week_idx)) / 12.0)
            wti_12w_frac = (1.0 + float(raw_12w) * pre_w12) * (1.0 + sim_cum_ret) - 1.0
            t12_str = f"{wti_12w_frac * 100.0:+.1f}%"
        else:
            wti_12w_frac = wti_4w_frac
            t12_str = "n/a"

        if raw_curve is not None and math.isfinite(float(raw_curve)):
            slope_pct = float(raw_curve) * 100.0
            regime = "backwardation" if slope_pct > 0.5 else ("contango" if slope_pct < -0.5 else "flat")
            curve_str = f"{regime} ({slope_pct:+.1f}%)"
        else:
            # Post-April-2024 (after EIA discontinued RCLC1/RCLC4): strictly 2010-2021 fitted
            # Working-curve convenience-yield proxy (zero lookahead, anonymized-safe).
            est_slope = estimate_storage_implied_term_structure(
                distillate_inv_z=state.distillate_inv_z,
                wti_4w_return=wti_4w_frac,
                wti_12w_return=wti_12w_frac,
            )
            slope_pct = est_slope * 100.0
            regime = "backwardation" if slope_pct > 0.5 else ("contango" if slope_pct < -0.5 else "flat")
            curve_str = f"{regime} ({slope_pct:+.1f}%, storage-implied)"

        return f"- Macro & Curve Context: 4w_WTI_trend={t4_str}, 12w_WTI_trend={t12_str}, curve={curve_str}\n"

    def _build_prompts(
        self,
        persona: TraderPersonaConfig,
        *,
        event: PolicyEvent,
        state: MarketState,
        week_idx: int,
        mode: RolloutMode,
        initial_wti: float,
        current_position: float,
        was_var_clipped: bool,
        recent_champion_signals: list[ChampionAction],
        macro_context: Mapping[str, float | None] | None = None,
    ) -> tuple[str, str]:
        scale = 1.0 if mode == "named" else (100.0 / max(initial_wti, 1e-6))

        rationale_cue = (
            "and any VaR stop-outs. Keep `rationale` to ONE crisp sentence (<=20 words)."
            if self.prompt_style == "v2"
            else "and any VaR stop-outs. Keep `rationale` to 1-2 crisp sentences."
        )
        system_prompt = (
            f"You are '{persona.name}' (persona_id='{persona.persona_id}', cot_group='{persona.cot_group}').\n"
            f"Mandate: {persona.mandate}\n"
            f"Risk limits: risk_budget={persona.risk_budget:.2f}, 99% weekly VaR limit={persona.var_limit:.2f}, "
            f"horizon={persona.horizon_weeks}w.\n"
            "CRITICAL POSITIONING RULES:\n"
            "1. `target_position_delta` in [-1.0, +1.0] is the WEEKLY CHANGE you add to `current_position` "
            "(NOT your total target position). Output 0.0 to hold your current position unchanged.\n"
            "2. Respect position bounds [-1.0, +1.0]: if `current_position` is already near +1.0 (or -1.0), "
            "do NOT keep adding in the same direction; either hold (0.0) or trim/take profit as conditions shift.\n"
            "3. React dynamically to weekly price momentum, inventory z-score changes (ΔInvZ), your own PnL, "
            f"{rationale_cue}"
        )

        # Compute quantitative market cues (1w & 4w momentum, ΔInvZ, ΔCrack)
        ret_1w_pct: float | None = None
        ret_win_pct: float | None = None
        crack_1w_chg: float | None = None
        crack_1w_chg_usd: float | None = None
        inv_z_1w_chg: float | None = None
        if self.state_history:
            prev = self.state_history[-1]
            ret_1w_pct = (state.wti_price / prev.wti_price - 1.0) * 100.0
            crack_1w_chg_usd = state.crack_spread - prev.crack_spread
            crack_1w_chg = crack_1w_chg_usd * scale
            inv_z_1w_chg = state.distillate_inv_z - prev.distillate_inv_z
            oldest = self.state_history[0]
            ret_win_pct = (state.wti_price / oldest.wti_price - 1.0) * 100.0
            cues_line = (
                f"Momentum & Fundamental Changes: 1w_WTI={ret_1w_pct:+.1f}%, "
                f"{len(self.state_history)}w_WTI={ret_win_pct:+.1f}%, "
                f"1w_Crack_chg={crack_1w_chg:+.2f}, 1w_InvZ_chg={inv_z_1w_chg:+.2f} sigma"
            )
        else:
            cues_line = "Momentum & Fundamental Changes: initial shock week (t=0)"

        archetype_cue = self._archetype_cue(
            persona,
            event=event,
            state=state,
            week_idx=week_idx,
            mode=mode,
            initial_wti=initial_wti,
            ret_1w_pct=ret_1w_pct,
            ret_win_pct=ret_win_pct,
            crack_1w_chg=crack_1w_chg,
            crack_1w_chg_usd=crack_1w_chg_usd,
            inv_z_1w_chg=inv_z_1w_chg,
            current_position=current_position,
            was_var_clipped=was_var_clipped,
            recent_champion_signals=recent_champion_signals,
            macro_context=macro_context,
        )
        macro_line = self._format_macro_context_line(
            persona,
            state=state,
            week_idx=week_idx,
            initial_wti=initial_wti,
            macro_context=macro_context,
        )

        # Format rolling state history
        if self.state_history:
            hist_lines = []
            for idx_back, s in enumerate(self.state_history, start=1):
                tag = str(s.week_date) if mode == "named" else f"prev-{len(self.state_history) - idx_back + 1}w"
                hist_lines.append(
                    f"  - {tag}: WTI={s.wti_price * scale:.2f}, Crack={s.crack_spread * scale:.2f}, "
                    f"InvZ={s.distillate_inv_z:+.2f}, Vol={s.realized_vol:.2f}"
                )
            history_block = "\n".join(hist_lines)
        else:
            history_block = "  (first week of rollout)"

        # Format own past decisions + weekly PnL
        prev_actions = list(self.action_history[persona.persona_id])
        prev_pnls = list(self.pnl_history[persona.persona_id])
        if prev_actions:
            own_lines = []
            for i, act in enumerate(prev_actions):
                pnl_tag = f", next_wk_pnl={prev_pnls[i] * 100:+.2f}%" if i < len(prev_pnls) else ""
                own_lines.append(
                    f"  - delta={act.target_position_delta:+.2f}, conv={act.conviction:.2f}{pnl_tag}: {act.rationale}"
                )
            own_block = "\n".join(own_lines)
        else:
            own_block = "  (no prior trades in this rollout)"

        # Public champion signals only (Say, not Do)
        if recent_champion_signals:
            champ_block = "\n".join(
                f"  - {(c.actor if mode == 'named' else ANONYMIZED_ACTOR_LABELS.get(c.actor, c.actor))}: "
                f"public_stance='{c.public_stance}', export_redirect='{c.export_redirect_intent}'"
                for c in recent_champion_signals
            )
        else:
            champ_block = "  (no new national champion announcements this week)"

        var_note = " | WARNING: VaR stop forced partial liquidation last week!" if was_var_clipped else ""
        cum_pnl_pct = self.cum_pnl[persona.persona_id] * 100.0
        long_headroom = max(0.0, 1.0 - current_position)
        short_headroom = max(0.0, 1.0 + current_position)

        if mode == "named":
            header = f"Week t={week_idx} ({state.week_date})"
            price_line = (
                f"- WTI=${state.wti_price:.2f}/bbl, ULSD=${state.ulsd_price:.2f}/bbl, "
                f"Crack=${state.crack_spread:.2f}/bbl"
            )
        else:
            header = f"Week t={week_idx} (anonymized index: t=0 crude = 100.0)"
            price_line = (
                f"- CrudeIdx={state.wti_price * scale:.1f}, DistillateIdx={state.ulsd_price * scale:.1f}, "
                f"CrackIdx={state.crack_spread * scale:.1f}"
            )

        if mode == "anonymized" and self.prompt_style == "v2":
            stats = DEFAULT_COT_POSITION_STATS_2010_2021
            z_prod = (state.cot_net_by_group.producer - stats.producer_mean) / stats.producer_std
            z_swap = (state.cot_net_by_group.swap_dealer - stats.swap_dealer_mean) / stats.swap_dealer_std
            z_mm = (state.cot_net_by_group.managed_money - stats.managed_money_mean) / stats.managed_money_std
            cot_line = (
                f"- Positioning Z-Scores: Producer={z_prod:+.2f}σ, "
                f"Swap={z_swap:+.2f}σ, ManagedMoney={z_mm:+.2f}σ"
            )
        else:
            cot_line = (
                f"- CFTC COT Net: Producer={state.cot_net_by_group.producer:,.0f}, "
                f"Swap={state.cot_net_by_group.swap_dealer:,.0f}, "
                f"ManagedMoney={state.cot_net_by_group.managed_money:,.0f}"
            )

        user_prompt = (
            f"{header}\n"
            f"Your Book: current_position={current_position:+.2f} (headroom: +{long_headroom:.2f} / -{short_headroom:.2f}) | "
            f"cum_PnL={cum_pnl_pct:+.2f}%{var_note}\n"
            f"Policy Context (framing={event.framing}, duration={event.duration_weeks}w):\n"
            f"{event.description_for_mode(mode)}\n\n"
            f"Public Champion Signals (public stances only; actual supply may diverge):\n{champ_block}\n\n"
            f"Current State:\n"
            f"{price_line}\n"
            f"- Distillate Inv Z={state.distillate_inv_z:+.2f} sigma, Refinery Util={state.refinery_util:.1f}%, "
            f"Vol={state.realized_vol:.2f}\n"
            f"{cot_line}\n"
            f"- {cues_line}\n"
            f"{macro_line}"
            f"- {archetype_cue}\n\n"
            f"Recent Market History:\n{history_block}\n\n"
            f"Your Recent Trades & PnL:\n{own_block}\n\n"
            f"Output your weekly TraderAction (delta to add/subtract from current_position={current_position:+.2f}) "
            f"for persona_id='{persona.persona_id}', cot_group='{persona.cot_group}'."
        )
        return system_prompt, user_prompt

    def act(
        self,
        *,
        event: PolicyEvent,
        state: MarketState,
        week_idx: int,
        mode: RolloutMode,
        seed: int,
        initial_wti: float | None = None,
        positions_by_persona: Mapping[str, float] | None = None,
        var_clipped_last_week: set[str] | list[str] | None = None,
        recent_champion_signals: list[ChampionAction] | None = None,
        macro_context: Mapping[str, float | None] | None = None,
    ) -> list[TraderAction]:
        """Update weekly PnL, generate TraderActions for all 6 personas, and advance memory."""
        positions = positions_by_persona or {}
        clipped_set = set(var_clipped_last_week or ())
        signals = recent_champion_signals or []
        ref_wti = initial_wti if (initial_wti is not None and initial_wti > 0) else state.wti_price

        self._record_weekly_pnl(state, positions)

        # Pre-build all prompts on the main thread in deterministic self.personas order
        prompt_jobs: list[tuple[TraderPersonaConfig, str, str]] = [
            (
                persona,
                *self._build_prompts(
                    persona,
                    event=event,
                    state=state,
                    week_idx=week_idx,
                    mode=mode,
                    initial_wti=ref_wti,
                    current_position=float(positions.get(persona.persona_id, 0.0)),
                    was_var_clipped=persona.persona_id in clipped_set,
                    recent_champion_signals=signals,
                    macro_context=macro_context,
                ),
            )
            for persona in self.personas
        ]

        def _query_one(job: tuple[TraderPersonaConfig, str, str]) -> TraderAction:
            persona, sys_prompt, usr_prompt = job
            return self.llm_client.complete_structured(
                sys_prompt,
                usr_prompt,
                TraderAction,
                seed=seed,
                mock_context={
                    "persona_id": persona.persona_id,
                    "cot_group": persona.cot_group,
                },
            )

        effective_workers = min(self.max_workers, len(prompt_jobs))
        if effective_workers > 1:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                raw_actions = list(pool.map(_query_one, prompt_jobs))
        else:
            raw_actions = [_query_one(job) for job in prompt_jobs]

        # Re-apply results strictly in deterministic self.personas order
        actions: list[TraderAction] = []
        for persona, action in zip(self.personas, raw_actions):
            if action.persona_id != persona.persona_id or action.cot_group != persona.cot_group:
                action = action.model_copy(
                    update={"persona_id": persona.persona_id, "cot_group": persona.cot_group}
                )
            self.action_history[persona.persona_id].append(action)
            actions.append(action)

        self.state_history.append(state)
        return actions

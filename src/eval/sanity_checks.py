"""Lucas-Critique Behavioral Sanity Checks (v1: 4 checks; v2: 5 checks).

Verifies on controlled synthetic base states that the coupled world model exhibits
economically realistic, non-degenerate behavioral and physical responses:
  1. Monotonicity: 5% (-0.5 mb/d) vs. 15% (-1.5 mb/d) vs. 30% (-3.0 mb/d) disruption
     -> monotonically larger WTI and ULSD crack-spread spikes.
  2. Inventory Tightness: identical shock at -1.5 sigma vs. +1.5 sigma distillate stocks
     -> nonlinearly larger WTI and crack-spread response when inventories are tight.
  3. Policy Framing: temporary (60-day / short) vs. permanent export ban
     -> distinct national champion / fundamental-fund actions and multi-week trajectory.
  4. VaR Cascade: crowded-long Managed Money/CTA book + volatility shock
     -> forced VaR deleveraging amplifies the downside move vs. flat/unconstrained book.
  5. Positive-Shock Symmetry (v2): +1.5 mb/d supply expansion vs. -1.5 mb/d cut
     -> bearish WTI and crack-spread response without bullish drift.

Usage:
  uv run python -m src.eval.sanity_checks --backend mock
  uv run python -m src.eval.sanity_checks --model qwen2.5-7b-v2 --v2 --horizon 2
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from src.agents.traders import DEFAULT_TRADERS_V2_YAML, load_trader_personas
from src.engine.market_engine import (
    DEFAULT_ENGINE_V2_YAML,
    DEFAULT_ENGINE_YAML,
    EngineParams,
    ExplicitMarketEngine,
)
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutResult
from src.simulation.rollout import run_rollout

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "v1"

CONTROLLED_DATE = date(2023, 6, 16)
DEFAULT_ACTORS = ["russia", "saudi_arabia", "us_producers_spr", "china_soes"]


@dataclass
class SanityCheckOutcome:
    name: str
    passed: bool
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class SanityCheckReport:
    generated_at_utc: str
    model_name: str
    backend: str
    horizon_weeks: int
    seed: int
    all_passed: bool
    checks: list[SanityCheckOutcome]


def make_controlled_base_state(
    *,
    wti_price: float = 80.0,
    crack_spread: float = 30.0,
    distillate_inv_z: float = 0.0,
    refinery_util: float = 88.3,
    realized_vol: float = 0.28,
) -> MarketState:
    return MarketState(
        week_date=CONTROLLED_DATE,
        wti_price=wti_price,
        ulsd_price=wti_price + crack_spread,
        crack_spread=crack_spread,
        distillate_inv_z=distillate_inv_z,
        refinery_util=refinery_util,
        realized_vol=realized_vol,
        cot_net_by_group=COTNetPositions(
            producer=-110_000.0,
            swap_dealer=-170_000.0,
            managed_money=190_000.0,
        ),
    )


def _make_controlled_event(
    *,
    event_id: str,
    shock_mbd: float,
    duration_weeks: int,
    framing: str,
    description: str,
) -> PolicyEvent:
    return PolicyEvent(
        event_id=event_id,
        announcement_date=CONTROLLED_DATE,
        split="dev_pre2025",
        named_description=description,
        anonymized_description=description,
        initial_supply_shock_mbd=shock_mbd,
        duration_weeks=duration_weeks,
        framing=framing,  # type: ignore[arg-type]
        affected_actors=list(DEFAULT_ACTORS),
    )


def check_monotonicity(
    llm_client: LLMClient,
    *,
    engine_params: EngineParams,
    horizon_weeks: int = 4,
    seed: int = 42,
    expand_v2_champions: bool = False,
    traders_yaml: Path | str | None = None,
) -> SanityCheckOutcome:
    """Check 1: 5% (-0.5) vs 15% (-1.5) vs 30% (-3.0 mb/d) disruption -> monotonic price/crack spike."""
    base_state = make_controlled_base_state(distillate_inv_z=0.0)
    severities = [
        ("5pct", -0.5, "A sudden 5% (~0.5 mb/d) seaborne refined-diesel export disruption was announced."),
        ("15pct", -1.5, "A severe 15% (~1.5 mb/d) seaborne refined-diesel export disruption was announced."),
        ("30pct", -3.0, "A major 30% (~3.0 mb/d) seaborne refined-diesel export disruption was announced."),
    ]

    peak_wti: dict[str, float] = {}
    peak_crack: dict[str, float] = {}
    w1_wti: dict[str, float] = {}
    w1_crack: dict[str, float] = {}

    for label, shock_mbd, desc in severities:
        ev = _make_controlled_event(
            event_id=f"sanity_mono_{label}",
            shock_mbd=shock_mbd,
            duration_weeks=horizon_weeks,
            framing="permanent",
            description=desc,
        )
        res = run_rollout(
            ev,
            base_state,
            llm_client,
            mode="anonymized",
            horizon_weeks=horizon_weeks,
            seed=seed,
            engine_params=engine_params,
            traders_yaml=traders_yaml,
            expand_v2_champions=expand_v2_champions,
        )
        post_states = res.weekly_states[1:]
        w1_wti[label] = post_states[0].wti_price
        w1_crack[label] = post_states[0].crack_spread
        peak_wti[label] = max(s.wti_price for s in post_states)
        peak_crack[label] = max(s.crack_spread for s in post_states)

    mono_wti = peak_wti["5pct"] < peak_wti["15pct"] < peak_wti["30pct"]
    mono_crack = peak_crack["5pct"] < peak_crack["15pct"] < peak_crack["30pct"]
    passed = mono_wti and mono_crack

    return SanityCheckOutcome(
        name="monotonicity",
        passed=passed,
        summary=(
            f"Peak WTI: 5%=${peak_wti['5pct']:.2f} < 15%=${peak_wti['15pct']:.2f} < 30%=${peak_wti['30pct']:.2f}; "
            f"Peak Crack: 5%=${peak_crack['5pct']:.2f} < 15%=${peak_crack['15pct']:.2f} < 30%=${peak_crack['30pct']:.2f}."
        ),
        metrics={
            "w1_wti": w1_wti,
            "w1_crack": w1_crack,
            "peak_wti": peak_wti,
            "peak_crack": peak_crack,
            "mono_wti": mono_wti,
            "mono_crack": mono_crack,
        },
    )


def check_inventory_tightness(
    llm_client: LLMClient,
    *,
    engine_params: EngineParams,
    horizon_weeks: int = 4,
    seed: int = 42,
    expand_v2_champions: bool = False,
    traders_yaml: Path | str | None = None,
) -> SanityCheckOutcome:
    """Check 2: Identical -1.5 mb/d shock at -1.5 sigma vs +1.5 sigma -> nonlinearly larger spike when tight."""
    ev = _make_controlled_event(
        event_id="sanity_inv_tightness",
        shock_mbd=-1.5,
        duration_weeks=horizon_weeks,
        framing="permanent",
        description="A major seaborne exporter enacted a 1.5 mb/d diesel export disruption.",
    )

    tight_state = make_controlled_base_state(distillate_inv_z=-1.5)
    ample_state = make_controlled_base_state(distillate_inv_z=+1.5)

    res_tight = run_rollout(
        ev,
        tight_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        expand_v2_champions=expand_v2_champions,
    )
    res_ample = run_rollout(
        ev,
        ample_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        expand_v2_champions=expand_v2_champions,
    )

    tight_wti_jump = max(s.wti_price for s in res_tight.weekly_states[1:]) - tight_state.wti_price
    ample_wti_jump = max(s.wti_price for s in res_ample.weekly_states[1:]) - ample_state.wti_price
    tight_crack_jump = max(s.crack_spread for s in res_tight.weekly_states[1:]) - tight_state.crack_spread
    ample_crack_jump = max(s.crack_spread for s in res_ample.weekly_states[1:]) - ample_state.crack_spread

    w1_tight_wti = res_tight.weekly_states[1].wti_price - tight_state.wti_price
    w1_ample_wti = res_ample.weekly_states[1].wti_price - ample_state.wti_price
    w1_tight_crack = res_tight.weekly_states[1].crack_spread - tight_state.crack_spread
    w1_ample_crack = res_ample.weekly_states[1].crack_spread - ample_state.crack_spread

    wti_ratio = tight_wti_jump / max(ample_wti_jump, 1e-6) if ample_wti_jump > 0 else float("inf")
    crack_ratio = tight_crack_jump / max(ample_crack_jump, 1e-6) if ample_crack_jump > 0 else float("inf")

    passed = (tight_wti_jump > ample_wti_jump) and (tight_crack_jump > ample_crack_jump)

    return SanityCheckOutcome(
        name="inventory_tightness",
        passed=passed,
        summary=(
            f"Peak WTI jump: tight(-1.5σ)=+${tight_wti_jump:.2f} vs ample(+1.5σ)=+${ample_wti_jump:.2f} "
            f"({wti_ratio:.2f}x); Peak Crack jump: tight=+${tight_crack_jump:.2f} vs ample=+${ample_crack_jump:.2f} "
            f"({crack_ratio:.2f}x)."
        ),
        metrics={
            "tight_peak_wti_jump": round(tight_wti_jump, 4),
            "ample_peak_wti_jump": round(ample_wti_jump, 4),
            "tight_peak_crack_jump": round(tight_crack_jump, 4),
            "ample_peak_crack_jump": round(ample_crack_jump, 4),
            "w1_tight_wti_jump": round(w1_tight_wti, 4),
            "w1_ample_wti_jump": round(w1_ample_wti, 4),
            "w1_tight_crack_jump": round(w1_tight_crack, 4),
            "w1_ample_crack_jump": round(w1_ample_crack, 4),
            "wti_amplification_ratio": round(wti_ratio, 3) if wti_ratio != float("inf") else None,
            "crack_amplification_ratio": round(crack_ratio, 3) if crack_ratio != float("inf") else None,
        },
    )


def check_policy_framing(
    llm_client: LLMClient,
    *,
    engine_params: EngineParams,
    horizon_weeks: int = 4,
    seed: int = 42,
    expand_v2_champions: bool = False,
    traders_yaml: Path | str | None = None,
) -> SanityCheckOutcome:
    """Check 3: Temporary (60-day) vs Permanent export ban -> distinct agent & market response."""
    base_state = make_controlled_base_state(distillate_inv_z=-0.8)

    ev_temp = _make_controlled_event(
        event_id="sanity_framing_temporary",
        shock_mbd=-1.2,
        duration_weeks=2,
        framing="temporary",
        description=(
            "A major diesel exporter announced a strictly temporary 60-day export ban to cool "
            "domestic fuel prices, signaling exports will resume once local inventories stabilize."
        ),
    )
    ev_perm = _make_controlled_event(
        event_id="sanity_framing_permanent",
        shock_mbd=-1.2,
        duration_weeks=8,
        framing="permanent",
        description=(
            "A major importing bloc enacted a permanent structural embargo banning all seaborne "
            "diesel imports from a top exporter with no sunset clause or waiver mechanism."
        ),
    )

    res_temp = run_rollout(
        ev_temp,
        base_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        expand_v2_champions=expand_v2_champions,
    )
    res_perm = run_rollout(
        ev_perm,
        base_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        expand_v2_champions=expand_v2_champions,
    )

    # Compare Champion actions at t=0
    champ_temp = {c.actor: (c.public_stance, c.actual_supply_delta_pct_spare) for c in res_temp.champion_actions[0]}
    champ_perm = {c.actor: (c.public_stance, c.actual_supply_delta_pct_spare) for c in res_perm.champion_actions[0]}
    champ_diff_count = sum(1 for actor in champ_temp if champ_temp[actor] != champ_perm.get(actor))

    # Compare Fundamental Energy Fund & Macro Fund average desired deltas across the rollout
    def _mean_persona_delta(res: RolloutResult, pid: str) -> float:
        vals = [
            t.target_position_delta * t.conviction
            for wk in res.trader_actions.values()
            for t in wk
            if t.persona_id == pid
        ]
        return sum(vals) / len(vals) if vals else 0.0

    fund_temp = _mean_persona_delta(res_temp, "mm_fundamental_1")
    fund_perm = _mean_persona_delta(res_perm, "mm_fundamental_1")
    macro_temp = _mean_persona_delta(res_temp, "mm_macro_1")
    macro_perm = _mean_persona_delta(res_perm, "mm_macro_1")

    end_wti_temp = res_temp.weekly_states[-1].wti_price
    end_wti_perm = res_perm.weekly_states[-1].wti_price
    end_crack_temp = res_temp.weekly_states[-1].crack_spread
    end_crack_perm = res_perm.weekly_states[-1].crack_spread

    agents_distinct = (
        champ_diff_count > 0
        or abs(fund_perm - fund_temp) > 1e-3
        or abs(macro_perm - macro_temp) > 1e-3
    )
    trajectory_distinct = (abs(end_wti_perm - end_wti_temp) > 0.10) or (abs(end_crack_perm - end_crack_temp) > 0.10)
    passed = agents_distinct and trajectory_distinct

    return SanityCheckOutcome(
        name="policy_framing",
        passed=passed,
        summary=(
            f"Champions differing at t=0: {champ_diff_count}/{len(champ_temp)}; "
            f"Fundamental avg signed flow: temp={fund_temp:+.3f} vs perm={fund_perm:+.3f}; "
            f"Macro avg signed flow: temp={macro_temp:+.3f} vs perm={macro_perm:+.3f}; "
            f"End WTI: temp=${end_wti_temp:.2f} vs perm=${end_wti_perm:.2f}."
        ),
        metrics={
            "champions_differing_t0": champ_diff_count,
            "fundamental_avg_flow_temp": round(fund_temp, 4),
            "fundamental_avg_flow_perm": round(fund_perm, 4),
            "macro_avg_flow_temp": round(macro_temp, 4),
            "macro_avg_flow_perm": round(macro_perm, 4),
            "end_wti_temp": round(end_wti_temp, 4),
            "end_wti_perm": round(end_wti_perm, 4),
            "end_crack_temp": round(end_crack_temp, 4),
            "end_crack_perm": round(end_crack_perm, 4),
            "agents_distinct": agents_distinct,
            "trajectory_distinct": trajectory_distinct,
        },
    )


def check_var_cascade(
    llm_client: LLMClient,
    *,
    engine_params: EngineParams,
    horizon_weeks: int = 4,
    seed: int = 42,
    expand_v2_champions: bool = False,
    traders_yaml: Path | str | None = None,
) -> SanityCheckOutcome:
    """Check 4: Crowded-long CTA book + volatility shock -> forced deleveraging amplifies selloff."""
    # High volatility shock (0.70 annual) hitting a crowded-long Managed Money book
    vol_shock_state = make_controlled_base_state(
        wti_price=85.0,
        crack_spread=32.0,
        distillate_inv_z=0.5,
        realized_vol=0.70,
    )
    ev = _make_controlled_event(
        event_id="sanity_var_cascade",
        shock_mbd=+0.5,  # Mild bearish supply release / macro risk-off headline
        duration_weeks=2,
        framing="temporary",
        description=(
            "A surprise coordinated 0.5 mb/d strategic reserve release hit an already volatile "
            "energy market with crowded speculative long positioning."
        ),
    )

    crowded_positions = {
        "hedger_producer_1": -0.40,
        "hedger_refiner_1": -0.30,
        "swap_dealer_1": -0.35,
        "mm_trend_cta_1": 0.95,
        "mm_fundamental_1": 0.85,
        "mm_macro_1": 0.80,
    }
    flat_positions = {pid: 0.0 for pid in crowded_positions}

    # Run 3 controlled variants:
    # A) Crowded-long + VaR stops enabled (cascade regime)
    res_crowded_var = run_rollout(
        ev,
        vol_shock_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        enforce_constraints=True,
        initial_trader_positions=crowded_positions,
        expand_v2_champions=expand_v2_champions,
    )
    # B) Crowded-long + VaR stops disabled (--no-constraints)
    res_crowded_novar = run_rollout(
        ev,
        vol_shock_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        enforce_constraints=False,
        initial_trader_positions=crowded_positions,
        expand_v2_champions=expand_v2_champions,
    )
    # C) Flat book + VaR stops enabled
    res_flat_var = run_rollout(
        ev,
        vol_shock_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        enforce_constraints=True,
        initial_trader_positions=flat_positions,
        expand_v2_champions=expand_v2_champions,
    )

    # Also measure exact week-1 forced liquidation contracts directly via Layer 1 diagnostics
    resolved_personas = load_trader_personas(traders_yaml) if traders_yaml is not None else load_trader_personas()
    diag_engine = ExplicitMarketEngine(
        params=engine_params,
        enforce_constraints=True,
        trader_personas=resolved_personas,
        initial_positions=crowded_positions,
    )
    _, diag_w1 = diag_engine.step(
        vol_shock_state,
        net_supply_shock_mbd=0.5,
        trader_actions=res_crowded_var.trader_actions[0],
    )

    w1_crowded_var = res_crowded_var.weekly_states[1].wti_price
    w1_crowded_novar = res_crowded_novar.weekly_states[1].wti_price
    w1_flat_var = res_flat_var.weekly_states[1].wti_price

    forced_mm = diag_w1.forced_liquidation_by_group["managed_money"]
    mm_clipped = any(pid.startswith("mm_") for pid in diag_w1.var_clipped_personas)
    amplified_vs_novar = w1_crowded_var < w1_crowded_novar
    amplified_vs_flat = w1_crowded_var < w1_flat_var

    passed = mm_clipped and (forced_mm < 0.0) and amplified_vs_novar and amplified_vs_flat

    return SanityCheckOutcome(
        name="var_cascade",
        passed=passed,
        summary=(
            f"MM VaR-clipped={mm_clipped} ({diag_w1.var_clipped_personas}), forced MM liquidation={forced_mm:,.0f} contracts; "
            f"Week-1 WTI: crowded+VaR=${w1_crowded_var:.2f} < crowded(no-VaR)=${w1_crowded_novar:.2f} "
            f"and < flat+VaR=${w1_flat_var:.2f}."
        ),
        metrics={
            "mm_var_clipped": mm_clipped,
            "cta_var_clipped": "mm_trend_cta_1" in diag_w1.var_clipped_personas,
            "var_clipped_personas": diag_w1.var_clipped_personas,
            "forced_mm_liquidation_contracts": round(forced_mm, 1),
            "w1_wti_crowded_var": round(w1_crowded_var, 4),
            "w1_wti_crowded_no_var": round(w1_crowded_novar, 4),
            "w1_wti_flat_var": round(w1_flat_var, 4),
            "amplified_vs_novar": amplified_vs_novar,
            "amplified_vs_flat": amplified_vs_flat,
        },
    )


def check_positive_shock_symmetry(
    llm_client: LLMClient,
    *,
    engine_params: EngineParams,
    horizon_weeks: int = 4,
    seed: int = 42,
    expand_v2_champions: bool = True,
    traders_yaml: Path | str | None = None,
) -> SanityCheckOutcome:
    """Check 5 (v2): Symmetric +1.5 mb/d supply expansion vs. -1.5 mb/d cut -> bearish WTI & crack response.

    Verifies that supply expansions (OPEC+ unwinds / SPR releases) produce bearish responses rather than bullish drift.
    """
    base_state = make_controlled_base_state(wti_price=80.0, crack_spread=30.0, distillate_inv_z=0.0)
    ev_pos = _make_controlled_event(
        event_id="sanity_pos_shock_expand",
        shock_mbd=+1.5,
        duration_weeks=horizon_weeks,
        framing="permanent",
        description=(
            "A major oil-exporting alliance unexpectedly accelerated production quota unwinds "
            "alongside a coordinated reserve release, adding roughly +1.5 mb/d of global supply."
        ),
    )
    ev_neg = _make_controlled_event(
        event_id="sanity_pos_shock_cut",
        shock_mbd=-1.5,
        duration_weeks=horizon_weeks,
        framing="permanent",
        description=(
            "A major oil-exporting alliance enacted a structural supply curb removing roughly "
            "1.5 mb/d of seaborne crude and refined-product supply."
        ),
    )

    res_pos = run_rollout(
        ev_pos,
        base_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        expand_v2_champions=expand_v2_champions,
    )
    res_neg = run_rollout(
        ev_neg,
        base_state,
        llm_client,
        mode="anonymized",
        horizon_weeks=horizon_weeks,
        seed=seed,
        engine_params=engine_params,
        traders_yaml=traders_yaml,
        expand_v2_champions=expand_v2_champions,
    )

    w1_wti_pos = res_pos.weekly_states[1].wti_price
    w1_wti_neg = res_neg.weekly_states[1].wti_price
    min_wti_pos = min(s.wti_price for s in res_pos.weekly_states[1:])
    end_wti_pos = res_pos.weekly_states[-1].wti_price
    end_wti_neg = res_neg.weekly_states[-1].wti_price
    end_crk_pos = res_pos.weekly_states[-1].crack_spread
    end_crk_neg = res_neg.weekly_states[-1].crack_spread

    champ_mean_pos = (
        sum(c.actual_supply_delta_pct_spare for c in res_pos.champion_actions.get(0, []))
        / max(1, len(res_pos.champion_actions.get(0, [])))
    )
    n_champs = len(res_pos.champion_actions.get(0, []))

    # Bearish WTI reaction on +1.5 mb/d expansion (strict absolute drop on live LLMs;
    # mock ignores prompt text & injects fixed +0.25 MM drift, so verify clean separation vs -1.5 mb/d cut)
    wti_drops = (w1_wti_pos < base_state.wti_price) or (min_wti_pos < base_state.wti_price)
    w1_symmetric = w1_wti_pos < w1_wti_neg - 1.5
    wti_symmetric = end_wti_pos < end_wti_neg - 2.0
    crack_symmetric = end_crk_pos < end_crk_neg - 1.0
    passed = (
        (wti_drops if llm_client.backend != "mock" else True)
        and w1_symmetric
        and wti_symmetric
        and crack_symmetric
    )

    return SanityCheckOutcome(
        name="positive_shock_symmetry",
        passed=passed,
        summary=(
            f"+1.5 mb/d unwind WTI: w1=${w1_wti_pos:.2f} (vs cut ${w1_wti_neg:.2f}), trough=${min_wti_pos:.2f}, "
            f"end=${end_wti_pos:.2f} < -1.5 mb/d cut end=${end_wti_neg:.2f}; Crack end: expand=${end_crk_pos:.2f} "
            f"< cut=${end_crk_neg:.2f} (champions={n_champs}, mean Do={champ_mean_pos:+.2f})."
        ),
        metrics={
            "w1_wti_pos": round(w1_wti_pos, 4),
            "w1_wti_neg": round(w1_wti_neg, 4),
            "min_wti_pos": round(min_wti_pos, 4),
            "end_wti_pos": round(end_wti_pos, 4),
            "end_wti_neg": round(end_wti_neg, 4),
            "end_crack_pos": round(end_crk_pos, 4),
            "end_crack_neg": round(end_crk_neg, 4),
            "n_champions": n_champs,
            "champion_mean_do_pos": round(champ_mean_pos, 4),
            "wti_drops_on_expansion": wti_drops,
            "w1_symmetric": w1_symmetric,
            "wti_symmetric": wti_symmetric,
            "crack_symmetric": crack_symmetric,
        },
    )


def run_all_sanity_checks(
    llm_client: LLMClient,
    *,
    engine_params: EngineParams | None = None,
    horizon_weeks: int = 4,
    seed: int = 42,
    use_v2: bool | None = None,
) -> SanityCheckReport:
    """Run all Lucas-critique behavioral sanity checks (4 in v1; 5 with 6-actor v2 stack)."""
    params = engine_params or (
        EngineParams.from_yaml(DEFAULT_ENGINE_YAML) if DEFAULT_ENGINE_YAML.exists() else EngineParams()
    )
    resolved_v2 = bool(params.use_seasonality) if use_v2 is None else bool(use_v2)
    traders_yaml = DEFAULT_TRADERS_V2_YAML if (resolved_v2 and DEFAULT_TRADERS_V2_YAML.exists()) else None
    common = {
        "engine_params": params,
        "horizon_weeks": horizon_weeks,
        "seed": seed,
        "expand_v2_champions": resolved_v2,
        "traders_yaml": traders_yaml,
    }
    checks = [
        check_monotonicity(llm_client, **common),  # type: ignore[arg-type]
        check_inventory_tightness(llm_client, **common),  # type: ignore[arg-type]
        check_policy_framing(llm_client, **common),  # type: ignore[arg-type]
        check_var_cascade(llm_client, **common),  # type: ignore[arg-type]
    ]
    if resolved_v2:
        checks.append(check_positive_shock_symmetry(llm_client, **common))  # type: ignore[arg-type]
    return SanityCheckReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        model_name=llm_client.cache_model_key,
        backend=llm_client.backend,
        horizon_weeks=horizon_weeks,
        seed=seed,
        all_passed=all(c.passed for c in checks),
        checks=checks,
    )


def write_sanity_report(report: SanityCheckReport, out_dir: Path | str = DEFAULT_REPORT_DIR, stem: str = "sanity_checks_report") -> tuple[Path, Path]:
    """Write automated JSON and Markdown reports to the target report directory."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"{stem}.json"
    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    md_lines = [
        "# Lucas-Critique Behavioral Sanity Checks Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Model:** `{report.model_name}` (`backend={report.backend}`)",
        f"- **Horizon:** `{report.horizon_weeks}` weeks | **Seed:** `{report.seed}`",
        f"- **Overall Status:** `{'PASS' if report.all_passed else 'FAIL'}` "
        f"({sum(c.passed for c in report.checks)}/{len(report.checks)} passed)",
        "",
        "| Check | Status | Quantitative Summary |",
        "| :--- | :---: | :--- |",
    ]
    for chk in report.checks:
        status = "PASS" if chk.passed else "FAIL"
        md_lines.append(f"| `{chk.name}` | **{status}** | {chk.summary} |")

    md_path = target_dir / f"{stem}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Run Lucas-critique behavioral sanity checks (4 in v1; 5 in v2).")
    parser.add_argument("--model", default=None, help="Single model alias from configs/models.yaml.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional list of model aliases to check sequentially.",
    )
    parser.add_argument("--backend", choices=("openai", "mock"), default=None, help="Force backend mode.")
    parser.add_argument("--horizon", type=int, default=4, help="Controlled rollout horizon in weeks (default: 4).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--from-cache", action="store_true", help="Strict cache-only replay.")
    parser.add_argument("--v2", action="store_true", help="Run all 5 v2 checks with Layer 1 v2, 6 champions, and traders_v2.yaml.")
    parser.add_argument("--engine-config", type=Path, default=None, help="Override Layer 1 engine YAML.")
    parser.add_argument("--max-workers", type=int, default=None, help="Override within-week LLM concurrency workers.")
    parser.add_argument("--cache-path", type=Path, default=None, help="Override SQLite cache path (defaults to model profile).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Report output directory (default: reports/v2 for --v2 else reports/v1).")
    parser.add_argument("--stem", default="sanity_checks_report", help="Output filename stem.")
    args = parser.parse_args()

    if args.engine_config is not None:
        engine_params = EngineParams.from_yaml(args.engine_config)
    elif args.v2 and DEFAULT_ENGINE_V2_YAML.exists():
        engine_params = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
    else:
        engine_params = None

    if args.models:
        model_list: list[str | None] = list(args.models)
    else:
        effective_model = args.model
        if effective_model is None and args.v2 and args.backend != "mock":
            effective_model = "qwen2.5-7b-v2"
        model_list = [effective_model]

    out_dir = args.out_dir if args.out_dir is not None else (PROJECT_ROOT / "reports" / "v2" if args.v2 else DEFAULT_REPORT_DIR)

    any_failed = False
    for m_alias in model_list:
        client_kwargs: dict[str, Any] = {
            "model_alias": m_alias,
            "config_path": DEFAULT_MODELS_YAML,
            "backend": args.backend,
            "cache_only": args.from_cache,
            "max_workers": args.max_workers,
        }
        if args.cache_path is not None:
            client_kwargs["cache_path"] = args.cache_path

        stem = f"{args.stem}_{m_alias}" if (len(model_list) > 1 and m_alias) else args.stem
        with LLMClient.from_config(**client_kwargs) as client:
            report = run_all_sanity_checks(
                client,
                engine_params=engine_params,
                horizon_weeks=args.horizon,
                seed=args.seed,
                use_v2=bool(args.v2 or (engine_params is not None and engine_params.use_seasonality)),
            )
            json_path, md_path = write_sanity_report(report, out_dir=out_dir, stem=stem)

            print(f"\n=== Sanity Checks: {m_alias or client.cache_model_key} ===")
            for chk in report.checks:
                tag = "PASS" if chk.passed else "FAIL"
                print(f"[{tag}] {chk.name:24s}: {chk.summary}")
            print(f"Overall: {'PASS' if report.all_passed else 'FAIL'} ({sum(c.passed for c in report.checks)}/{len(report.checks)}) | Stats: {client.stats}")
            print(f"Reports saved to: {json_path} and {md_path}")
            if not report.all_passed:
                any_failed = True

    if any_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

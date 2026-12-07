"""Layer 2B: Heterogeneous CFTC COT Trader Population (6 personas).

Loads trader persona specs from configs/traders.yaml, maintains a 4-week rolling
memory of market states, weekly realized PnL, VaR-stop feedback, and prior
actions/reflections, queries the LLM for weekly bounded positioning deltas,
and provides category flow aggregation utilities.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Mapping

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


def load_trader_personas(
    config_path: Path | str = DEFAULT_TRADERS_YAML,
) -> list[TraderPersonaConfig]:
    """Load and validate the CFTC COT trader personas from configs/traders.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Trader config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("personas", raw)
    return [TraderPersonaConfig.model_validate(item) for item in entries]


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
    ) -> None:
        self.llm_client = llm_client
        self.personas = list(personas)
        self.memory_window = max(1, int(memory_window))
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
    ) -> tuple[str, str]:
        scale = 1.0 if mode == "named" else (100.0 / max(initial_wti, 1e-6))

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
            "and any VaR stop-outs. Keep `rationale` to 1-2 crisp sentences."
        )

        # Compute quantitative market cues (1w & 4w momentum, ΔInvZ, ΔCrack)
        if self.state_history:
            prev = self.state_history[-1]
            ret_1w_pct = (state.wti_price / prev.wti_price - 1.0) * 100.0
            crack_1w_chg = (state.crack_spread - prev.crack_spread) * scale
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
            f"- CFTC COT Net: Producer={state.cot_net_by_group.producer:,.0f}, "
            f"Swap={state.cot_net_by_group.swap_dealer:,.0f}, "
            f"ManagedMoney={state.cot_net_by_group.managed_money:,.0f}\n"
            f"- {cues_line}\n\n"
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
    ) -> list[TraderAction]:
        """Update weekly PnL, generate TraderActions for all 6 personas, and advance memory."""
        positions = positions_by_persona or {}
        clipped_set = set(var_clipped_last_week or ())
        signals = recent_champion_signals or []
        ref_wti = initial_wti if (initial_wti is not None and initial_wti > 0) else state.wti_price

        self._record_weekly_pnl(state, positions)
        actions: list[TraderAction] = []

        for persona in self.personas:
            sys_prompt, usr_prompt = self._build_prompts(
                persona,
                event=event,
                state=state,
                week_idx=week_idx,
                mode=mode,
                initial_wti=ref_wti,
                current_position=float(positions.get(persona.persona_id, 0.0)),
                was_var_clipped=persona.persona_id in clipped_set,
                recent_champion_signals=signals,
            )
            action = self.llm_client.complete_structured(
                sys_prompt,
                usr_prompt,
                TraderAction,
                seed=seed,
                mock_context={
                    "persona_id": persona.persona_id,
                    "cot_group": persona.cot_group,
                },
            )
            if action.persona_id != persona.persona_id or action.cot_group != persona.cot_group:
                action = action.model_copy(
                    update={"persona_id": persona.persona_id, "cot_group": persona.cot_group}
                )
            self.action_history[persona.persona_id].append(action)
            actions.append(action)

        self.state_history.append(state)
        return actions

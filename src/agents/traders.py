"""Layer 2B: Heterogeneous CFTC COT Trader Population (6 personas).

Loads trader persona specs from configs/traders.yaml, maintains a 4-week rolling
memory of market states and prior actions/reflections, queries the LLM for weekly
bounded positioning decisions, and provides category flow aggregation utilities.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Mapping

import yaml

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
    """Manages the 6 CFTC COT trader personas and their 4-week rolling memory."""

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

    def reset(self) -> None:
        self.state_history.clear()
        self.action_history.clear()

    def _build_prompts(
        self,
        persona: TraderPersonaConfig,
        *,
        event: PolicyEvent,
        state: MarketState,
        week_idx: int,
        mode: RolloutMode,
        current_position: float,
        recent_champion_signals: list[ChampionAction],
    ) -> tuple[str, str]:
        system_prompt = (
            f"You are simulating '{persona.name}' (persona_id='{persona.persona_id}'), "
            f"a futures market participant in the CFTC '{persona.cot_group}' category.\n"
            f"Mandate: {persona.mandate}\n"
            f"Risk parameters: risk_budget={persona.risk_budget:.2f}, "
            f"weekly_99_var_limit={persona.var_limit:.2f}, horizon={persona.horizon_weeks} weeks.\n"
            "Make positioning decisions strictly consistent with your mandate and risk limits."
        )

        hist_lines = [
            f"  - {s.week_date}: WTI=${s.wti_price:.2f}, Crack=${s.crack_spread:.2f}, "
            f"InvZ={s.distillate_inv_z:+.2f}, Vol={s.realized_vol:.2f}"
            for s in self.state_history
        ]
        history_block = "\n".join(hist_lines) if hist_lines else "  (first week of rollout)"

        prev_actions = list(self.action_history[persona.persona_id])
        if prev_actions:
            own_block = "\n".join(
                f"  - delta={a.target_position_delta:+.2f}, conviction={a.conviction:.2f}: {a.rationale}"
                for a in prev_actions
            )
        else:
            own_block = "  (no prior trades in this rollout)"

        if recent_champion_signals:
            champ_block = "\n".join(
                f"  - {c.actor}: public_stance='{c.public_stance}' (export_redirect='{c.export_redirect_intent}')"
                for c in recent_champion_signals
            )
        else:
            champ_block = "  (no new national champion announcements this week)"

        user_prompt = (
            f"Week t={week_idx} ({state.week_date}) — Current Position: {current_position:+.2f} (in [-1, +1])\n"
            f"Active Policy Context ({event.framing}, expected_duration={event.duration_weeks}w):\n"
            f"{event.description_for_mode(mode)}\n\n"
            f"Recent Public Champion Signals (NOTE: public stances only, actual supply may differ):\n"
            f"{champ_block}\n\n"
            f"Recent Market Trajectory (last {self.memory_window} weeks):\n{history_block}\n\n"
            f"Current State ({state.week_date}):\n"
            f"- WTI=${state.wti_price:.2f}/bbl, ULSD=${state.ulsd_price:.2f}/bbl, Crack=${state.crack_spread:.2f}/bbl\n"
            f"- Distillate Inv Z={state.distillate_inv_z:+.2f}, Refinery Util={state.refinery_util:.1f}%, Vol={state.realized_vol:.2f}\n"
            f"- CFTC COT Net: Producer={state.cot_net_by_group.producer:,.0f}, "
            f"Swap={state.cot_net_by_group.swap_dealer:,.0f}, "
            f"ManagedMoney={state.cot_net_by_group.managed_money:,.0f}\n\n"
            f"Your Own Recent Decisions:\n{own_block}\n\n"
            f"Output your TraderAction for persona_id='{persona.persona_id}', cot_group='{persona.cot_group}'."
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
        positions_by_persona: Mapping[str, float] | None = None,
        recent_champion_signals: list[ChampionAction] | None = None,
    ) -> list[TraderAction]:
        """Generate weekly TraderActions for all 6 personas and update rolling memory."""
        positions = positions_by_persona or {}
        signals = recent_champion_signals or []
        actions: list[TraderAction] = []

        for persona in self.personas:
            sys_prompt, usr_prompt = self._build_prompts(
                persona,
                event=event,
                state=state,
                week_idx=week_idx,
                mode=mode,
                current_position=float(positions.get(persona.persona_id, 0.0)),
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

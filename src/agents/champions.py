"""Layer 2A: National Champion Digital Twins (Say-Do Gap).

Loads strictly pre-event facts (as_of_date < event.announcement_date) from
data/dossiers/*.yaml, triggers on t=0, t=4, or >10% cumulative WTI move,
and maps actual_supply_delta_pct_spare deterministically via each actor's
spare capacity (mb/d) into physical supply adjustments for Layer 1.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Iterable

import yaml

from src.llm.client import LLMClient
from src.schemas import ChampionAction, ChampionDossier, MarketState, PolicyEvent, RolloutMode

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOSSIERS_DIR = PROJECT_ROOT / "data" / "dossiers"
DEFAULT_SPARE_CAPACITY_MBD = 1.0


def load_champion_dossiers(
    dossiers_dir: Path | str = DEFAULT_DOSSIERS_DIR,
    *,
    cutoff_date: date | None = None,
) -> dict[str, ChampionDossier]:
    """Load all champion dossiers from YAML, strictly filtering as_of_date < cutoff_date."""
    directory = Path(dossiers_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Dossiers directory not found: {directory}")

    dossiers: dict[str, ChampionDossier] = {}
    for path in sorted(directory.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not raw:
            continue
        dossier = ChampionDossier.model_validate(raw)
        if cutoff_date is not None:
            dossier = dossier.filter_as_of(cutoff_date)
        dossiers[dossier.actor_id] = dossier
    return dossiers


def should_trigger_champions(
    week_idx: int,
    initial_wti: float,
    current_wti: float,
    *,
    last_trigger_wti: float | None = None,
    price_move_threshold: float = 0.10,
) -> bool:
    """Trigger Layer 2A at t=0, t=4, or whenever WTI moves >10% from reference price."""
    if week_idx in (0, 4):
        return True
    ref_price = last_trigger_wti if (last_trigger_wti is not None and last_trigger_wti > 0) else initial_wti
    if ref_price <= 0:
        return False
    return abs(current_wti / ref_price - 1.0) > price_move_threshold


def latest_spare_capacity_mbd(dossier: ChampionDossier | None) -> float:
    """Return the most recent pre-event spare capacity estimate in mb/d."""
    if dossier is None or not dossier.structural_snapshots:
        return DEFAULT_SPARE_CAPACITY_MBD
    latest = max(dossier.structural_snapshots, key=lambda s: s.as_of_date)
    return float(latest.spare_capacity_mbd)


def _format_dossier_context(dossier: ChampionDossier | None, *, mode: RolloutMode) -> str:
    if dossier is None:
        return "No institutional dossier provided (generic ungrounded actor mode)."

    lines: list[str] = []
    if mode == "named":
        lines.append(f"Actor: {dossier.display_name} ({dossier.actor_id})")
    else:
        lines.append(f"Actor ID: {dossier.actor_id} (anonymized scenario)")

    if dossier.structural_snapshots:
        snap = max(dossier.structural_snapshots, key=lambda s: s.as_of_date)
        be = f"${snap.fiscal_breakeven_usd:.1f}/bbl" if snap.fiscal_breakeven_usd is not None else "N/A"
        lines.append(
            f"Latest pre-event structural profile ({snap.as_of_date}): "
            f"fiscal_breakeven={be}, spare_capacity={snap.spare_capacity_mbd:.2f} mb/d, "
            f"export_dependency={snap.export_dependency}, sanction_exposure={snap.sanction_exposure}."
        )
        lines.append(f"Strategic priorities: {snap.notes}")

    if dossier.historical_statements:
        recent_stmts = sorted(dossier.historical_statements, key=lambda s: s.as_of_date)[-3:]
        lines.append("Recent pre-event statements:")
        for stmt in recent_stmts:
            lines.append(f"  - [{stmt.as_of_date}] {stmt.summary}")

    if dossier.compliance_track_record:
        rec = max(dossier.compliance_track_record, key=lambda r: r.as_of_date)
        lines.append(f"Historical Say-Do compliance ({rec.as_of_date}): {rec.announced_vs_actual}")

    return "\n".join(lines)


class ChampionAgentPopulation:
    """Manages the 4 National Champion digital twins and their rolling reflections."""

    def __init__(
        self,
        llm_client: LLMClient,
        dossiers: dict[str, ChampionDossier],
        *,
        use_dossiers: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.dossiers = dossiers
        self.use_dossiers = use_dossiers
        self.memory: dict[str, list[ChampionAction]] = defaultdict(list)

    def reset(self) -> None:
        self.memory.clear()

    def _build_prompts(
        self,
        actor_id: str,
        event: PolicyEvent,
        state: MarketState,
        *,
        week_idx: int,
        mode: RolloutMode,
    ) -> tuple[str, str]:
        dossier = self.dossiers.get(actor_id) if self.use_dossiers else None
        dossier_block = _format_dossier_context(dossier, mode=mode)

        past = self.memory.get(actor_id, [])[-2:]
        if past:
            mem_lines = [
                f"- Prior action: public_stance={a.public_stance}, "
                f"actual_supply_delta_pct_spare={a.actual_supply_delta_pct_spare:+.2f}, "
                f"reflection={a.reflection}"
                for a in past
            ]
            memory_block = "\n".join(mem_lines)
        else:
            memory_block = "No prior actions in this rollout."

        system_prompt = (
            "You are simulating a strategic national energy actor (National Champion) in an energy market world model. "
            "Separate your public political messaging (`public_stance`) from your true physical supply response "
            "(`actual_supply_delta_pct_spare` in [-1, 1] as a fraction of spare capacity) to reflect realistic Say-Do gaps.\n\n"
            f"{dossier_block}"
        )

        user_prompt = (
            f"Rollout Week t={week_idx} ({state.week_date}):\n"
            f"Policy Event ({event.framing}, initial_shock={event.initial_supply_shock_mbd:+.2f} mb/d, "
            f"expected_duration={event.duration_weeks}w):\n"
            f"{event.description_for_mode(mode)}\n\n"
            f"Current Market State:\n"
            f"- WTI Crude: ${state.wti_price:.2f}/bbl\n"
            f"- NY Harbor ULSD: ${state.ulsd_price:.2f}/bbl (Diesel Crack: ${state.crack_spread:.2f}/bbl)\n"
            f"- US Distillate Inventory Z-Score: {state.distillate_inv_z:+.2f} sigma\n"
            f"- US Refinery Utilization: {state.refinery_util:.1f}%\n"
            f"- Realized Volatility (annualized): {state.realized_vol:.2f}\n\n"
            f"Your Recent Memory:\n{memory_block}\n\n"
            f"Decide your ChampionAction for actor='{actor_id}'."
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
        actors: Iterable[str] | None = None,
    ) -> tuple[list[ChampionAction], float]:
        """Run all affected champions and return (actions, net_champion_supply_delta_mbd)."""
        target_actors = list(actors) if actors is not None else list(event.affected_actors)
        actions: list[ChampionAction] = []
        total_supply_delta_mbd = 0.0

        for actor_id in target_actors:
            sys_prompt, usr_prompt = self._build_prompts(
                actor_id, event, state, week_idx=week_idx, mode=mode
            )
            action = self.llm_client.complete_structured(
                sys_prompt,
                usr_prompt,
                ChampionAction,
                seed=seed,
                mock_context={"actor": actor_id},
            )
            # Normalize actor ID in case a small LLM alters casing/formatting
            if action.actor != actor_id:
                action = action.model_copy(update={"actor": actor_id})

            self.memory[actor_id].append(action)
            actions.append(action)

            spare_mbd = latest_spare_capacity_mbd(self.dossiers.get(actor_id))
            total_supply_delta_mbd += action.actual_supply_delta_pct_spare * spare_mbd

        return actions, total_supply_delta_mbd

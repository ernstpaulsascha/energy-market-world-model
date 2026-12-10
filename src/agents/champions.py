"""Layer 2A: National Champion Digital Twins (Say-Do Gap).

Loads strictly pre-event facts (as_of_date < event.announcement_date) from
data/dossiers/*.yaml, triggers on t=0, t=4, or >10% cumulative WTI move,
exposes rivals' prior public stances (preserving the Say-Do Gap), supports
anonymized index-100 framing, and maps actual_supply_delta_pct_spare
deterministically via each actor's real spare capacity (mb/d) into Layer 1.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import math
from pathlib import Path
from typing import Iterable, Literal

import yaml

from src.llm.client import LLMClient
from src.schemas import ChampionAction, ChampionDossier, MarketState, PolicyEvent, RolloutMode

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOSSIERS_DIR = PROJECT_ROOT / "data" / "dossiers"
DEFAULT_SPARE_CAPACITY_MBD = 1.0

REDIRECT_MITIGATION_WEIGHTS: dict[str, float] = {
    "low": 0.10,
    "medium": 0.25,
    "high": 0.45,
}

V2_EXTRA_CHAMPION_ACTORS: tuple[str, ...] = (
    "eu_iea_bloc",
    "india_asian_refiners",
)

# Actors capable of physical crude/product export rerouting or swing refining arbitrage
# (excludes consuming-only import/SPR blocs such as eu_iea_bloc).
REROUTING_CAPABLE_ACTORS: frozenset[str] = frozenset(
    {
        "saudi_arabia",
        "russia",
        "us_producers_spr",
        "china_soes",
        "india_asian_refiners",
    }
)

ANONYMIZED_ACTOR_LABELS: dict[str, str] = {
    "saudi_arabia": "Swing Exporter A",
    "russia": "Sanctioned Exporter B",
    "us_producers_spr": "Private Producer & Strategic Reserve Bloc C",
    "china_soes": "Major Importer & State Refining Bloc D",
    "eu_iea_bloc": "Consuming & Strategic Reserve Bloc E",
    "india_asian_refiners": "Swing Refining & Arbitrage Hub F",
}


_DOSSIER_DIR_CACHE: dict[tuple[Path, tuple[tuple[str, int], ...]], dict[str, ChampionDossier]] = {}


def load_champion_dossiers(
    dossiers_dir: Path | str = DEFAULT_DOSSIERS_DIR,
    *,
    cutoff_date: date | None = None,
) -> dict[str, ChampionDossier]:
    """Load all champion dossiers from YAML, strictly filtering as_of_date < cutoff_date."""
    directory = Path(dossiers_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Dossiers directory not found: {directory}")

    yaml_paths = sorted(directory.glob("*.yaml"))
    cache_key = (directory.resolve(), tuple((p.name, p.stat().st_mtime_ns) for p in yaml_paths))
    base_dossiers = _DOSSIER_DIR_CACHE.get(cache_key)
    if base_dossiers is None:
        base_dossiers = {}
        for path in yaml_paths:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not raw:
                continue
            dossier = ChampionDossier.model_validate(raw)
            base_dossiers[dossier.actor_id] = dossier
        _DOSSIER_DIR_CACHE[cache_key] = base_dossiers

    if cutoff_date is None:
        return dict(base_dossiers)
    return {actor_id: d.filter_as_of(cutoff_date) for actor_id, d in base_dossiers.items()}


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


def compute_export_redirect_mitigation(
    actions: Iterable[ChampionAction],
    *,
    max_mitigation: float = 0.50,
    aggregation: Literal["max", "weighted"] = "max",
) -> float:
    """Compute fraction of a negative supply/embargo shock offset by trade-flow rerouting.

    Modes:
      - `max` (v1 frozen default): highest active redirect intent across actions, capped at
        `max_mitigation`.
      - `weighted` (v2 anti-saturation): confidence-weighted mean across rerouting-capable
        exporting/refining actors (excluding consuming-only blocs like `eu_iea_bloc`), so a
        single actor outputting 'high' among 6 champions does not saturate the 45% cap.
    """
    action_list = list(actions)
    if not action_list:
        return 0.0

    if aggregation == "weighted":
        eligible = [a for a in action_list if a.actor in REROUTING_CAPABLE_ACTORS]
        pool = eligible if eligible else action_list
        num = sum(
            REDIRECT_MITIGATION_WEIGHTS.get(a.export_redirect_intent, 0.0) * max(0.1, float(a.confidence))
            for a in pool
        )
        den = sum(max(0.1, float(a.confidence)) for a in pool)
        raw = num / den if den > 0.0 else 0.0
        return min(float(max_mitigation), raw)

    weights = [REDIRECT_MITIGATION_WEIGHTS.get(a.export_redirect_intent, 0.0) for a in action_list]
    return min(float(max_mitigation), max(weights))


def compute_incremental_champion_supply_delta_mbd(
    actions: Iterable[ChampionAction],
    dossiers: dict[str, ChampionDossier],
    *,
    initial_supply_shock_mbd: float,
    primary_actor: str | None = None,
) -> float:
    """Sum champion physical supply deltas (mb/d) without double-counting the initiating PolicyEvent shock.

    Each champion reports its full physical delta (`actual_supply_delta_pct_spare`, directly
    comparable to JODI/IEA realized deltas). Because `PolicyEvent.initial_supply_shock_mbd`
    already injects the baseline policy shock into Layer 1, any same-sign portion of the
    primary affected actor's (`event.affected_actors[0]`) physical change up to
    `abs(initial_supply_shock_mbd)` is deducted before adding to Layer 1's net shock.
    Opposite-sign mitigation, extra escalation beyond the baseline shock, and all other
    actors' responses pass through in full.
    """
    total_mbd = 0.0
    for action in actions:
        spare_mbd = latest_spare_capacity_mbd(dossiers.get(action.actor))
        delta_mbd = action.actual_supply_delta_pct_spare * spare_mbd
        if (
            primary_actor is not None
            and action.actor == primary_actor
            and initial_supply_shock_mbd != 0.0
            and delta_mbd * initial_supply_shock_mbd > 0.0
        ):
            overlap = math.copysign(min(abs(delta_mbd), abs(initial_supply_shock_mbd)), delta_mbd)
            delta_mbd -= overlap
        total_mbd += delta_mbd
    return total_mbd


def _display_actor(actor_id: str, mode: RolloutMode) -> str:
    if mode == "named":
        return actor_id
    return ANONYMIZED_ACTOR_LABELS.get(actor_id, f"Actor_{actor_id}")


def _format_dossier_context(
    dossier: ChampionDossier | None,
    *,
    mode: RolloutMode,
    current_wti: float,
) -> str:
    if dossier is None:
        return "No institutional dossier provided (generic ungrounded actor mode)."

    lines: list[str] = []
    if mode == "named":
        lines.append(f"Actor: {dossier.display_name} (id={dossier.actor_id})")
    else:
        lines.append(f"Actor: {_display_actor(dossier.actor_id, mode)} (anonymized)")

    if dossier.structural_snapshots:
        snap = max(dossier.structural_snapshots, key=lambda s: s.as_of_date)
        if snap.fiscal_breakeven_usd is not None:
            gap_pct = (current_wti / snap.fiscal_breakeven_usd - 1.0) * 100.0
            if mode == "named":
                be_str = (
                    f"${snap.fiscal_breakeven_usd:.1f}/bbl "
                    f"(current WTI is {current_wti - snap.fiscal_breakeven_usd:+.1f}/bbl, {gap_pct:+.1f}% vs breakeven)"
                )
            else:
                be_str = f"current benchmark is {gap_pct:+.1f}% vs fiscal breakeven"
        else:
            be_str = "N/A (net importer / refiner)"

        date_tag = f" ({snap.as_of_date})" if mode == "named" else ""
        lines.append(
            f"Structural profile{date_tag}: fiscal_breakeven={be_str}; "
            f"spare_capacity={snap.spare_capacity_mbd:.2f} mb/d; "
            f"export_dependency={snap.export_dependency}; sanction_exposure={snap.sanction_exposure}."
        )
        lines.append(f"Strategic priorities: {snap.notes}")

    if dossier.historical_statements and mode == "named":
        recent_stmts = sorted(dossier.historical_statements, key=lambda s: s.as_of_date)[-2:]
        lines.append("Recent pre-event statements:")
        for stmt in recent_stmts:
            lines.append(f"  - [{stmt.as_of_date}] {stmt.summary}")

    if dossier.compliance_track_record:
        rec = max(dossier.compliance_track_record, key=lambda r: r.as_of_date)
        lines.append(f"Historical Say-Do compliance: {rec.announced_vs_actual}")

    return "\n".join(lines)


class ChampionAgentPopulation:
    """Manages the 4 National Champion digital twins, peer signals, and rolling reflections."""

    def __init__(
        self,
        llm_client: LLMClient,
        dossiers: dict[str, ChampionDossier],
        *,
        use_dossiers: bool = True,
        max_workers: int | None = None,
        prompt_style: Literal["v1", "v2"] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.dossiers = dossiers
        self.use_dossiers = use_dossiers
        self.max_workers = max(1, int(llm_client.config.max_workers if max_workers is None else max_workers))
        self.prompt_style: Literal["v1", "v2"] = (
            llm_client.config.prompt_style if prompt_style is None else prompt_style
        )
        self.memory: dict[str, list[ChampionAction]] = defaultdict(list)
        self.last_round_signals: list[ChampionAction] = []

    def reset(self) -> None:
        self.memory.clear()
        self.last_round_signals.clear()

    def _build_prompts(
        self,
        actor_id: str,
        event: PolicyEvent,
        state: MarketState,
        *,
        week_idx: int,
        mode: RolloutMode,
        initial_wti: float,
    ) -> tuple[str, str]:
        dossier = self.dossiers.get(actor_id) if self.use_dossiers else None
        dossier_block = _format_dossier_context(dossier, mode=mode, current_wti=state.wti_price)

        past = self.memory.get(actor_id, [])[-2:]
        if past:
            memory_block = "\n".join(
                f"  - stance={a.public_stance}, actual_delta={a.actual_supply_delta_pct_spare:+.2f}, "
                f"redirect={a.export_redirect_intent}: {a.reflection}"
                for a in past
            )
        else:
            memory_block = "  (no prior actions in this rollout)"

        peer_signals = [a for a in self.last_round_signals if a.actor != actor_id]
        if peer_signals:
            peer_block = "\n".join(
                f"  - {_display_actor(a.actor, mode)}: public_stance={a.public_stance}, "
                f"export_redirect={a.export_redirect_intent}"
                for a in peer_signals
            )
        else:
            peer_block = "  (none yet — initial response round)"

        if mode == "named":
            header = f"Rollout Week t={week_idx} ({state.week_date})"
            price_block = (
                f"- WTI Crude: ${state.wti_price:.2f}/bbl ({(state.wti_price / initial_wti - 1.0) * 100:+.1f}% vs t=0)\n"
                f"- NY Harbor ULSD: ${state.ulsd_price:.2f}/bbl (Diesel Crack: ${state.crack_spread:.2f}/bbl)"
            )
        else:
            scale = 100.0 / max(initial_wti, 1e-6)
            header = f"Rollout Week t={week_idx} (anonymized index: t=0 crude = 100.0)"
            price_block = (
                f"- Benchmark Crude Index: {state.wti_price * scale:.1f} "
                f"({(state.wti_price / initial_wti - 1.0) * 100:+.1f}% vs t=0)\n"
                f"- Distillate Index: {state.ulsd_price * scale:.1f} "
                f"(Crack Index Spread: {state.crack_spread * scale:.1f})"
            )

        if self.prompt_style == "v2":
            system_prompt = (
                "You are simulating a strategic national energy actor (National Champion) in an energy market world model.\n"
                "Rules:\n"
                "1. Ground your decision in your structural profile (fiscal breakeven, spare capacity, sanction exposure).\n"
                "2. Explicitly distinguish `public_stance` (political messaging / 'Say') from "
                "`actual_supply_delta_pct_spare` in [-1.0, +1.0] (true physical adjustment as fraction of spare capacity / 'Do'; "
                "0.0 = unchanged, +0.25 = deploy 25% of spare capacity, -0.25 = cut by 25% of spare capacity).\n"
                "3. Distinguish temporary shocks from permanent structural embargoes, AND respect shock direction symmetrically: "
                "when `initial_direct_impact > 0` (supply expansion / quota unwind / SPR release), treat it as a BEARISH supply "
                "addition—participating actors should expand/release (`>= 0.0`, stance `'expand'`/`'release_spr'`) rather than "
                "defaulting to a cut unless crude plunges well below fiscal breakeven.\n"
                "4. Keep `reflection` to ONE crisp sentence (<=20 words).\n\n"
                f"{dossier_block}"
            )
            shock_dir_tag = (
                "SUPPLY EXPANSION / INCREASE"
                if event.initial_supply_shock_mbd > 0.0
                else ("SUPPLY DISRUPTION / CUT" if event.initial_supply_shock_mbd < 0.0 else "NEUTRAL POLICY")
            )
            shock_header = (
                f"Policy Shock ({shock_dir_tag}, framing={event.framing}, "
                f"initial_direct_impact={event.initial_supply_shock_mbd:+.2f} mb/d, "
                f"expected_duration={event.duration_weeks} weeks):"
            )
        else:
            system_prompt = (
                "You are simulating a strategic national energy actor (National Champion) in an energy market world model.\n"
                "Rules:\n"
                "1. Ground your decision in your structural profile (fiscal breakeven, spare capacity, sanction exposure).\n"
                "2. Explicitly distinguish `public_stance` (political messaging / 'Say') from "
                "`actual_supply_delta_pct_spare` in [-1.0, +1.0] (true physical adjustment as fraction of spare capacity / 'Do'; "
                "0.0 = unchanged, +0.25 = deploy 25% of spare capacity, -0.25 = cut by 25% of spare capacity).\n"
                "3. Distinguish temporary shocks (short duration, wait-and-see) from permanent structural embargoes.\n"
                "4. Keep `reflection` to 1-2 crisp sentences.\n\n"
                f"{dossier_block}"
            )
            shock_header = (
                f"Policy Shock (framing={event.framing}, initial_direct_impact={event.initial_supply_shock_mbd:+.2f} mb/d, "
                f"expected_duration={event.duration_weeks} weeks):"
            )

        user_prompt = (
            f"{header}\n"
            f"{shock_header}\n"
            f"{event.description_for_mode(mode)}\n\n"
            f"Current Market State:\n"
            f"{price_block}\n"
            f"- US Distillate Inventory Z-Score: {state.distillate_inv_z:+.2f} sigma\n"
            f"- US Refinery Utilization: {state.refinery_util:.1f}%\n"
            f"- Annualized Volatility: {state.realized_vol:.2f}\n\n"
            f"Other Champions' Latest Public Signals:\n{peer_block}\n\n"
            f"Your Own Recent Memory:\n{memory_block}\n\n"
            f"Output your ChampionAction with actor='{actor_id}'."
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
        actors: Iterable[str] | None = None,
    ) -> tuple[list[ChampionAction], float]:
        """Run all affected champions and return (actions, net_champion_supply_delta_mbd)."""
        target_actors = list(actors) if actors is not None else list(event.affected_actors)
        ref_wti = initial_wti if (initial_wti is not None and initial_wti > 0) else state.wti_price

        # Pre-build all prompts on the main thread in exact target_actors order (read-only over state/memory)
        prompt_jobs: list[tuple[str, str, str]] = [
            (
                actor_id,
                *self._build_prompts(
                    actor_id,
                    event,
                    state,
                    week_idx=week_idx,
                    mode=mode,
                    initial_wti=ref_wti,
                ),
            )
            for actor_id in target_actors
        ]

        def _query_one(job: tuple[str, str, str]) -> ChampionAction:
            actor_id, sys_prompt, usr_prompt = job
            return self.llm_client.complete_structured(
                sys_prompt,
                usr_prompt,
                ChampionAction,
                seed=seed,
                mock_context={"actor": actor_id},
            )

        effective_workers = min(self.max_workers, len(prompt_jobs))
        if effective_workers > 1:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                raw_actions = list(pool.map(_query_one, prompt_jobs))
        else:
            raw_actions = [_query_one(job) for job in prompt_jobs]

        # Re-apply results strictly in deterministic target_actors order
        actions: list[ChampionAction] = []
        total_supply_delta_mbd = 0.0
        for actor_id, action in zip(target_actors, raw_actions):
            if action.actor != actor_id:
                action = action.model_copy(update={"actor": actor_id})

            self.memory[actor_id].append(action)
            actions.append(action)

            spare_mbd = latest_spare_capacity_mbd(self.dossiers.get(actor_id))
            total_supply_delta_mbd += action.actual_supply_delta_pct_spare * spare_mbd

        self.last_round_signals = list(actions)
        return actions, total_supply_delta_mbd

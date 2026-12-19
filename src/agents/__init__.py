"""Layer 2A (National Champions) and Layer 2B (CFTC COT Traders) agents."""

from __future__ import annotations

from typing import Any

_CHAMP_EXPORTS = {
    "ANONYMIZED_ACTOR_LABELS",
    "DEFAULT_DOSSIERS_DIR",
    "V2_EXTRA_CHAMPION_ACTORS",
    "ChampionAgentPopulation",
    "REROUTING_CAPABLE_ACTORS",
    "compute_export_redirect_mitigation",
    "compute_incremental_champion_supply_delta_mbd",
    "latest_spare_capacity_mbd",
    "load_champion_dossiers",
    "should_trigger_champions",
}
_TRADER_EXPORTS = {
    "COTPositionStats",
    "DEFAULT_COT_POSITION_STATS_2010_2021",
    "DEFAULT_TRADERS_V2_YAML",
    "DEFAULT_TRADERS_YAML",
    "TERM_STRUCTURE_PROXY_COEFS_2010_2021",
    "TraderPopulation",
    "aggregate_desired_flows_by_group",
    "compute_cot_position_stats",
    "estimate_storage_implied_term_structure",
    "infer_initial_trader_positions",
    "load_trader_personas",
}

__all__ = sorted(_CHAMP_EXPORTS | _TRADER_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _CHAMP_EXPORTS:
        from src.agents import champions

        return getattr(champions, name)
    if name in _TRADER_EXPORTS:
        from src.agents import traders

        return getattr(traders, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Layer 2A (National Champions) and Layer 2B (CFTC COT Traders) agents."""

from __future__ import annotations

from typing import Any

_CHAMP_EXPORTS = {
    "DEFAULT_DOSSIERS_DIR",
    "ChampionAgentPopulation",
    "compute_export_redirect_mitigation",
    "latest_spare_capacity_mbd",
    "load_champion_dossiers",
    "should_trigger_champions",
}
_TRADER_EXPORTS = {
    "DEFAULT_TRADERS_YAML",
    "TraderPopulation",
    "aggregate_desired_flows_by_group",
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

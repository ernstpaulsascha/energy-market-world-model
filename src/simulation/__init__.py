"""Multi-week coupled simulation rollout package."""

from __future__ import annotations

from typing import Any

_ROLLOUT_EXPORTS = {
    "DEFAULT_EVENTS_YAML",
    "DEFAULT_PANEL_PARQUET",
    "get_event_by_id",
    "load_golden_events",
    "load_initial_macro_context_from_panel",
    "load_initial_state_from_panel",
    "run_rollout",
}

__all__ = sorted(_ROLLOUT_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _ROLLOUT_EXPORTS:
        from src.simulation import rollout

        return getattr(rollout, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

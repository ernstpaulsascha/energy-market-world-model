"""Evaluation metrics and Lucas-critique sanity checks."""

from __future__ import annotations

from typing import Any

_SANITY_EXPORTS = {
    "SanityCheckOutcome",
    "SanityCheckReport",
    "check_inventory_tightness",
    "check_monotonicity",
    "check_policy_framing",
    "check_var_cascade",
    "make_controlled_base_state",
    "run_all_sanity_checks",
    "write_sanity_report",
}

__all__ = sorted(_SANITY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SANITY_EXPORTS:
        from src.eval import sanity_checks

        return getattr(sanity_checks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

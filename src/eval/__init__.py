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
_METRICS_EXPORTS = {
    "EventMetrics",
    "compare_models_on_event",
    "evaluate_rollout",
    "format_metrics_table",
    "load_ground_truth_states",
}

__all__ = sorted(_SANITY_EXPORTS | _METRICS_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SANITY_EXPORTS:
        from src.eval import sanity_checks

        return getattr(sanity_checks, name)
    if name in _METRICS_EXPORTS:
        from src.eval import metrics

        return getattr(metrics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

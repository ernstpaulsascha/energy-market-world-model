"""Evaluation metrics and Lucas-critique sanity checks."""

from __future__ import annotations

from typing import Any

_SANITY_EXPORTS = {
    "SanityCheckOutcome",
    "SanityCheckReport",
    "check_inventory_tightness",
    "check_monotonicity",
    "check_policy_framing",
    "check_positive_shock_symmetry",
    "check_var_cascade",
    "make_controlled_base_state",
    "run_all_sanity_checks",
    "write_sanity_report",
}
_METRICS_EXPORTS = {
    "DEFAULT_REALIZED_DELTAS_YAML",
    "EventMetrics",
    "compare_models_on_event",
    "evaluate_rollout",
    "format_metrics_table",
    "load_ground_truth_states",
    "load_realized_champion_deltas",
}
_UNC_EXPORTS = {
    "UncertaintyDecomposition",
    "compute_uncertainty_calibration",
    "decompose_rollout_uncertainty",
    "run_multi_model_uncertainty",
}

__all__ = sorted(_SANITY_EXPORTS | _METRICS_EXPORTS | _UNC_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SANITY_EXPORTS:
        from src.eval import sanity_checks

        return getattr(sanity_checks, name)
    if name in _METRICS_EXPORTS:
        from src.eval import metrics

        return getattr(metrics, name)
    if name in _UNC_EXPORTS:
        from src.eval import uncertainty

        return getattr(uncertainty, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

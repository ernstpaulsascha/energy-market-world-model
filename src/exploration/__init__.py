"""Layer 3 active counterfactual exploration via UCB search."""

from __future__ import annotations

from typing import Any

_UCB_EXPORTS = {
    "CounterfactualScenario",
    "ScenarioEvaluation",
    "UCBExplorationReport",
    "build_scenario_grid",
    "build_two_sided_scenario_grid",
    "build_ucb_report_from_evals",
    "evaluate_scenario",
    "run_ucb_benchmark",
    "save_ucb_artifacts",
}

__all__ = sorted(_UCB_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _UCB_EXPORTS:
        from src.exploration import ucb_search

        return getattr(ucb_search, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

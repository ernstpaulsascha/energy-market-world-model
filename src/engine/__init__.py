"""Layer 1 explicit market clearing engine and calibration utilities."""

from __future__ import annotations

from typing import Any

_ENGINE_EXPORTS = {
    "DEFAULT_ENGINE_YAML",
    "EngineParams",
    "ExplicitMarketEngine",
    "StepDiagnostics",
    "TraderBookEntry",
}
_CAL_EXPORTS = {
    "CalibrationReport",
    "calibrate_engine_params",
    "evaluate_standalone_oos",
    "tune_layer1_layer2_adapters",
}

__all__ = sorted(_ENGINE_EXPORTS | _CAL_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _ENGINE_EXPORTS:
        from src.engine import market_engine

        return getattr(market_engine, name)
    if name in _CAL_EXPORTS:
        from src.engine import calibrate

        return getattr(calibrate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

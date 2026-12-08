"""Baseline forecasters (ARX/GARCH and Direct End-to-End LLM)."""

from __future__ import annotations

from typing import Any

_ARX_EXPORTS = {"run_arx_garch_baseline"}
_DIRECT_EXPORTS = {"DirectLLMForecast", "run_direct_llm_baseline"}

__all__ = sorted(_ARX_EXPORTS | _DIRECT_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _ARX_EXPORTS:
        from src.baselines import arx_garch

        return getattr(arx_garch, name)
    if name in _DIRECT_EXPORTS:
        from src.baselines import direct_llm

        return getattr(direct_llm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

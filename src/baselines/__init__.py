"""Baseline forecasters (ARX/GARCH, Direct End-to-End LLM, Chronos TSFM, and Compact RSSM)."""

from __future__ import annotations

from typing import Any

_ARX_EXPORTS = {"run_arx_garch_baseline"}
_DIRECT_EXPORTS = {"DirectLLMForecast", "run_direct_llm_baseline"}
_CHRONOS_EXPORTS = {"DEFAULT_CHRONOS_MODEL", "load_chronos_cached_quantiles", "run_chronos_baseline"}
_RSSM_EXPORTS = {"CompactRSSM", "fit_compact_rssm", "run_rssm_baseline"}

__all__ = sorted(_ARX_EXPORTS | _DIRECT_EXPORTS | _CHRONOS_EXPORTS | _RSSM_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _ARX_EXPORTS:
        from src.baselines import arx_garch

        return getattr(arx_garch, name)
    if name in _DIRECT_EXPORTS:
        from src.baselines import direct_llm

        return getattr(direct_llm, name)
    if name in _CHRONOS_EXPORTS:
        from src.baselines import chronos_baseline

        return getattr(chronos_baseline, name)
    if name in _RSSM_EXPORTS:
        from src.baselines import rssm_baseline

        return getattr(rssm_baseline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

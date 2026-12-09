"""LLM client and deterministic disk cache.

Exports are resolved lazily (PEP 562) so running `python -m src.llm.client`
does not trigger a runpy RuntimeWarning from eager submodule import.
"""

from __future__ import annotations

from typing import Any

_CACHE_EXPORTS = {"DEFAULT_CACHE_PATH", "DEFAULT_V2_CACHE_PATH", "DiskCache", "hash_prompt"}
_CLIENT_EXPORTS = {
    "CacheMissError",
    "ClientStats",
    "LLMClient",
    "ModelConfig",
    "StructuredOutputError",
    "extract_json_object",
    "load_model_config",
}

__all__ = sorted(_CACHE_EXPORTS | _CLIENT_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _CACHE_EXPORTS:
        from src.llm import cache

        return getattr(cache, name)
    if name in _CLIENT_EXPORTS:
        from src.llm import client

        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

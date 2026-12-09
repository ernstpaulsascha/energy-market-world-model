"""OpenAI-compatible LLM client (configured for local Ollama) with disk caching,
strict Pydantic JSON validation + 2-try repair, and deterministic `--backend mock`.

Quick smoke tests:
  uv run python -m src.llm.client --backend mock
  uv run python -m src.llm.client --model qwen2.5-7b
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import random
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.llm.cache import DEFAULT_CACHE_PATH, DiskCache, hash_prompt
from src.schemas import ChampionAction, TraderAction

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_YAML = PROJECT_ROOT / "configs" / "models.yaml"

T = TypeVar("T", bound=BaseModel)
_UNSET: Any = object()
_ENV_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*))?\}$")


def _expand_env_value(value: str) -> str:
    """Expand `${VAR}` or `${VAR:-default}` placeholders using environment variables."""
    match = _ENV_PATTERN.match(value.strip())
    if not match:
        return value
    env_var, default = match.group(1), match.group(2)
    env_val = os.environ.get(env_var)
    if env_val is not None and env_val != "":
        return env_val
    return default if default is not None else ""


class CacheMissError(RuntimeError):
    """Raised in cache-only (`--from-cache`) mode when a prompt is not cached."""


class StructuredOutputError(RuntimeError):
    """Raised when an LLM fails to produce valid Pydantic JSON after all repair attempts."""


class ModelConfig(BaseModel):
    """Single model entry loaded from configs/models.yaml."""

    model_config = ConfigDict(extra="forbid")

    alias: str = Field(..., min_length=1)
    provider: Literal["ollama", "openai", "mock"]
    model: str = Field(..., min_length=1)
    base_url: str | None = None
    api_key: str = "ollama"
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=400, ge=16)
    max_workers: int = Field(default=1, ge=1, le=32)
    prompt_style: Literal["v1", "v2"] = "v1"
    cache_path: str | None = None
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    response_format: Literal["json_object", "none"] = "json_object"
    extra_body: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ClientStats:
    cache_hits: int = 0
    cache_misses: int = 0
    api_calls: int = 0
    repairs_attempted: int = 0
    repairs_succeeded: int = 0


def load_model_config(
    model_alias: str | None = None,
    config_path: Path | str = DEFAULT_MODELS_YAML,
) -> ModelConfig:
    """Load a model configuration entry from configs/models.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Model config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models_map = raw.get("models", {})
    alias = model_alias or raw.get("default_model")
    if not alias or alias not in models_map:
        available = sorted(models_map.keys())
        raise KeyError(f"Unknown model alias '{alias}'. Available in {path.name}: {available}")

    entry = dict(models_map[alias])
    # Allow ${ENV_VAR} and ${ENV_VAR:-default} expansion in api_key and base_url
    entry["api_key"] = _expand_env_value(str(entry.get("api_key", "ollama")))
    if entry.get("base_url") is not None:
        entry["base_url"] = _expand_env_value(str(entry["base_url"]))

    # Optional environment override for hardware-specific concurrency (e.g. RTX 5090 vs Mac)
    env_workers = os.environ.get("EMWM_MAX_WORKERS")
    if env_workers and entry.get("provider") != "mock":
        entry["max_workers"] = int(env_workers)

    return ModelConfig(alias=alias, **entry)


def extract_json_object(raw_text: str) -> str:
    """Strip markdown fences / prose preamble and extract the outermost JSON object."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty LLM response; expected a JSON object.")

    # 1. Strip fenced ```json ... ``` blocks if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # 2. Fast path if already clean JSON object
    if text.startswith("{") and text.endswith("}"):
        return text

    # 3. Balanced brace scan ignoring braces inside JSON string literals
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in response: {raw_text[:200]!r}")

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]

    raise ValueError(f"Unclosed JSON object in response: {raw_text[:200]!r}")


def _build_schema_instruction(response_model: type[BaseModel], *, compact: bool = False) -> str:
    if compact:
        schema_json = json.dumps(response_model.model_json_schema(), separators=(",", ":"))
    else:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    return (
        "\n\nOUTPUT CONTRACT (STRICT):\n"
        "Respond with a SINGLE valid JSON object conforming strictly to this JSON Schema. "
        "Do not include markdown code fences, comments, or any text outside the JSON object.\n"
        f"{schema_json}"
    )


def _deterministic_rng(prompt_hash: str, seed: int, model_key: str = "") -> random.Random:
    tag = f"{prompt_hash}:{seed}" if not model_key else f"{model_key}:{prompt_hash}:{seed}"
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    int_seed = int.from_bytes(digest[:8], "big")
    return random.Random(int_seed)


def _generate_mock_response(
    response_model: type[T],
    *,
    prompt_hash: str,
    seed: int,
    model_key: str = "",
    mock_context: dict[str, Any] | None = None,
) -> T:
    """Produce a deterministic, schema-valid mock response for fast offline testing."""
    rng = _deterministic_rng(prompt_hash, seed, model_key=model_key)
    ctx = mock_context or {}
    # Give alternate mock families systematic biases so 2- and 3-family tests exercise epistemic disagreement
    if "alt" in model_key:
        family_shift = 0.08
    elif "third" in model_key:
        family_shift = -0.07
    else:
        family_shift = 0.0

    if response_model is ChampionAction:
        actor = str(ctx.get("actor", "saudi_arabia"))
        stances = ("cut", "hold_quota", "expand", "retaliate", "release_spr")
        redirects = ("low", "medium", "high")
        stance = str(ctx.get("public_stance", rng.choice(stances)))
        # Keep mock Say-Do behavior plausible and bounded in [-1, 1]
        base_delta = {
            "cut": -0.35,
            "retaliate": -0.50,
            "hold_quota": 0.0,
            "expand": 0.35,
            "release_spr": 0.45,
        }.get(stance, 0.0)
        delta = max(-1.0, min(1.0, round(base_delta + family_shift + rng.uniform(-0.15, 0.15), 3)))
        payload: dict[str, Any] = {
            "actor": actor,
            "reflection": (
                f"[mock] {actor} weighs fiscal stability, spare capacity, and market balance "
                f"and selects public stance '{stance}' with supply delta {delta:+.2f}."
            ),
            "public_stance": stance,
            "actual_supply_delta_pct_spare": delta,
            "export_redirect_intent": str(ctx.get("export_redirect_intent", rng.choice(redirects))),
            "confidence": round(rng.uniform(0.55, 0.90), 3),
        }
        return response_model.model_validate(payload)

    if response_model is TraderAction:
        persona_id = str(ctx.get("persona_id", "mock_trader_1"))
        cot_group = str(ctx.get("cot_group", "managed_money"))
        # Give distinct directional bias by COT group so mock rollouts exhibit realistic heterogeneity
        group_bias = {
            "producer": -0.20,
            "swap_dealer": 0.0,
            "managed_money": 0.25,
        }.get(cot_group, 0.0)
        delta = max(-1.0, min(1.0, round(group_bias + family_shift + rng.uniform(-0.45, 0.45), 3)))
        payload = {
            "persona_id": persona_id,
            "cot_group": cot_group,
            "rationale": (
                f"[mock] {persona_id} ({cot_group}) adjusts exposure by {delta:+.2f} "
                "given current crack spread, distillate tightness, and volatility."
            ),
            "target_position_delta": delta,
            "conviction": round(rng.uniform(0.45, 0.85), 3),
        }
        return response_model.model_validate(payload)

    # Generic fallback for other Pydantic models (e.g., Direct LLM forecast schema on Day 5)
    if "mock_payload" in ctx:
        return response_model.model_validate(ctx["mock_payload"])

    raise ValueError(
        f"No built-in mock generator for schema {response_model.__name__}. "
        "Pass `mock_context={'mock_payload': ...}` or add a handler in src/llm/client.py."
    )


class LLMClient:
    """Unified OpenAI-compatible (Ollama) + mock client with SQLite caching and JSON repair."""

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        cache: DiskCache | None = None,
        backend: Literal["openai", "mock"] | None = None,
        cache_only: bool = False,
        max_retries: int = 2,
        openai_client: Any | None = None,
    ) -> None:
        self.config = model_config
        self.cache = cache
        self.backend: Literal["openai", "mock"] = (
            backend if backend is not None else ("mock" if model_config.provider == "mock" else "openai")
        )
        self.cache_only = cache_only
        self.max_retries = max(0, int(max_retries))
        self.stats = ClientStats()
        self._stats_lock = threading.Lock()
        self._openai_client = openai_client

        if self.backend == "openai" and self._openai_client is None and not self.cache_only:
            self._openai_client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key or "ollama",
                timeout=self.config.timeout_seconds,
            )

    def _inc_stat(self, field_name: str, delta: int = 1) -> None:
        with self._stats_lock:
            setattr(self.stats, field_name, getattr(self.stats, field_name) + delta)

    @classmethod
    def from_config(
        cls,
        model_alias: str | None = None,
        *,
        config_path: Path | str = DEFAULT_MODELS_YAML,
        backend: Literal["openai", "mock"] | None = None,
        cache_path: Path | str | None = _UNSET,
        cache_only: bool = False,
        max_retries: int = 2,
        max_workers: int | None = None,
    ) -> LLMClient:
        """Construct an LLMClient from configs/models.yaml."""
        effective_alias = "mock" if (backend == "mock" and model_alias is None) else model_alias
        cfg = load_model_config(effective_alias, config_path=config_path)
        if max_workers is not None:
            cfg = cfg.model_copy(update={"max_workers": int(max_workers)})

        if cache_path is _UNSET:
            if cfg.cache_path:
                cfg_cache = Path(cfg.cache_path)
                resolved_cache: Path | None = cfg_cache if cfg_cache.is_absolute() else (PROJECT_ROOT / cfg_cache)
            else:
                resolved_cache = DEFAULT_CACHE_PATH
        elif cache_path is None:
            resolved_cache = None
        else:
            resolved_cache = Path(cache_path)

        cache = DiskCache(resolved_cache) if resolved_cache is not None else None
        return cls(
            cfg,
            cache=cache,
            backend=backend,
            cache_only=cache_only,
            max_retries=max_retries,
        )

    @property
    def cache_model_key(self) -> str:
        """Distinct model identifier stored in the disk cache."""
        if self.backend == "mock":
            return f"mock:{self.config.model}"
        return f"{self.config.provider}:{self.config.model}"

    def _call_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int,
        temperature: float,
        json_mode: bool,
        max_tokens: int | None = None,
    ) -> str:
        if self._openai_client is None:
            raise RuntimeError("OpenAI-compatible client is not initialized.")

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else int(max_tokens),
            "seed": int(seed),
        }
        if json_mode and self.config.response_format == "json_object":
            kwargs["response_format"] = {"type": "json_object"}

        extra_body = copy.deepcopy(self.config.extra_body) if self.config.extra_body else {}
        if self.config.provider == "ollama":
            options = dict(extra_body.get("options", {}))
            options.setdefault("seed", int(seed))
            extra_body["options"] = options
        if extra_body:
            kwargs["extra_body"] = extra_body

        self._inc_stat("api_calls")
        response = self._openai_client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        return content or ""

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        *,
        seed: int = 0,
        temperature: float | None = None,
        max_tokens: int | None = None,
        mock_context: dict[str, Any] | None = None,
    ) -> T:
        """Return a strictly validated Pydantic object, with disk caching and 2-try repair."""
        temp = self.config.temperature if temperature is None else float(temperature)
        schema_name = response_model.__name__
        prompt_hash = hash_prompt(system_prompt, user_prompt, schema_name=schema_name)

        # 1. Check disk cache
        if self.cache is not None:
            cached = self.cache.get(
                model=self.cache_model_key,
                prompt_hash=prompt_hash,
                seed=seed,
                temperature=temp,
                schema_name=schema_name,
            )
            if cached is not None:
                self._inc_stat("cache_hits")
                return response_model.model_validate_json(cached)

        self._inc_stat("cache_misses")

        if self.cache_only:
            raise CacheMissError(
                f"Cache miss in --from-cache mode for model={self.cache_model_key}, "
                f"schema={schema_name}, seed={seed}, temp={temp}, hash={prompt_hash[:12]}."
            )

        # 2. Deterministic mock backend
        if self.backend == "mock":
            mock_key = "" if self.config.model == "mock-deterministic" else self.cache_model_key
            parsed = _generate_mock_response(
                response_model,
                prompt_hash=prompt_hash,
                seed=seed,
                model_key=mock_key,
                mock_context=mock_context,
            )
            if self.cache is not None:
                self.cache.set(
                    model=self.cache_model_key,
                    prompt_hash=prompt_hash,
                    seed=seed,
                    temperature=temp,
                    schema_name=schema_name,
                    response_text=parsed.model_dump_json(),
                    metadata={"backend": "mock"},
                )
            return parsed

        # 3. Live OpenAI-compatible (Ollama) call with up to `max_retries` repair loops
        full_system = system_prompt + _build_schema_instruction(
            response_model, compact=(self.config.prompt_style == "v2")
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": user_prompt},
        ]

        last_error: Exception | None = None
        last_raw: str = ""

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                self._inc_stat("repairs_attempted")
                logger.warning(
                    "Repair attempt %d/%d for %s (%s): %s",
                    attempt,
                    self.max_retries,
                    schema_name,
                    self.config.model,
                    last_error,
                )

            raw_text = self._call_chat_completion(
                messages,
                seed=seed,
                temperature=temp,
                json_mode=True,
                max_tokens=max_tokens,
            )
            last_raw = raw_text

            try:
                json_str = extract_json_object(raw_text)
                parsed = response_model.model_validate_json(json_str)
                if attempt > 0:
                    self._inc_stat("repairs_succeeded")
                if self.cache is not None:
                    self.cache.set(
                        model=self.cache_model_key,
                        prompt_hash=prompt_hash,
                        seed=seed,
                        temperature=temp,
                        schema_name=schema_name,
                        response_text=parsed.model_dump_json(),
                        metadata={"attempts": attempt + 1, "provider": self.config.provider},
                    )
                return parsed
            except (ValidationError, ValueError) as exc:
                last_error = exc
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON output failed strict schema validation with this error:\n"
                            f"{exc}\n\n"
                            "Fix every invalid, missing, or extra field and return ONLY a single valid JSON object "
                            "matching the schema."
                        ),
                    }
                )

        raise StructuredOutputError(
            f"Model '{self.config.model}' failed to produce valid {schema_name} after "
            f"{self.max_retries + 1} attempts. Last error: {last_error}\nLast raw output: {last_raw[:500]!r}"
        )

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        seed: int = 0,
        temperature: float | None = None,
    ) -> str:
        """Return a cached plain-text completion (useful for diagnostics or summaries)."""
        temp = self.config.temperature if temperature is None else float(temperature)
        prompt_hash = hash_prompt(system_prompt, user_prompt, schema_name="text")

        if self.cache is not None:
            cached = self.cache.get(
                model=self.cache_model_key,
                prompt_hash=prompt_hash,
                seed=seed,
                temperature=temp,
                schema_name="text",
            )
            if cached is not None:
                self._inc_stat("cache_hits")
                return cached

        self._inc_stat("cache_misses")
        if self.cache_only:
            raise CacheMissError(
                f"Cache miss in --from-cache mode for text prompt {prompt_hash[:12]}."
            )

        if self.backend == "mock":
            text = f"[mock text seed={seed} hash={prompt_hash[:8]}]"
        else:
            text = self._call_chat_completion(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                seed=seed,
                temperature=temp,
                json_mode=False,
            )

        if self.cache is not None:
            self.cache.set(
                model=self.cache_model_key,
                prompt_hash=prompt_hash,
                seed=seed,
                temperature=temp,
                schema_name="text",
                response_text=text,
            )
        return text

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main() -> None:
    """CLI smoke test for Day 1 Gate: verify mock or live cached Ollama JSON call."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Smoke-test LLMClient with mock or local Ollama backend.")
    parser.add_argument("--model", default=None, help="Model alias from configs/models.yaml (default: default_model).")
    parser.add_argument("--backend", choices=("openai", "mock"), default=None, help="Force backend mode.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--from-cache", action="store_true", help="Fail on cache miss instead of calling LLM.")
    args = parser.parse_args()

    with LLMClient.from_config(
        model_alias=args.model,
        backend=args.backend,
        cache_only=args.from_cache,
    ) as client:
        action = client.complete_structured(
            system_prompt="You are Saudi Arabia's Ministry of Energy responding to a global diesel supply shock.",
            user_prompt=(
                "Event: A major refined-product exporter imposed a temporary 0.9 mb/d diesel export ban. "
                "WTI is $90/bbl, ULSD crack spread is $48/bbl, US distillate inventory z-score is -1.2. "
                "Output your ChampionAction with actor='saudi_arabia'."
            ),
            response_model=ChampionAction,
            seed=args.seed,
            mock_context={"actor": "saudi_arabia"},
        )
        print(action.model_dump_json(indent=2))
        print(f"\nStats: {client.stats}")


if __name__ == "__main__":
    main()

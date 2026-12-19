"""Unit tests for src/llm/cache.py and src/llm/client.py."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from src.llm.cache import DEFAULT_CACHE_PATH, DEFAULT_V2_CACHE_PATH, DiskCache, hash_prompt
from src.llm.client import (
    CacheMissError,
    LLMClient,
    StructuredOutputError,
    extract_json_object,
    load_model_config,
)
from src.schemas import ChampionAction, TraderAction


class _FakeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
        )


class _FakeOpenAI:
    def __init__(self, responses: list[str]) -> None:
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def test_disk_cache_key_isolation_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.sqlite"
    ph = hash_prompt("sys", "user", "ChampionAction")

    with DiskCache(db_path) as cache:
        assert cache.get(model="ollama:qwen2.5:7b", prompt_hash=ph, seed=0, temperature=0.3, schema_name="ChampionAction") is None
        cache.set(
            model="ollama:qwen2.5:7b",
            prompt_hash=ph,
            seed=0,
            temperature=0.3,
            schema_name="ChampionAction",
            response_text='{"ok": 1}',
        )
        # Different seed must miss
        assert cache.get(model="ollama:qwen2.5:7b", prompt_hash=ph, seed=1, temperature=0.3, schema_name="ChampionAction") is None
        # Different temperature must miss
        assert cache.get(model="ollama:qwen2.5:7b", prompt_hash=ph, seed=0, temperature=0.7, schema_name="ChampionAction") is None
        # Different model must miss
        assert cache.get(model="ollama:llama3.1:8b", prompt_hash=ph, seed=0, temperature=0.3, schema_name="ChampionAction") is None
        assert cache.count() == 1

    # Reopen and verify persistence on disk
    with DiskCache(db_path) as cache:
        assert cache.get(model="ollama:qwen2.5:7b", prompt_hash=ph, seed=0, temperature=0.3, schema_name="ChampionAction") == '{"ok": 1}'


def test_extract_json_object_variants() -> None:
    assert extract_json_object('{"a": 1}') == '{"a": 1}'
    fenced = 'Sure! Here is the JSON:\n```json\n{"a": "braces {inside} string", "b": 2}\n```\nHope this helps.'
    assert extract_json_object(fenced) == '{"a": "braces {inside} string", "b": 2}'
    preamble = 'Reasoning first... {"x": {"nested": true}} trailing note.'
    assert extract_json_object(preamble) == '{"x": {"nested": true}}'

    with pytest.raises(ValueError):
        extract_json_object("no json here at all")


def test_load_ollama_model_configs() -> None:
    qwen = load_model_config("qwen2.5-7b")
    assert qwen.provider == "ollama"
    assert qwen.model == "qwen2.5:7b"
    assert qwen.base_url == "http://localhost:11434/v1"

    llama = load_model_config("llama3.1-8b")
    assert llama.provider == "ollama"
    assert llama.model == "llama3.1:8b"

    mock_cfg = load_model_config("mock")
    assert mock_cfg.provider == "mock"


def test_mock_backend_determinism_and_cache_only(tmp_path: Path) -> None:
    db_path = tmp_path / "mock.sqlite"

    with LLMClient.from_config(backend="mock", cache_path=db_path) as client:
        a1 = client.complete_structured(
            "sys", "event prompt", ChampionAction, seed=7, mock_context={"actor": "russia"}
        )
        a2 = client.complete_structured(
            "sys", "event prompt", ChampionAction, seed=7, mock_context={"actor": "russia"}
        )
        t1 = client.complete_structured(
            "sys",
            "trader prompt",
            TraderAction,
            seed=7,
            mock_context={"persona_id": "cta_1", "cot_group": "managed_money"},
        )
        assert a1 == a2
        assert a1.actor == "russia"
        assert t1.persona_id == "cta_1"
        assert t1.cot_group == "managed_money"
        assert client.stats.cache_hits == 1
        assert client.stats.cache_misses == 2

    # Replay in strict --from-cache mode
    with LLMClient.from_config(backend="mock", cache_path=db_path, cache_only=True) as ro_client:
        replayed = ro_client.complete_structured(
            "sys", "event prompt", ChampionAction, seed=7, mock_context={"actor": "russia"}
        )
        assert replayed == a1
        assert ro_client.stats.cache_hits == 1

        with pytest.raises(CacheMissError):
            ro_client.complete_structured(
                "sys", "unseen prompt", ChampionAction, seed=7, mock_context={"actor": "russia"}
            )


def test_ollama_client_two_try_repair_and_caching(tmp_path: Path) -> None:
    cfg = load_model_config("qwen2.5-7b")
    db_path = tmp_path / "ollama.sqlite"

    bad_bounds = (
        '```json\n{"actor": "saudi_arabia", "reflection": "Hold steady.", '
        '"public_stance": "hold_quota", "actual_supply_delta_pct_spare": 0.1, '
        '"export_redirect_intent": "low", "confidence": 1.75}\n```'
    )
    bad_json = "Sorry, I cannot output JSON right now."
    valid_json = (
        '{"actor": "saudi_arabia", "reflection": "Maintain quota discipline.", '
        '"public_stance": "hold_quota", "actual_supply_delta_pct_spare": 0.05, '
        '"export_redirect_intent": "low", "confidence": 0.82}'
    )

    fake_api = _FakeOpenAI([bad_bounds, bad_json, valid_json])
    with DiskCache(db_path) as cache:
        client = LLMClient(cfg, cache=cache, backend="openai", max_retries=2, openai_client=fake_api)
        result = client.complete_structured("sys prompt", "user prompt", ChampionAction, seed=11)

        assert result.actor == "saudi_arabia"
        assert result.confidence == 0.82
        assert client.stats.api_calls == 3
        assert client.stats.repairs_attempted == 2
        assert client.stats.repairs_succeeded == 1

        # Verify Ollama options & JSON mode were passed properly
        first_call = fake_api.completions.calls[0]
        assert first_call["response_format"] == {"type": "json_object"}
        assert first_call["extra_body"]["options"]["seed"] == 11
        assert first_call["extra_body"]["options"]["num_ctx"] == 2048

        # Second identical call must come straight from SQLite cache (no extra API call)
        cached_result = client.complete_structured("sys prompt", "user prompt", ChampionAction, seed=11)
        assert cached_result == result
        assert client.stats.api_calls == 3
        assert client.stats.cache_hits == 1


def test_ollama_client_raises_after_exhausting_repairs(tmp_path: Path) -> None:
    cfg = load_model_config("qwen2.5-7b")
    fake_api = _FakeOpenAI(["not json", "still not json", '{"actor": "bad"}'])

    with DiskCache(tmp_path / "fail.sqlite") as cache:
        client = LLMClient(cfg, cache=cache, backend="openai", max_retries=2, openai_client=fake_api)
        with pytest.raises(StructuredOutputError):
            client.complete_structured("sys", "user", ChampionAction, seed=0)
        assert client.stats.api_calls == 3
        assert client.stats.repairs_attempted == 2
        assert client.stats.repairs_succeeded == 0
        assert cache.count() == 0


def test_v2_and_5090_profiles_cache_isolation_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    qwen_v1 = load_model_config("qwen2.5-7b")
    assert qwen_v1.max_tokens == 250
    assert qwen_v1.prompt_style == "v1"
    assert qwen_v1.cache_path is None

    qwen_v2 = load_model_config("qwen2.5-7b-v2")
    assert qwen_v2.max_tokens == 220
    assert qwen_v2.max_workers == 3
    assert qwen_v2.prompt_style == "v2"
    assert qwen_v2.cache_path == "data/cache/llm_cache_v2.sqlite"
    assert qwen_v2.extra_body["options"]["num_ctx"] == 4096

    qwen_5090 = load_model_config("qwen2.5-7b-5090")
    assert qwen_5090.max_tokens == 220
    assert qwen_5090.max_workers == 6
    assert qwen_5090.prompt_style == "v2"
    assert qwen_5090.cache_path == "data/cache/llm_cache_v2.sqlite"
    assert qwen_5090.extra_body["options"]["num_ctx"] == 4096

    # Cache keys match between -v2 and -5090 so GPU runs replay locally from cache
    with LLMClient.from_config("qwen2.5-7b-v2", cache_only=True) as c_v2, LLMClient.from_config(
        "qwen2.5-7b-5090", cache_only=True
    ) as c_5090:
        assert c_v2.cache is not None and c_v2.cache.db_path == DEFAULT_V2_CACHE_PATH
        assert c_5090.cache is not None and c_5090.cache.db_path == DEFAULT_V2_CACHE_PATH
        assert c_v2.cache_model_key == c_5090.cache_model_key == "ollama:qwen2.5:7b"

    with LLMClient.from_config("qwen2.5-7b", cache_only=True) as c_v1:
        assert c_v1.cache is not None and c_v1.cache.db_path == DEFAULT_CACHE_PATH

    # Environment overrides for remote Ollama endpoint & worker concurrency
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://100.64.0.9:11434/v1")
    monkeypatch.setenv("EMWM_MAX_WORKERS", "8")
    remote_cfg = load_model_config("qwen2.5-7b-v2")
    assert remote_cfg.base_url == "http://100.64.0.9:11434/v1"
    assert remote_cfg.max_workers == 8
    # Mock stays at max_workers=1 even when EMWM_MAX_WORKERS is set
    assert load_model_config("mock").max_workers == 1


def test_disk_cache_thread_safety_under_concurrent_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_cache.sqlite"
    n_threads = 8
    n_items_per_thread = 25

    def _worker(tid: int) -> None:
        for i in range(n_items_per_thread):
            ph = hash_prompt(f"sys-{tid}", f"usr-{i}", "TraderAction")
            payload = f'{{"tid": {tid}, "i": {i}}}'
            cache.set(
                model="ollama:qwen2.5:7b",
                prompt_hash=ph,
                seed=tid,
                temperature=0.3,
                schema_name="TraderAction",
                response_text=payload,
            )
            got = cache.get(
                model="ollama:qwen2.5:7b",
                prompt_hash=ph,
                seed=tid,
                temperature=0.3,
                schema_name="TraderAction",
            )
            assert got == payload

    with DiskCache(db_path) as cache:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            list(pool.map(_worker, range(n_threads)))
        assert cache.count() == n_threads * n_items_per_thread


def test_llm_client_concurrent_stats_and_max_tokens_override(tmp_path: Path) -> None:
    cfg = load_model_config("qwen2.5-7b-v2")

    class _ConcurrentFakeOpenAI:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.calls: list[dict[str, Any]] = []
            self.active = 0
            self.peak_active = 0
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs: Any) -> Any:
            with self.lock:
                self.calls.append(kwargs)
                self.active += 1
                self.peak_active = max(self.peak_active, self.active)
            time.sleep(0.03)
            with self.lock:
                self.active -= 1
            text = (
                '{"persona_id": "mm_trend_cta_1", "cot_group": "managed_money", '
                '"rationale": "Trend up.", "target_position_delta": 0.2, "conviction": 0.8}'
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
            )

    fake_api = _ConcurrentFakeOpenAI()
    with DiskCache(tmp_path / "conc_client.sqlite") as cache:
        client = LLMClient(cfg, cache=cache, backend="openai", openai_client=fake_api)

        def _call(idx: int) -> TraderAction:
            return client.complete_structured(
                "sys", f"unique-prompt-{idx}", TraderAction, seed=idx, max_tokens=160 + idx
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_call, range(8)))

        assert len(results) == 8
        assert fake_api.peak_active >= 2  # Truly ran concurrently
        assert client.stats.api_calls == 8
        assert client.stats.cache_misses == 8
        assert cache.count() == 8
        assert sorted(c["max_tokens"] for c in fake_api.calls) == [160 + i for i in range(8)]

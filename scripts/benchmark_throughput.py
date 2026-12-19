"""Throughput Benchmark: verify within-week concurrency speedup & zero-repair compliance.

Runs uncached rollouts on `2023_09_ru_diesel_ban` comparing:
  1. Baseline sequential (`--baseline-model qwen2.5-7b`, max_workers=1, max_tokens=250)
  2. v2 concurrent (`--v2-model qwen2.5-7b-v2` or `qwen2.5-7b-5090`, max_workers=3/6, max_tokens=220)

Before running live Ollama benchmarks, ensure the Ollama server was started with
parallel slots enabled:
  - 16GB RAM/VRAM:  OLLAMA_NUM_PARALLEL=3 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
  - 32GB VRAM GPU:  OLLAMA_NUM_PARALLEL=6 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve

Usage:
  # Fast offline smoke check:
  uv run python scripts/benchmark_throughput.py --backend mock --horizon 2

  # Benchmark v2 concurrent profile against recorded v1 sequential baseline (~16.5s/call):
  uv run python scripts/benchmark_throughput.py --v2-model qwen2.5-7b-v2 --horizon 8 --skip-baseline

  # Direct head-to-head with high-concurrency GPU profile:
  uv run python scripts/benchmark_throughput.py --v2-model qwen2.5-7b-5090 --horizon 8
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.cache import DEFAULT_V2_CACHE_PATH
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.simulation.rollout import get_event_by_id, load_initial_state_from_panel, run_rollout

# Reference live v1 sequential throughput on 16GB unified memory (workers=1, max_tokens=250)
V1_BASELINE_SEC_PER_CALL = 16.5


def _run_timed(
    *,
    event_id: str,
    model_alias: str,
    backend: str | None,
    horizon_weeks: int,
    seed: int,
    max_workers: int | None,
    cache_path: Path,
) -> dict[str, float | int | str]:
    event = get_event_by_id(event_id)
    init_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date)

    t0 = time.perf_counter()
    with LLMClient.from_config(
        model_alias=model_alias,
        config_path=DEFAULT_MODELS_YAML,
        backend=backend,  # type: ignore[arg-type]
        cache_path=cache_path,
        max_workers=max_workers,
    ) as client:
        res = run_rollout(
            event,
            init_state,
            client,
            mode="named",
            horizon_weeks=horizon_weeks,
            seed=seed,
            initial_stocks_kbbl=init_stocks,
            initial_cot_total_oi=init_oi,
            max_workers=max_workers,
        )
        elapsed = time.perf_counter() - t0
        calls = client.stats.api_calls if client.backend == "openai" else client.stats.cache_misses
        sec_per_call = elapsed / max(1, calls)
        return {
            "alias": model_alias,
            "model": client.cache_model_key,
            "workers": client.config.max_workers,
            "max_tokens": client.config.max_tokens,
            "prompt_style": client.config.prompt_style,
            "calls": calls,
            "repairs_attempted": client.stats.repairs_attempted,
            "repairs_succeeded": client.stats.repairs_succeeded,
            "elapsed_s": elapsed,
            "sec_per_call": sec_per_call,
            "calls_per_hr": 3600.0 / max(sec_per_call, 1e-6),
            "end_wti": res.weekly_states[-1].wti_price,
            "end_crack": res.weekly_states[-1].crack_spread,
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Benchmark sequential vs. concurrent within-week rollout throughput.")
    parser.add_argument("--event-id", default="2023_09_ru_diesel_ban")
    parser.add_argument("--baseline-model", default="qwen2.5-7b")
    parser.add_argument("--v2-model", default="qwen2.5-7b-v2")
    parser.add_argument("--backend", choices=("openai", "mock"), default=None)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--v2-workers", type=int, default=None, help="Optional override for v2 max_workers.")
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip live sequential baseline and compare v2 against recorded v1 baseline (16.5s/call).",
    )
    parser.add_argument(
        "--save-to-v2-cache",
        action="store_true",
        help="Persist v2 rollout responses into data/cache/llm_cache_v2.sqlite instead of a temp cache.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="emwm_bench_") as tmp_dir:
        tmp = Path(tmp_dir)

        baseline_alias = "mock" if args.backend == "mock" else args.baseline_model
        v2_alias = "mock" if args.backend == "mock" else args.v2_model

        base_stats: dict[str, float | int | str] | None = None
        if not args.skip_baseline:
            base_stats = _run_timed(
                event_id=args.event_id,
                model_alias=baseline_alias,
                backend=args.backend,
                horizon_weeks=args.horizon,
                seed=args.seed,
                max_workers=1,
                cache_path=tmp / "baseline.sqlite",
            )

        v2_cache = DEFAULT_V2_CACHE_PATH if args.save_to_v2_cache else (tmp / "v2.sqlite")
        v2_stats = _run_timed(
            event_id=args.event_id,
            model_alias=v2_alias,
            backend=args.backend,
            horizon_weeks=args.horizon,
            seed=args.seed,
            max_workers=args.v2_workers,
            cache_path=v2_cache,
        )

    ref_sec_per_call = (
        float(base_stats["sec_per_call"]) if base_stats is not None else V1_BASELINE_SEC_PER_CALL
    )
    speedup = ref_sec_per_call / max(float(v2_stats["sec_per_call"]), 1e-6)

    print("\n=== Throughput Benchmark ===")
    if base_stats is not None:
        print(
            f"Baseline ({base_stats['alias']}, workers={base_stats['workers']}, max_tokens={base_stats['max_tokens']}): "
            f"{base_stats['elapsed_s']:.2f}s total | {base_stats['sec_per_call']:.2f}s/call | "
            f"{base_stats['calls_per_hr']:.0f} calls/hr | repairs={base_stats['repairs_attempted']}"
        )
    else:
        print(
            f"Baseline (recorded v1 sequential, workers=1, max_tokens=250): "
            f"~{V1_BASELINE_SEC_PER_CALL * int(v2_stats['calls']):.1f}s est | "
            f"{V1_BASELINE_SEC_PER_CALL:.2f}s/call | {3600.0 / V1_BASELINE_SEC_PER_CALL:.0f} calls/hr"
        )
    print(
        f"v2 Run   ({v2_stats['alias']}, workers={v2_stats['workers']}, max_tokens={v2_stats['max_tokens']}): "
        f"{v2_stats['elapsed_s']:.2f}s total | {v2_stats['sec_per_call']:.2f}s/call | "
        f"{v2_stats['calls_per_hr']:.0f} calls/hr | repairs={v2_stats['repairs_attempted']} | "
        f"end_WTI=${v2_stats['end_wti']:.2f} end_Crack=${v2_stats['end_crack']:.2f}"
    )
    print(f"Speedup vs baseline: {speedup:.2f}x")


if __name__ == "__main__":
    main()

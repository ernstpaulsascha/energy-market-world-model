"""Day 13: Zero-Shot Chronos Time-Series Foundation Model Baseline.

Forecasts 8-week WTI crude spot price and NY Harbor ULSD diesel crack-spread
paths strictly from pre-event (`week_date <= event.announcement_date`) univariate
history using Amazon's pretrained Chronos foundation model (`amazon/chronos-bolt-small`
or `amazon/chronos-t5-small`), returning the exact frozen `RolloutResult` contract.

Install optional PyTorch + Chronos dependencies (recommended on RTX 5090 / CUDA):
  uv sync --extra tsfm

Features:
  - Strict zero-lookahead context window (`week_date <= event.announcement_date`).
  - Disk JSON cache (`data/cache/chronos_cache.json`) so forecasts produced on an
    RTX 5090 replay instantaneously with `--from-cache` on any laptop (even without PyTorch).
  - Clean offline fallback (`backend="auto"` when `chronos` is not installed, explicitly
    labeled `chronos_fallback:local_damped` so paper tables never conflate fallback vs. real TSFM).

Usage:
  uv run python -m src.baselines.chronos_baseline --event-id 2023_09_ru_diesel_ban
  uv run python -m src.baselines.chronos_baseline --event-id 2023_09_ru_diesel_ban --backend chronos
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.schemas import COTNetPositions, MarketState, PolicyEvent, RolloutMode, RolloutResult
from src.simulation.rollout import DEFAULT_PANEL_PARQUET, get_event_by_id

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHRONOS_MODEL = "amazon/chronos-bolt-base"
DEFAULT_CHRONOS_CACHE = PROJECT_ROOT / "data" / "cache" / "chronos_cache.json"
WEEKS_PER_YEAR = 52.0

ChronosBackend = Literal["auto", "chronos", "statistical_fallback"]

_PIPELINE_CACHE: dict[tuple[str, str], Any] = {}


def _is_chronos_available() -> bool:
    import importlib.util

    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("chronos") is not None
    )


def _load_chronos_pipeline(model_id: str, device: str = "auto") -> Any:
    """Lazy-load and cache a Chronos pipeline (CUDA/MPS/CPU) with safe Blackwell/VRAM CPU fallback."""
    import torch
    from chronos import BaseChronosPipeline

    if device == "auto":
        if torch.cuda.is_available():
            resolved_device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    else:
        resolved_device = device

    def _from_pretrained(target_device: str) -> Any:
        dtype = torch.bfloat16 if target_device == "cuda" else torch.float32
        try:
            return BaseChronosPipeline.from_pretrained(
                model_id,
                device_map=target_device,
                dtype=dtype,
            )
        except TypeError:
            return BaseChronosPipeline.from_pretrained(
                model_id,
                device_map=target_device,
                torch_dtype=dtype,
            )

    key = (model_id, resolved_device)
    if key not in _PIPELINE_CACHE:
        logger.info("Loading pretrained Chronos pipeline '%s' on %s...", model_id, resolved_device)
        try:
            _PIPELINE_CACHE[key] = _from_pretrained(resolved_device)
        except RuntimeError as exc:
            if device == "auto" and resolved_device != "cpu":
                logger.warning(
                    "Chronos load failed on %s (%s); falling back cleanly to CPU.",
                    resolved_device,
                    exc,
                )
                cpu_key = (model_id, "cpu")
                if cpu_key not in _PIPELINE_CACHE:
                    _PIPELINE_CACHE[cpu_key] = _from_pretrained("cpu")
                _PIPELINE_CACHE[key] = _PIPELINE_CACHE[cpu_key]
            else:
                raise
    return _PIPELINE_CACHE[key]


def _forecast_univariate_chronos(
    history: np.ndarray,
    *,
    horizon_weeks: int,
    model_id: str,
    device: str = "auto",
) -> tuple[list[float], list[float], list[float]]:
    """Generate zero-shot (p10, median p50, p90) forecasts for one univariate series using Chronos."""
    import torch

    context = torch.tensor(np.asarray(history, dtype=np.float32))
    q_levels = [0.1, 0.5, 0.9]
    try:
        pipeline = _load_chronos_pipeline(model_id, device=device)
        quantiles, _mean = pipeline.predict_quantiles(
            context=context,
            prediction_length=horizon_weeks,
            quantile_levels=q_levels,
        )
    except RuntimeError as exc:
        if device == "auto":
            logger.warning(
                "Chronos inference failed on accelerated device (%s); retrying on CPU.",
                exc,
            )
            pipeline = _load_chronos_pipeline(model_id, device="cpu")
            quantiles, _mean = pipeline.predict_quantiles(
                context=context,
                prediction_length=horizon_weeks,
                quantile_levels=q_levels,
            )
        else:
            raise
    # quantiles shape: (1, prediction_length, 3) or (prediction_length, 3)
    arr = np.asarray(quantiles.detach().cpu().float().numpy())
    if arr.ndim == 3:
        arr = arr[0]
    arr = arr[:horizon_weeks]
    p10 = [float(v) for v in arr[:, 0]]
    p50 = [float(v) for v in arr[:, 1]]
    p90 = [float(v) for v in arr[:, 2]]
    return p10, p50, p90


def _forecast_univariate_damped_fallback_quantiles(
    history: np.ndarray,
    *,
    horizon_weeks: int,
    alpha: float = 0.35,
    beta: float = 0.12,
    phi: float = 0.80,
) -> tuple[list[float], list[float], list[float]]:
    """Strictly causal Holt damped-trend fallback returning (p10, p50, p90) using historical step vol."""
    p50 = _forecast_univariate_damped_fallback(
        history, horizon_weeks=horizon_weeks, alpha=alpha, beta=beta, phi=phi
    )
    vals = np.asarray(history, dtype=float)
    step_std = float(np.std(np.diff(vals))) if len(vals) >= 3 else 0.0
    z80 = 1.2815515655446004
    p10 = [float(m - z80 * step_std * math.sqrt(h)) for h, m in enumerate(p50, start=1)]
    p90 = [float(m + z80 * step_std * math.sqrt(h)) for h, m in enumerate(p50, start=1)]
    return p10, p50, p90


def load_chronos_cached_quantiles(
    event_id: str,
    *,
    t0_date: Any,
    horizon_weeks: int = 8,
    context_len: int = 104,
    model_id: str = DEFAULT_CHRONOS_MODEL,
    cache_path: Path | str | None = DEFAULT_CHRONOS_CACHE,
) -> dict[str, list[float]] | None:
    """Load cached (p10, p50, p90) quantiles for an event if present in chronos_cache.json."""
    cpath = Path(cache_path) if cache_path is not None else None
    cache = _load_disk_cache(cpath)
    for prefix in (f"chronos:{model_id}", "chronos_fallback:local_damped"):
        key = f"{prefix}|{event_id}|{t0_date}|H{horizon_weeks}|C{context_len}"
        if key in cache:
            entry = cache[key]
            if "wti_p10" in entry and "wti_p90" in entry:
                return {
                    "wti_p10": [float(v) for v in entry["wti_p10"]],
                    "wti_p50": [float(v) for v in entry["wti_preds"]],
                    "wti_p90": [float(v) for v in entry["wti_p90"]],
                    "crack_p10": [float(v) for v in entry.get("crack_p10", entry["crack_preds"])],
                    "crack_p50": [float(v) for v in entry["crack_preds"]],
                    "crack_p90": [float(v) for v in entry.get("crack_p90", entry["crack_preds"])],
                }
    return None


def _forecast_univariate_damped_fallback(
    history: np.ndarray,
    *,
    horizon_weeks: int,
    alpha: float = 0.35,
    beta: float = 0.12,
    phi: float = 0.80,
) -> list[float]:
    """Strictly causal zero-shot Holt damped-trend statistical fallback when Chronos isn't installed."""
    vals = np.asarray(history, dtype=float)
    if len(vals) == 0:
        raise ValueError("Empty history passed to fallback forecaster.")
    if len(vals) == 1:
        return [float(vals[0])] * horizon_weeks

    level = float(vals[0])
    trend = float(vals[1] - vals[0])
    for y in vals[1:]:
        prev_level = level
        level = alpha * float(y) + (1.0 - alpha) * (prev_level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend

    preds: list[float] = []
    damp_sum = 0.0
    for h in range(1, horizon_weeks + 1):
        damp_sum += phi ** h
        preds.append(float(level + damp_sum * trend))
    return preds


def _load_disk_cache(cache_path: Path | None) -> dict[str, Any]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_disk_cache(cache_path: Path | None, data: dict[str, Any]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def run_chronos_baseline(
    event: PolicyEvent,
    panel: pd.DataFrame | None = None,
    *,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    mode: RolloutMode = "named",
    horizon_weeks: int = 8,
    context_weeks: int = 104,
    model_id: str = DEFAULT_CHRONOS_MODEL,
    backend: ChronosBackend = "auto",
    device: str = "auto",
    seed: int = 42,
    cache_path: Path | str | None = DEFAULT_CHRONOS_CACHE,
    cache_only: bool = False,
) -> RolloutResult:
    """Run zero-shot Chronos forecast strictly from `week_date <= event.announcement_date` history."""
    df = panel.copy() if panel is not None else pd.read_parquet(panel_path)
    df = df.sort_values("week_date").reset_index(drop=True)

    # Strict anti-leakage cutoff
    pre = df[df["week_date"] <= pd.Timestamp(event.announcement_date)].reset_index(drop=True)
    if len(pre) < 4:
        raise ValueError(f"Insufficient pre-event history ({len(pre)} rows) before {event.announcement_date}.")

    ctx = pre.iloc[-max(8, int(context_weeks)) :]
    r0 = ctx.iloc[-1]
    t0_date = pd.Timestamp(r0["week_date"]).date()

    cpath = Path(cache_path) if cache_path is not None else None
    cache = _load_disk_cache(cpath)

    # Resolve backend cleanly
    if backend == "chronos":
        use_real_chronos = True
    elif backend == "statistical_fallback":
        use_real_chronos = False
    else:
        use_real_chronos = _is_chronos_available()

    # Check cache for exact real Chronos entry first (allows --from-cache on laptops without PyTorch!)
    real_cache_key = f"chronos:{model_id}|{event.event_id}|{t0_date}|H{horizon_weeks}|C{len(ctx)}"
    fallback_cache_key = f"chronos_fallback:local_damped|{event.event_id}|{t0_date}|H{horizon_weeks}|C{len(ctx)}"

    wti_preds: list[float] | None = None
    crk_preds: list[float] | None = None
    resolved_model_name: str

    if real_cache_key in cache and backend != "statistical_fallback":
        entry = cache[real_cache_key]
        wti_preds = [float(v) for v in entry["wti_preds"]]
        crk_preds = [float(v) for v in entry["crack_preds"]]
        resolved_model_name = f"chronos:{model_id}"
    elif not use_real_chronos and fallback_cache_key in cache:
        entry = cache[fallback_cache_key]
        wti_preds = [float(v) for v in entry["wti_preds"]]
        crk_preds = [float(v) for v in entry["crack_preds"]]
        resolved_model_name = "chronos_fallback:local_damped"
    else:
        if cache_only:
            raise RuntimeError(
                f"Chronos cache miss in --from-cache mode for key '{real_cache_key}' (cache={cpath})."
            )
        wti_hist = ctx["wti_price"].to_numpy(dtype=float)
        crk_hist = ctx["crack_spread"].to_numpy(dtype=float)

        if use_real_chronos:
            if not _is_chronos_available():
                raise ImportError(
                    "chronos-forecasting and torch are required for backend='chronos'. "
                    "Install via: uv sync --extra tsfm"
                )
            wti_p10, wti_preds, wti_p90 = _forecast_univariate_chronos(
                wti_hist, horizon_weeks=horizon_weeks, model_id=model_id, device=device
            )
            crk_p10, crk_preds, crk_p90 = _forecast_univariate_chronos(
                crk_hist, horizon_weeks=horizon_weeks, model_id=model_id, device=device
            )
            resolved_model_name = f"chronos:{model_id}"
            cache[real_cache_key] = {
                "wti_preds": wti_preds,
                "wti_p10": wti_p10,
                "wti_p90": wti_p90,
                "crack_preds": crk_preds,
                "crack_p10": crk_p10,
                "crack_p90": crk_p90,
            }
            _save_disk_cache(cpath, cache)
        else:
            wti_p10, wti_preds, wti_p90 = _forecast_univariate_damped_fallback_quantiles(
                wti_hist, horizon_weeks=horizon_weeks
            )
            crk_p10, crk_preds, crk_p90 = _forecast_univariate_damped_fallback_quantiles(
                crk_hist, horizon_weeks=horizon_weeks
            )
            resolved_model_name = "chronos_fallback:local_damped"
            cache[fallback_cache_key] = {
                "wti_preds": wti_preds,
                "wti_p10": wti_p10,
                "wti_p90": wti_p90,
                "crack_preds": crk_preds,
                "crack_p10": crk_p10,
                "crack_p90": crk_p90,
            }
            _save_disk_cache(cpath, cache)

    init_state = MarketState(
        week_date=t0_date,
        wti_price=float(r0["wti_price"]),
        ulsd_price=float(r0["ulsd_price"]),
        crack_spread=float(r0["crack_spread"]),
        distillate_inv_z=float(r0["distillate_inv_z"]),
        refinery_util=float(r0["refinery_util"]),
        realized_vol=float(r0["realized_vol"]),
        cot_net_by_group=COTNetPositions(
            producer=float(r0["cot_producer_net"]),
            swap_dealer=float(r0["cot_swap_dealer_net"]),
            managed_money=float(r0["cot_managed_money_net"]),
        ),
    )

    states: list[MarketState] = [init_state]
    curr = init_state
    ewma_lambda = 0.94

    for t in range(horizon_weeks):
        next_wti = max(5.0, float(wti_preds[t]))
        next_crack = max(1.0, min(150.0, float(crk_preds[t])))
        next_ulsd = next_wti + next_crack
        log_ret = math.log(max(1e-6, next_wti / max(curr.wti_price, 1e-6)))

        prev_wvar = (curr.realized_vol ** 2) / WEEKS_PER_YEAR
        next_wvar = ewma_lambda * prev_wvar + (1.0 - ewma_lambda) * (log_ret ** 2)
        next_vol = math.sqrt(max(0.0, next_wvar * WEEKS_PER_YEAR))

        next_state = MarketState(
            week_date=curr.week_date + timedelta(days=7),
            wti_price=round(next_wti, 4),
            ulsd_price=round(next_ulsd, 4),
            crack_spread=round(next_ulsd - next_wti, 4),
            distillate_inv_z=curr.distillate_inv_z,
            refinery_util=curr.refinery_util,
            realized_vol=round(next_vol, 5),
            cot_net_by_group=curr.cot_net_by_group.model_copy(),
        )
        states.append(next_state)
        curr = next_state

    return RolloutResult(
        event_id=event.event_id,
        mode=mode,
        model_name=resolved_model_name,
        seed=seed,
        weekly_states=states,
        champion_actions={},
        trader_actions={},
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run zero-shot Chronos TSFM baseline.")
    parser.add_argument("--event-id", default="2023_09_ru_diesel_ban")
    parser.add_argument("--model-id", default=DEFAULT_CHRONOS_MODEL)
    parser.add_argument("--backend", choices=("auto", "chronos", "statistical_fallback"), default="auto")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--from-cache", action="store_true")
    args = parser.parse_args()

    ev = get_event_by_id(args.event_id)
    res = run_chronos_baseline(
        ev,
        model_id=args.model_id,
        backend=args.backend,
        horizon_weeks=args.horizon,
        cache_only=args.from_cache,
    )
    print(f"Chronos baseline ({res.model_name}) for {ev.event_id}:")
    for i, st in enumerate(res.weekly_states):
        print(
            f"  t={i} ({st.week_date}): WTI=${st.wti_price:6.2f} | "
            f"Crack=${st.crack_spread:5.2f} | Vol={st.realized_vol:.2f}"
        )


if __name__ == "__main__":
    main()

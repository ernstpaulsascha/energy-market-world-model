"""Day 6: Multi-seed statistical uncertainty & cross-model epistemic disagreement.

Implements the exact Law of Total Variance decomposition across M model families
(e.g., qwen2.5-7b vs. llama3.1-8b) and K stochastic seeds (e.g., K=3):
  - Statistical (within-model) variance: mean_m Var_k(y_{m,k})
  - Epistemic (cross-model) variance:    Var_m(mean_k(y_{m,k}))
  - Total predictive std:                sqrt(stat_var + epist_var)

Batches all seeds/events for one model family before switching to the next so local
Ollama does not thrash unified memory reloading weights.

Usage:
  uv run python -m src.eval.uncertainty --event-id 2023_09_ru_diesel_ban --models mock mock-alt --seeds 0 1 2
  uv run python -m src.eval.uncertainty --event-id 2023_09_ru_diesel_ban --models qwen2.5-7b llama3.1-8b --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from src.engine.market_engine import DEFAULT_ENGINE_V2_YAML, EngineParams
from src.eval.metrics import evaluate_rollout, load_ground_truth_states
from src.llm.cache import DEFAULT_CACHE_PATH
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import MarketState, PolicyEvent, RolloutMode, RolloutResult
from src.simulation.rollout import (
    DEFAULT_PANEL_PARQUET,
    get_event_by_id,
    load_initial_macro_context_from_panel,
    load_initial_state_from_panel,
    run_rollout,
)

logger = logging.getLogger(__name__)


@dataclass
class UncertaintyDecomposition:
    """Statistical vs. epistemic uncertainty breakdown for a single scenario/event."""

    event_id: str
    mode: RolloutMode
    models: list[str]
    seeds: list[int]
    horizon_weeks: int
    # End-of-horizon WTI price decomposition ($/bbl)
    wti_end_mean: float
    wti_end_stat_std: float
    wti_end_epistemic_std: float
    wti_end_total_std: float
    # End-of-horizon ULSD crack-spread decomposition ($/bbl)
    crack_end_mean: float
    crack_end_stat_std: float
    crack_end_epistemic_std: float
    crack_end_total_std: float
    # Average across weeks t=1..H
    wti_path_mean_stat_std: float
    wti_path_mean_epistemic_std: float
    crack_path_mean_stat_std: float
    crack_path_mean_epistemic_std: float
    # Per-model summary means
    per_model_wti_end_mean: dict[str, float] = field(default_factory=dict)
    per_model_crack_end_mean: dict[str, float] = field(default_factory=dict)
    # Weekly ensemble mean & total std arrays (t=0..H)
    weekly_wti_mean: list[float] = field(default_factory=list)
    weekly_wti_stat_std: list[float] = field(default_factory=list)
    weekly_wti_epistemic_std: list[float] = field(default_factory=list)
    weekly_crack_mean: list[float] = field(default_factory=list)
    weekly_crack_stat_std: list[float] = field(default_factory=list)
    weekly_crack_epistemic_std: list[float] = field(default_factory=list)
    # Optional OOS error & probabilistic calibration when ground truth is provided
    ensemble_wti_rmse_usd: float | None = None
    ensemble_crack_rmse_usd: float | None = None
    wti_cov_1sigma: float | None = None
    wti_cov_2sigma: float | None = None
    wti_mean_crps: float | None = None
    wti_mean_nll: float | None = None
    crack_cov_1sigma: float | None = None
    crack_cov_2sigma: float | None = None
    crack_mean_crps: float | None = None
    crack_mean_nll: float | None = None


def _gaussian_crps(y: np.ndarray | float, mu: np.ndarray | float, sigma: np.ndarray | float) -> float:
    """Closed-form mean Continuous Ranked Probability Score for Normal(mu, sigma^2)."""
    y_arr = np.atleast_1d(np.asarray(y, dtype=float))
    mu_arr = np.atleast_1d(np.asarray(mu, dtype=float))
    s = np.maximum(np.atleast_1d(np.asarray(sigma, dtype=float)), 1e-4)
    z = (y_arr - mu_arr) / s
    # Standard normal PDF and CDF via math.erf (zero extra dependency)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    sqrt_2 = math.sqrt(2.0)
    pdf = np.exp(-0.5 * z ** 2) * inv_sqrt_2pi
    cdf = np.array([0.5 * (1.0 + math.erf(float(zi) / sqrt_2)) for zi in z.ravel()], dtype=float).reshape(z.shape)
    crps = s * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - inv_sqrt_pi)
    return float(np.mean(crps))


def _gaussian_nll(y: np.ndarray | float, mu: np.ndarray | float, sigma: np.ndarray | float) -> float:
    """Mean Gaussian Negative Log-Likelihood with floor sigma >= 0.25 $/bbl to avoid -inf spikes."""
    y_arr = np.atleast_1d(np.asarray(y, dtype=float))
    mu_arr = np.atleast_1d(np.asarray(mu, dtype=float))
    s = np.maximum(np.atleast_1d(np.asarray(sigma, dtype=float)), 0.25)
    nll = 0.5 * np.log(2.0 * math.pi * (s ** 2)) + 0.5 * (((y_arr - mu_arr) / s) ** 2)
    return float(np.mean(nll))


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    """Compute Spearman rank correlation with average-rank tie handling (pure numpy)."""
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None

    def _rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x), dtype=float)
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks

    ra, rb = _rank(a), _rank(b)
    if np.std(ra) < 1e-9 or np.std(rb) < 1e-9:
        return None
    val = float(np.corrcoef(ra, rb)[0, 1])
    return round(val, 4) if math.isfinite(val) else None


def _decompose_2d(values_by_model: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose shape (M, K, T) into (grand_mean[T], stat_std[T], epistemic_std[T])."""
    per_model_means: list[np.ndarray] = []
    within_vars: list[np.ndarray] = []

    for arr in values_by_model.values():
        # arr has shape (K, T)
        per_model_means.append(np.mean(arr, axis=0))
        if arr.shape[0] > 1:
            within_vars.append(np.var(arr, axis=0, ddof=1))
        else:
            within_vars.append(np.zeros(arr.shape[1], dtype=float))

    means_stack = np.vstack(per_model_means)  # (M, T)
    grand_mean = np.mean(means_stack, axis=0)
    stat_var = np.mean(np.vstack(within_vars), axis=0)
    epist_var = np.var(means_stack, axis=0, ddof=1) if means_stack.shape[0] > 1 else np.zeros_like(grand_mean)
    return grand_mean, np.sqrt(np.maximum(0.0, stat_var)), np.sqrt(np.maximum(0.0, epist_var))


def decompose_rollout_uncertainty(
    results_by_model: dict[str, list[RolloutResult]],
    *,
    actual_states: list[MarketState] | None = None,
) -> UncertaintyDecomposition:
    """Compute statistical (within-model) and epistemic (cross-model) uncertainty from rollouts."""
    if not results_by_model:
        raise ValueError("results_by_model cannot be empty.")

    sample = next(iter(results_by_model.values()))[0]
    models = list(results_by_model.keys())
    seeds = sorted({r.seed for rs in results_by_model.values() for r in rs})
    n_steps = min(len(r.weekly_states) for rs in results_by_model.values() for r in rs)
    horizon = n_steps - 1

    wti_by_model: dict[str, np.ndarray] = {}
    crack_by_model: dict[str, np.ndarray] = {}
    per_model_wti_end: dict[str, float] = {}
    per_model_crack_end: dict[str, float] = {}

    for m, rs in results_by_model.items():
        wti_mat = np.array([[s.wti_price for s in r.weekly_states[:n_steps]] for r in rs], dtype=float)
        crk_mat = np.array([[s.crack_spread for s in r.weekly_states[:n_steps]] for r in rs], dtype=float)
        wti_by_model[m] = wti_mat
        crack_by_model[m] = crk_mat
        per_model_wti_end[m] = round(float(np.mean(wti_mat[:, -1])), 4)
        per_model_crack_end[m] = round(float(np.mean(crk_mat[:, -1])), 4)

    wti_mean, wti_stat, wti_epist = _decompose_2d(wti_by_model)
    crk_mean, crk_stat, crk_epist = _decompose_2d(crack_by_model)

    wti_end_total = math.sqrt(float(wti_stat[-1]) ** 2 + float(wti_epist[-1]) ** 2)
    crk_end_total = math.sqrt(float(crk_stat[-1]) ** 2 + float(crk_epist[-1]) ** 2)

    ens_wti_rmse: float | None = None
    ens_crk_rmse: float | None = None
    wti_cov_1s: float | None = None
    wti_cov_2s: float | None = None
    wti_crps: float | None = None
    wti_nll: float | None = None
    crk_cov_1s: float | None = None
    crk_cov_2s: float | None = None
    crk_crps: float | None = None
    crk_nll: float | None = None
    if actual_states is not None and len(actual_states) >= n_steps:
        act_wti = np.array([s.wti_price for s in actual_states[:n_steps]], dtype=float)
        act_crk = np.array([s.crack_spread for s in actual_states[:n_steps]], dtype=float)
        wti_tot_arr = np.sqrt(wti_stat[1:] ** 2 + wti_epist[1:] ** 2)
        crk_tot_arr = np.sqrt(crk_stat[1:] ** 2 + crk_epist[1:] ** 2)

        ens_wti_rmse = round(float(np.sqrt(np.mean((wti_mean[1:] - act_wti[1:]) ** 2))), 3)
        ens_crk_rmse = round(float(np.sqrt(np.mean((crk_mean[1:] - act_crk[1:]) ** 2))), 3)

        wti_abs_err = np.abs(act_wti[1:] - wti_mean[1:])
        crk_abs_err = np.abs(act_crk[1:] - crk_mean[1:])
        wti_cov_1s = round(float(np.mean(wti_abs_err <= wti_tot_arr)), 4)
        wti_cov_2s = round(float(np.mean(wti_abs_err <= 2.0 * wti_tot_arr)), 4)
        wti_crps = round(_gaussian_crps(act_wti[1:], wti_mean[1:], wti_tot_arr), 4)
        wti_nll = round(_gaussian_nll(act_wti[1:], wti_mean[1:], wti_tot_arr), 4)

        crk_cov_1s = round(float(np.mean(crk_abs_err <= crk_tot_arr)), 4)
        crk_cov_2s = round(float(np.mean(crk_abs_err <= 2.0 * crk_tot_arr)), 4)
        crk_crps = round(_gaussian_crps(act_crk[1:], crk_mean[1:], crk_tot_arr), 4)
        crk_nll = round(_gaussian_nll(act_crk[1:], crk_mean[1:], crk_tot_arr), 4)

    return UncertaintyDecomposition(
        event_id=sample.event_id,
        mode=sample.mode,
        models=models,
        seeds=seeds,
        horizon_weeks=horizon,
        wti_end_mean=round(float(wti_mean[-1]), 4),
        wti_end_stat_std=round(float(wti_stat[-1]), 4),
        wti_end_epistemic_std=round(float(wti_epist[-1]), 4),
        wti_end_total_std=round(wti_end_total, 4),
        crack_end_mean=round(float(crk_mean[-1]), 4),
        crack_end_stat_std=round(float(crk_stat[-1]), 4),
        crack_end_epistemic_std=round(float(crk_epist[-1]), 4),
        crack_end_total_std=round(crk_end_total, 4),
        wti_path_mean_stat_std=round(float(np.mean(wti_stat[1:])), 4),
        wti_path_mean_epistemic_std=round(float(np.mean(wti_epist[1:])), 4),
        crack_path_mean_stat_std=round(float(np.mean(crk_stat[1:])), 4),
        crack_path_mean_epistemic_std=round(float(np.mean(crk_epist[1:])), 4),
        per_model_wti_end_mean=per_model_wti_end,
        per_model_crack_end_mean=per_model_crack_end,
        weekly_wti_mean=[round(float(v), 4) for v in wti_mean],
        weekly_wti_stat_std=[round(float(v), 4) for v in wti_stat],
        weekly_wti_epistemic_std=[round(float(v), 4) for v in wti_epist],
        weekly_crack_mean=[round(float(v), 4) for v in crk_mean],
        weekly_crack_stat_std=[round(float(v), 4) for v in crk_stat],
        weekly_crack_epistemic_std=[round(float(v), 4) for v in crk_epist],
        ensemble_wti_rmse_usd=ens_wti_rmse,
        ensemble_crack_rmse_usd=ens_crk_rmse,
        wti_cov_1sigma=wti_cov_1s,
        wti_cov_2sigma=wti_cov_2s,
        wti_mean_crps=wti_crps,
        wti_mean_nll=wti_nll,
        crack_cov_1sigma=crk_cov_1s,
        crack_cov_2sigma=crk_cov_2s,
        crack_mean_crps=crk_crps,
        crack_mean_nll=crk_nll,
    )


def compute_uncertainty_calibration(
    decompositions: Sequence[UncertaintyDecomposition],
) -> dict[str, float | int | None]:
    """Measure Pearson/Spearman calibration, CRPS, NLL, and ±1σ/±2σ coverage for WTI & Crack."""
    paired = [d for d in decompositions if d.ensemble_wti_rmse_usd is not None]

    def _mean_opt(vals: Sequence[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return round(float(np.mean(clean)), 4) if clean else None

    if len(paired) < 2:
        return {
            "n_events": len(paired),
            "epistemic_vs_wti_rmse_corr": None,
            "epistemic_vs_wti_rmse_spearman": None,
            "total_unc_vs_wti_rmse_corr": None,
            "total_unc_vs_wti_rmse_spearman": None,
            "epistemic_vs_crack_rmse_corr": None,
            "epistemic_vs_crack_rmse_spearman": None,
            "total_unc_vs_crack_rmse_corr": None,
            "total_unc_vs_crack_rmse_spearman": None,
            "mean_epistemic_std_wti": _mean_opt([d.wti_path_mean_epistemic_std for d in decompositions]),
            "mean_stat_std_wti": _mean_opt([d.wti_path_mean_stat_std for d in decompositions]),
            "mean_epistemic_std_crack": _mean_opt([d.crack_path_mean_epistemic_std for d in decompositions]),
            "mean_stat_std_crack": _mean_opt([d.crack_path_mean_stat_std for d in decompositions]),
            "wti_cov_1sigma": _mean_opt([d.wti_cov_1sigma for d in paired]),
            "wti_cov_2sigma": _mean_opt([d.wti_cov_2sigma for d in paired]),
            "wti_mean_crps": _mean_opt([d.wti_mean_crps for d in paired]),
            "wti_mean_nll": _mean_opt([d.wti_mean_nll for d in paired]),
            "crack_cov_1sigma": _mean_opt([d.crack_cov_1sigma for d in paired]),
            "crack_cov_2sigma": _mean_opt([d.crack_cov_2sigma for d in paired]),
            "crack_mean_crps": _mean_opt([d.crack_mean_crps for d in paired]),
            "crack_mean_nll": _mean_opt([d.crack_mean_nll for d in paired]),
        }

    epist_wti = np.array([d.wti_path_mean_epistemic_std for d in paired], dtype=float)
    total_wti = np.array(
        [math.sqrt(d.wti_path_mean_stat_std ** 2 + d.wti_path_mean_epistemic_std ** 2) for d in paired],
        dtype=float,
    )
    errs_wti = np.array([float(d.ensemble_wti_rmse_usd) for d in paired], dtype=float)

    epist_crk = np.array([d.crack_path_mean_epistemic_std for d in paired], dtype=float)
    total_crk = np.array(
        [math.sqrt(d.crack_path_mean_stat_std ** 2 + d.crack_path_mean_epistemic_std ** 2) for d in paired],
        dtype=float,
    )
    errs_crk = np.array(
        [float(d.ensemble_crack_rmse_usd) for d in paired if d.ensemble_crack_rmse_usd is not None],
        dtype=float,
    )

    def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
        if len(a) < 2 or len(a) != len(b) or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return None
        val = float(np.corrcoef(a, b)[0, 1])
        return round(val, 4) if math.isfinite(val) else None

    return {
        "n_events": len(paired),
        "epistemic_vs_wti_rmse_corr": _corr(epist_wti, errs_wti),
        "epistemic_vs_wti_rmse_spearman": _spearman_corr(epist_wti, errs_wti),
        "total_unc_vs_wti_rmse_corr": _corr(total_wti, errs_wti),
        "total_unc_vs_wti_rmse_spearman": _spearman_corr(total_wti, errs_wti),
        "epistemic_vs_crack_rmse_corr": _corr(epist_crk, errs_crk) if len(errs_crk) == len(paired) else None,
        "epistemic_vs_crack_rmse_spearman": _spearman_corr(epist_crk, errs_crk) if len(errs_crk) == len(paired) else None,
        "total_unc_vs_crack_rmse_corr": _corr(total_crk, errs_crk) if len(errs_crk) == len(paired) else None,
        "total_unc_vs_crack_rmse_spearman": _spearman_corr(total_crk, errs_crk) if len(errs_crk) == len(paired) else None,
        "mean_epistemic_std_wti": round(float(np.mean(epist_wti)), 4),
        "mean_stat_std_wti": round(float(np.mean([d.wti_path_mean_stat_std for d in paired])), 4),
        "mean_epistemic_std_crack": round(float(np.mean(epist_crk)), 4),
        "mean_stat_std_crack": round(float(np.mean([d.crack_path_mean_stat_std for d in paired])), 4),
        "wti_cov_1sigma": _mean_opt([d.wti_cov_1sigma for d in paired]),
        "wti_cov_2sigma": _mean_opt([d.wti_cov_2sigma for d in paired]),
        "wti_mean_crps": _mean_opt([d.wti_mean_crps for d in paired]),
        "wti_mean_nll": _mean_opt([d.wti_mean_nll for d in paired]),
        "crack_cov_1sigma": _mean_opt([d.crack_cov_1sigma for d in paired]),
        "crack_cov_2sigma": _mean_opt([d.crack_cov_2sigma for d in paired]),
        "crack_mean_crps": _mean_opt([d.crack_mean_crps for d in paired]),
        "crack_mean_nll": _mean_opt([d.crack_mean_nll for d in paired]),
    }


def run_multi_model_uncertainty(
    event: PolicyEvent,
    model_aliases: Sequence[str],
    seeds: Sequence[int] = (0, 1, 2),
    *,
    mode: RolloutMode = "named",
    horizon_weeks: int = 8,
    panel_path: Path | str = DEFAULT_PANEL_PARQUET,
    config_path: Path | str = DEFAULT_MODELS_YAML,
    cache_path: Path | str | None = None,
    cache_only: bool = False,
    use_dossiers: bool = True,
    enforce_constraints: bool = True,
    engine_params: EngineParams | None = None,
    init_positions_from_cot: bool = False,
    expand_v2_champions: bool = False,
) -> tuple[dict[str, list[RolloutResult]], UncertaintyDecomposition]:
    """Run K seeds across each model family (batched per model) and decompose uncertainty."""
    init_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date, panel_path=panel_path)
    actual_states = load_ground_truth_states(event, panel_path=panel_path, horizon_weeks=horizon_weeks)
    macro_ctx = (
        load_initial_macro_context_from_panel(event.announcement_date, panel_path=panel_path)
        if (engine_params is not None and engine_params.use_seasonality)
        else None
    )

    results_by_model: dict[str, list[RolloutResult]] = {}
    for alias in model_aliases:
        model_results: list[RolloutResult] = []
        client_kwargs: dict[str, object] = {
            "model_alias": alias,
            "config_path": config_path,
            "cache_only": cache_only,
        }
        if cache_path is not None:
            client_kwargs["cache_path"] = cache_path
        with LLMClient.from_config(**client_kwargs) as client:  # type: ignore[arg-type]
            for seed in seeds:
                res = run_rollout(
                    event,
                    init_state,
                    client,
                    mode=mode,
                    horizon_weeks=horizon_weeks,
                    seed=int(seed),
                    engine_params=engine_params,
                    use_dossiers=use_dossiers,
                    enforce_constraints=enforce_constraints,
                    initial_stocks_kbbl=init_stocks,
                    initial_cot_total_oi=init_oi,
                    init_positions_from_cot=init_positions_from_cot,
                    macro_context=macro_ctx,
                    expand_v2_champions=expand_v2_champions,
                )
                model_results.append(res)
        results_by_model[alias] = model_results

    decomp = decompose_rollout_uncertainty(results_by_model, actual_states=actual_states)
    return results_by_model, decomp


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Compute multi-seed statistical and cross-model epistemic uncertainty.")
    parser.add_argument("--event-id", default="2023_09_ru_diesel_ban", help="Event ID from golden_events.yaml.")
    parser.add_argument("--models", nargs="+", default=["mock", "mock-alt"], help="Model aliases from configs/models.yaml.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="Stochastic seeds (default: 0 1 2).")
    parser.add_argument("--mode", choices=("named", "anonymized"), default="named")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--v2", action="store_true", help="Use Layer 1 v2, COT-initialized books, macro cues, and 6-actor champions.")
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    event = get_event_by_id(args.event_id)
    engine_params = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML) if (args.v2 and DEFAULT_ENGINE_V2_YAML.exists()) else None
    results_by_model, decomp = run_multi_model_uncertainty(
        event,
        model_aliases=args.models,
        seeds=args.seeds,
        mode=args.mode,
        horizon_weeks=args.horizon,
        engine_params=engine_params,
        init_positions_from_cot=bool(args.v2),
        expand_v2_champions=bool(args.v2),
        cache_only=args.from_cache,
    )
    print(json.dumps(asdict(decomp), indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(asdict(decomp), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

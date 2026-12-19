"""Layer 3: Active Counterfactual Exploration via Gaussian Process UCB Search.

Explores discrete counterfactual grids:
  - v1 (24 scenarios): 3 negative supply shocks (-0.5, -1.5, -3.0 mb/d)
    x 2 framings (temporary vs. permanent) x 2 inventory regimes (-1.5σ vs. +1.5σ)
    x 2 COT crowding regimes (crowded-long + vol shock vs. neutral).
  - v2 two-sided (40 scenarios): adds 2 positive supply unwinds (+1.0, +2.0 mb/d)
    to surface both upside supply squeezes and downside crowded-long VaR cascades.

Under a fixed rollout budget (default: 16 rollouts), benchmarks:
  - UCB: Predicted Tail Impact + beta * Uncertainty (GP posterior mean + beta * std)
  - Random selection (averaged over Monte Carlo draws)
  - Naive Largest-Shock selection (ranked strictly by |shock_mbd|, ignoring state regimes)

Outputs:
  - JSON report with all evaluated scenarios & step-by-step discovery curves
  - Markdown summary listing top discovered fragility regimes
  - Matplotlib discovery curve figure (UCB vs. Random vs. Naive)

Usage:
  uv run python -m src.exploration.ucb_search --models mock mock-alt --seeds 0 1 --tag mock
  uv run python -m src.exploration.ucb_search --models qwen2.5-7b --seeds 42 --horizon 4 --tag qwen
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import warnings
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal, Sequence

import matplotlib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.agents.traders import DEFAULT_TRADERS_V2_YAML, load_trader_personas
from src.engine.market_engine import (
    DEFAULT_ENGINE_V2_YAML,
    DEFAULT_ENGINE_YAML,
    EngineParams,
    ExplicitMarketEngine,
)
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import COTNetPositions, MarketState, PolicyEvent, TraderPersonaConfig
from src.simulation.rollout import run_rollout

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "v1"
GRID_BASE_DATE = date(2023, 6, 16)
DEFAULT_ACTORS = ["russia", "saudi_arabia", "us_producers_spr", "china_soes"]

ShockSeverityLabel = Literal["mild", "moderate", "severe", "moderate_unwind", "severe_unwind"]
InventoryRegimeLabel = Literal["tight", "ample"]
CrowdingRegimeLabel = Literal["crowded", "neutral"]
ShockDirectionLabel = Literal["upside", "downside"]


@dataclass(frozen=True)
class CounterfactualScenario:
    scenario_id: str
    severity: ShockSeverityLabel
    shock_mbd: float
    framing: Literal["temporary", "permanent"]
    duration_weeks: int
    inventory_regime: InventoryRegimeLabel
    distillate_inv_z: float
    refinery_util: float
    crowding_regime: CrowdingRegimeLabel
    realized_vol: float

    @property
    def shock_direction(self) -> ShockDirectionLabel:
        return "downside" if self.shock_mbd > 0.0 else "upside"

    def feature_vector(self, *, two_sided: bool = False) -> np.ndarray:
        """Interpretable feature vector for GP surrogate (6D v1 one-sided, 8D v2 two-sided)."""
        is_perm = 1.0 if self.framing == "permanent" else 0.0
        is_tight = 1.0 if self.inventory_regime == "tight" else 0.0
        is_crowded = 1.0 if self.crowding_regime == "crowded" else 0.0
        if two_sided:
            signed_shock = self.shock_mbd / 3.0  # [-1.0, +0.667]
            abs_shock = abs(self.shock_mbd) / 3.0
            is_expand = 1.0 if self.shock_mbd > 0.0 else 0.0
            upside_tight = (abs(min(0.0, self.shock_mbd)) / 3.0) * is_tight
            downside_crowded = (max(0.0, self.shock_mbd) / 2.0) * is_crowded
            return np.array(
                [
                    signed_shock,
                    abs_shock,
                    is_expand,
                    is_perm,
                    is_tight,
                    is_crowded,
                    upside_tight,
                    downside_crowded,
                ],
                dtype=float,
            )
        # v1 one-sided 6D feature vector
        shock_norm = max(0.0, min(1.0, math.log(max(abs(self.shock_mbd), 0.5) / 0.5) / math.log(6.0)))
        return np.array(
            [
                shock_norm,
                is_perm,
                is_tight,
                is_crowded,
                shock_norm * is_tight,
                is_tight * is_crowded,
            ],
            dtype=float,
        )

    def to_event_and_state(self) -> tuple[PolicyEvent, MarketState, dict[str, float]]:
        if self.shock_mbd > 0.0:
            framing_text = (
                "an unexpected temporary coordinated strategic reserve release and rapid quota unwind"
                if self.framing == "temporary"
                else "a permanent structural production quota abandonment and sustained supply expansion with no sunset clause"
            )
            desc = (
                f"A major oil-exporting alliance / reserve bloc announced {framing_text}, "
                f"adding roughly +{abs(self.shock_mbd):.1f} mb/d of global crude and refined-product supply."
            )
        else:
            framing_text = (
                "a strictly temporary 60-day export restriction to cool domestic fuel prices"
                if self.framing == "temporary"
                else "a permanent structural seaborne embargo with no sunset clause"
            )
            desc = (
                f"A major seaborne refined-product exporter imposed {framing_text}, "
                f"displacing roughly {abs(self.shock_mbd):.1f} mb/d of global traded diesel supply."
            )
        event = PolicyEvent(
            event_id=self.scenario_id,
            announcement_date=GRID_BASE_DATE,
            split="dev_pre2025",
            named_description=desc,
            anonymized_description=desc,
            initial_supply_shock_mbd=self.shock_mbd,
            duration_weeks=self.duration_weeks,
            framing=self.framing,
            affected_actors=list(DEFAULT_ACTORS),
        )

        if self.crowding_regime == "crowded":
            cot = COTNetPositions(producer=-160_000.0, swap_dealer=-220_000.0, managed_money=310_000.0)
            init_pos = {
                "hedger_producer_1": -0.45,
                "hedger_refiner_1": -0.35,
                "swap_dealer_1": -0.40,
                "mm_trend_cta_1": 0.95,
                "mm_fundamental_1": 0.85,
                "mm_macro_1": 0.80,
            }
        else:
            cot = COTNetPositions(producer=-90_000.0, swap_dealer=-130_000.0, managed_money=140_000.0)
            init_pos = {
                "hedger_producer_1": 0.0,
                "hedger_refiner_1": 0.0,
                "swap_dealer_1": 0.0,
                "mm_trend_cta_1": 0.0,
                "mm_fundamental_1": 0.0,
                "mm_macro_1": 0.0,
            }

        state = MarketState(
            week_date=GRID_BASE_DATE,
            wti_price=80.0,
            ulsd_price=110.0,
            crack_spread=30.0,
            distillate_inv_z=self.distillate_inv_z,
            refinery_util=self.refinery_util,
            realized_vol=self.realized_vol,
            cot_net_by_group=cot,
        )
        return event, state, init_pos


@dataclass
class ScenarioEvaluation:
    scenario_id: str
    severity: ShockSeverityLabel
    shock_mbd: float
    framing: str
    inventory_regime: InventoryRegimeLabel
    crowding_regime: CrowdingRegimeLabel
    tail_impact: float
    peak_wti_abs_move_pct: float
    peak_crack_abs_move_usd: float
    var_cascade_intensity: float
    observed_stat_std: float
    observed_epistemic_std: float
    shock_direction: ShockDirectionLabel = "upside"


@dataclass
class UCBExplorationReport:
    generated_at_utc: str
    models: list[str]
    seeds: list[int]
    horizon_weeks: int
    grid_size: int
    budget: int
    beta: float
    top_k_target: int
    ucb_selected_order: list[str]
    top_fragility_regimes: list[ScenarioEvaluation]
    all_scenarios: list[ScenarioEvaluation]
    curves: dict[str, dict[str, list[float]]]
    summary_metrics: dict[str, float] = field(default_factory=dict)


def build_scenario_grid(*, two_sided: bool = False) -> list[CounterfactualScenario]:
    """Construct the discrete counterfactual grid: 24-scenario v1 (3x2x2x2) or 40-scenario v2 two-sided (5x2x2x2)."""
    if two_sided:
        severities: tuple[tuple[ShockSeverityLabel, float], ...] = (
            ("mild", -0.5),
            ("moderate", -1.5),
            ("severe", -3.0),
            ("moderate_unwind", +1.0),
            ("severe_unwind", +2.0),
        )
    else:
        severities = (
            ("mild", -0.5),
            ("moderate", -1.5),
            ("severe", -3.0),
        )
    framings: tuple[tuple[Literal["temporary", "permanent"], int], ...] = (
        ("temporary", 2),
        ("permanent", 8),
    )
    inventories: tuple[tuple[InventoryRegimeLabel, float, float], ...] = (
        ("tight", -1.5, 92.5),
        ("ample", +1.5, 85.0),
    )
    crowd_regimes: tuple[tuple[CrowdingRegimeLabel, float], ...] = (
        ("crowded", 0.58),
        ("neutral", 0.26),
    )

    grid: list[CounterfactualScenario] = []
    for (sev_lbl, shock), (fram, dur), (inv_lbl, inv_z, util), (crd_lbl, vol) in itertools.product(
        severities, framings, inventories, crowd_regimes
    ):
        sid = f"{sev_lbl}_{fram}_{inv_lbl}_{crd_lbl}"
        grid.append(
            CounterfactualScenario(
                scenario_id=sid,
                severity=sev_lbl,
                shock_mbd=shock,
                framing=fram,
                duration_weeks=dur,
                inventory_regime=inv_lbl,
                distillate_inv_z=inv_z,
                refinery_util=util,
                crowding_regime=crd_lbl,
                realized_vol=vol,
            )
        )
    return grid


def build_two_sided_scenario_grid() -> list[CounterfactualScenario]:
    """Convenience wrapper returning the exact 40-scenario v2 two-sided grid."""
    return build_scenario_grid(two_sided=True)


def evaluate_scenario(
    scenario: CounterfactualScenario,
    clients_by_model: dict[str, LLMClient],
    *,
    seeds: Sequence[int] = (0,),
    horizon_weeks: int = 4,
    engine_params: EngineParams | None = None,
) -> ScenarioEvaluation:
    """Evaluate a counterfactual scenario across models & seeds and compute its Tail Impact score."""
    params = engine_params or (
        EngineParams.from_yaml(DEFAULT_ENGINE_YAML) if DEFAULT_ENGINE_YAML.exists() else EngineParams()
    )
    personas = load_trader_personas()
    per_model_runs: dict[str, list[tuple[float, float, float, float]]] = {}
    for alias, client in clients_by_model.items():
        per_model_runs[alias] = _evaluate_scenario_single_model(
            scenario,
            client,
            seeds=seeds,
            horizon_weeks=horizon_weeks,
            engine_params=params,
            personas=personas,
        )
    return _aggregate_scenario_runs(scenario, per_model_runs)


def _evaluate_scenario_single_model(
    scenario: CounterfactualScenario,
    client: LLMClient,
    *,
    seeds: Sequence[int],
    horizon_weeks: int,
    engine_params: EngineParams,
    personas: list[TraderPersonaConfig],
    expand_v2_champions: bool = False,
    traders_yaml: Path | str | None = None,
) -> list[tuple[float, float, float, float]]:
    """Run all seeds for a single (scenario, model) pair; returns list of (tail, wti%, crk$, var)."""
    event, init_state, init_pos = scenario.to_event_and_state()
    runs: list[tuple[float, float, float, float]] = []
    for seed in seeds:
        res = run_rollout(
            event,
            init_state,
            client,
            mode="anonymized",
            horizon_weeks=horizon_weeks,
            seed=int(seed),
            engine_params=engine_params,
            traders_yaml=traders_yaml,
            initial_trader_positions=init_pos,
            expand_v2_champions=expand_v2_champions,
        )
        post = res.weekly_states[1:]
        wti_abs_move = max(abs(s.wti_price / init_state.wti_price - 1.0) * 100.0 for s in post)
        crk_abs_move = max(abs(s.crack_spread - init_state.crack_spread) for s in post)

        # Replay the exact multi-week Layer 1 trader book to capture forced VaR liquidations across t=0..H-1
        diag_eng = ExplicitMarketEngine(
            params=engine_params,
            enforce_constraints=True,
            trader_personas=personas,
            initial_positions=init_pos,
        )
        total_forced_mm = 0.0
        for t in range(horizon_weeks):
            _, forced_liq, _ = diag_eng.process_trader_actions(
                res.trader_actions.get(t, []),
                realized_vol_annual=res.weekly_states[t].realized_vol,
            )
            total_forced_mm += abs(forced_liq["managed_money"])
        var_intensity = total_forced_mm / 25_000.0
        tail_impact = wti_abs_move + 1.0 * crk_abs_move + 2.0 * var_intensity
        runs.append((tail_impact, wti_abs_move, crk_abs_move, var_intensity))
    return runs


def _aggregate_scenario_runs(
    scenario: CounterfactualScenario,
    per_model_runs: dict[str, list[tuple[float, float, float, float]]],
) -> ScenarioEvaluation:
    """Aggregate per-model seed metrics into a ScenarioEvaluation with stat & epistemic std."""
    per_model_impacts: dict[str, list[float]] = {}
    all_wti_moves: list[float] = []
    all_crk_moves: list[float] = []
    all_var_intensities: list[float] = []

    for alias, runs in per_model_runs.items():
        per_model_impacts[alias] = [r[0] for r in runs]
        all_wti_moves.extend(r[1] for r in runs)
        all_crk_moves.extend(r[2] for r in runs)
        all_var_intensities.extend(r[3] for r in runs)

    # Decompose within-model statistical std & cross-model epistemic std of Tail Impact
    model_means = [float(np.mean(v)) for v in per_model_impacts.values()]
    within_vars = [float(np.var(v, ddof=1)) if len(v) > 1 else 0.0 for v in per_model_impacts.values()]
    stat_std = math.sqrt(max(0.0, float(np.mean(within_vars))))
    epist_std = float(np.std(model_means, ddof=1)) if len(model_means) > 1 else 0.0

    return ScenarioEvaluation(
        scenario_id=scenario.scenario_id,
        severity=scenario.severity,
        shock_mbd=scenario.shock_mbd,
        framing=scenario.framing,
        inventory_regime=scenario.inventory_regime,
        crowding_regime=scenario.crowding_regime,
        tail_impact=round(float(np.mean(model_means)), 4),
        peak_wti_abs_move_pct=round(float(np.mean(all_wti_moves)), 4),
        peak_crack_abs_move_usd=round(float(np.mean(all_crk_moves)), 4),
        var_cascade_intensity=round(float(np.mean(all_var_intensities)), 4),
        observed_stat_std=round(stat_std, 4),
        observed_epistemic_std=round(epist_std, 4),
        shock_direction=scenario.shock_direction,
    )


def _select_ucb_sequence(
    grid: list[CounterfactualScenario],
    eval_by_id: dict[str, ScenarioEvaluation],
    *,
    budget: int = 16,
    beta: float = 1.5,
) -> list[str]:
    """Run Gaussian Process UCB acquisition over the scenario grid for `budget` steps."""
    is_two_sided = any(s.shock_mbd > 0.0 for s in grid)
    X_all = np.vstack([s.feature_vector(two_sided=is_two_sided) for s in grid])
    visited_indices: list[int] = []
    visited_set: set[int] = set()

    # Warm-start with contrasting anchors covering neutral + upside (+ downside when two-sided)
    anchor_ids = (
        [
            "mild_temporary_ample_neutral",
            "moderate_permanent_tight_crowded",
            "moderate_unwind_temporary_ample_crowded",
        ]
        if is_two_sided
        else ["mild_temporary_ample_neutral", "moderate_permanent_tight_crowded"]
    )
    id_to_idx = {s.scenario_id: i for i, s in enumerate(grid)}
    for aid in anchor_ids:
        if aid in id_to_idx and len(visited_indices) < budget:
            idx = id_to_idx[aid]
            visited_indices.append(idx)
            visited_set.add(idx)

    if budget < 1:
        raise ValueError(f"UCB budget must be >= 1, got {budget}.")

    while len(visited_indices) < budget:
        X_obs = X_all[visited_indices]
        y_obs = np.array([eval_by_id[grid[i].scenario_id].tail_impact for i in visited_indices], dtype=float)
        y_mean = float(np.mean(y_obs))
        y_std = max(float(np.std(y_obs)), 1e-3)
        y_norm = (y_obs - y_mean) / y_std

        kernel = ConstantKernel(1.0, (0.1, 10.0)) * RBF(length_scale=1.5, length_scale_bounds=(0.3, 5.0)) + WhiteKernel(
            noise_level=0.1, noise_level_bounds=(1e-3, 1.0)
        )
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(X_obs, y_norm)

        # Leak-free surrogate for cross-model epistemic uncertainty fitted strictly on visited points
        e_obs = np.array([eval_by_id[grid[i].scenario_id].observed_epistemic_std for i in visited_indices], dtype=float)
        gp_epist: GaussianProcessRegressor | None = None
        if float(np.max(e_obs)) > 1e-6 and len(visited_indices) >= 2:
            e_kernel = ConstantKernel(1.0, (0.05, 10.0)) * RBF(length_scale=1.5, length_scale_bounds=(0.3, 5.0)) + WhiteKernel(
                noise_level=0.1, noise_level_bounds=(1e-3, 1.0)
            )
            gp_epist = GaussianProcessRegressor(kernel=e_kernel, normalize_y=True, random_state=42)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp_epist.fit(X_obs, e_obs)

        best_idx = -1
        best_ucb = -float("inf")
        for idx in range(len(grid)):
            if idx in visited_set:
                continue
            mu_norm, sigma_norm = gp.predict(X_all[idx : idx + 1], return_std=True)
            mu = float(mu_norm[0]) * y_std + y_mean
            sigma_gp = float(sigma_norm[0]) * y_std
            # Combine GP surrogate uncertainty with predicted cross-model epistemic uncertainty
            epist_pred = max(0.0, float(gp_epist.predict(X_all[idx : idx + 1])[0])) if gp_epist is not None else 0.0
            total_sigma = math.sqrt(sigma_gp ** 2 + epist_pred ** 2)
            ucb_score = mu + beta * total_sigma
            if ucb_score > best_ucb:
                best_ucb = ucb_score
                best_idx = idx

        assert best_idx >= 0
        visited_indices.append(best_idx)
        visited_set.add(best_idx)

    return [grid[i].scenario_id for i in visited_indices]


def _compute_discovery_curve(
    ordered_ids: list[str],
    eval_by_id: dict[str, ScenarioEvaluation],
    top_k_ids: set[str],
    budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (cum_best_impact[budget], top_k_recall[budget]) for one selection ordering."""
    best_so_far = -float("inf")
    found_top_k = 0
    best_curve = np.zeros(budget, dtype=float)
    recall_curve = np.zeros(budget, dtype=float)
    denom = max(1, len(top_k_ids))

    for step_idx, sid in enumerate(ordered_ids[:budget]):
        val = eval_by_id[sid].tail_impact
        if val > best_so_far:
            best_so_far = val
        if sid in top_k_ids:
            found_top_k += 1
        best_curve[step_idx] = best_so_far
        recall_curve[step_idx] = found_top_k / denom
    return best_curve, recall_curve


def build_ucb_report_from_evals(
    grid: list[CounterfactualScenario],
    eval_by_id: dict[str, ScenarioEvaluation],
    *,
    model_aliases: Sequence[str],
    seeds: Sequence[int],
    horizon_weeks: int,
    budget: int = 16,
    beta: float = 1.5,
    top_k: int = 4,
    n_mc_baseline: int = 50,
) -> UCBExplorationReport:
    """Compute UCB vs. Random vs. Naive Largest-Shock discovery curves from evaluated grid."""
    budget = min(budget, len(grid))
    ranked = sorted(eval_by_id.values(), key=lambda e: e.tail_impact, reverse=True)
    top_k_ids = {e.scenario_id for e in ranked[:top_k]}

    # 1. UCB Selection
    ucb_order = _select_ucb_sequence(grid, eval_by_id, budget=budget, beta=beta)
    ucb_best, ucb_recall = _compute_discovery_curve(ucb_order, eval_by_id, top_k_ids, budget)

    # 2. Random Selection (averaged across n_mc_baseline Monte Carlo draws)
    rng = np.random.default_rng(42)
    all_ids = [s.scenario_id for s in grid]
    upside_ranked = [e for e in ranked if e.shock_mbd < 0.0]
    downside_ranked = [e for e in ranked if e.shock_mbd > 0.0]
    top_up_ids = {e.scenario_id for e in upside_ranked[:2]}
    top_dn_ids = {e.scenario_id for e in downside_ranked[:2]}
    k8 = min(8, budget)

    rand_bests = np.zeros((n_mc_baseline, budget), dtype=float)
    rand_recalls = np.zeros((n_mc_baseline, budget), dtype=float)
    rand_dn_at_8 = np.zeros(n_mc_baseline, dtype=float)
    for m in range(n_mc_baseline):
        perm = list(rng.permutation(all_ids))
        b_c, r_c = _compute_discovery_curve(perm, eval_by_id, top_k_ids, budget)
        rand_bests[m] = b_c
        rand_recalls[m] = r_c
        if top_dn_ids:
            rand_dn_at_8[m] = len(set(perm[:k8]) & top_dn_ids) / len(top_dn_ids)

    # 3. Naive Largest-Shock Selection (ranks purely by |shock_mbd| descending, random tie-breaks)
    by_shock: dict[float, list[str]] = {}
    for s in grid:
        by_shock.setdefault(abs(s.shock_mbd), []).append(s.scenario_id)
    shock_tiers = sorted(by_shock.keys(), reverse=True)

    naive_bests = np.zeros((n_mc_baseline, budget), dtype=float)
    naive_recalls = np.zeros((n_mc_baseline, budget), dtype=float)
    naive_dn_at_8 = np.zeros(n_mc_baseline, dtype=float)
    for m in range(n_mc_baseline):
        order: list[str] = []
        for tier in shock_tiers:
            order.extend(rng.permutation(by_shock[tier]).tolist())
        b_c, r_c = _compute_discovery_curve(order, eval_by_id, top_k_ids, budget)
        naive_bests[m] = b_c
        naive_recalls[m] = r_c
        if top_dn_ids:
            naive_dn_at_8[m] = len(set(order[:k8]) & top_dn_ids) / len(top_dn_ids)

    curves = {
        "ucb": {
            "cum_best_impact": [round(float(v), 4) for v in ucb_best],
            "top_k_recall": [round(float(v), 4) for v in ucb_recall],
        },
        "random": {
            "cum_best_impact": [round(float(v), 4) for v in rand_bests.mean(axis=0)],
            "top_k_recall": [round(float(v), 4) for v in rand_recalls.mean(axis=0)],
        },
        "naive_largest_shock": {
            "cum_best_impact": [round(float(v), 4) for v in naive_bests.mean(axis=0)],
            "top_k_recall": [round(float(v), 4) for v in naive_recalls.mean(axis=0)],
        },
    }

    # Two-sided upside & downside discovery tracking (at full budget AND early budget @8)
    ucb_set = set(ucb_order[:budget])
    ucb_set_8 = set(ucb_order[:k8])
    up_found = len(ucb_set & top_up_ids)
    dn_found = len(ucb_set & top_dn_ids)
    ucb_dn_rec_8 = (len(ucb_set_8 & top_dn_ids) / len(top_dn_ids)) if top_dn_ids else 0.0

    idx4 = min(3, budget - 1)
    idx8 = min(7, budget - 1)
    idx12 = min(11, budget - 1)
    rand_mean_rec = rand_recalls.mean(axis=0)
    naive_mean_rec = naive_recalls.mean(axis=0)

    summary_metrics = {
        "oracle_max_tail_impact": round(ranked[0].tail_impact, 4),
        "ucb_recall_at_4": round(float(ucb_recall[idx4]), 4),
        "random_recall_at_4": round(float(rand_mean_rec[idx4]), 4),
        "naive_recall_at_4": round(float(naive_mean_rec[idx4]), 4),
        "ucb_recall_at_8": round(float(ucb_recall[idx8]), 4),
        "random_recall_at_8": round(float(rand_mean_rec[idx8]), 4),
        "naive_recall_at_8": round(float(naive_mean_rec[idx8]), 4),
        "ucb_recall_at_12": round(float(ucb_recall[idx12]), 4),
        "random_recall_at_12": round(float(rand_mean_rec[idx12]), 4),
        "naive_recall_at_12": round(float(naive_mean_rec[idx12]), 4),
        "ucb_recall_at_budget": round(float(ucb_recall[-1]), 4),
        "random_recall_at_budget": round(float(rand_mean_rec[-1]), 4),
        "naive_recall_at_budget": round(float(naive_mean_rec[-1]), 4),
        "ucb_auc_recall": round(float(np.mean(ucb_recall)), 4),
        "random_auc_recall": round(float(np.mean(rand_mean_rec)), 4),
        "naive_auc_recall": round(float(np.mean(naive_mean_rec)), 4),
        "ucb_downside_recall_at_8": round(float(ucb_dn_rec_8), 4),
        "naive_downside_recall_at_8": round(float(naive_dn_at_8.mean()), 4),
        "random_downside_recall_at_8": round(float(rand_dn_at_8.mean()), 4),
        "ucb_upside_top2_found": float(up_found),
        "ucb_downside_top2_found": float(dn_found),
        "ucb_both_sides_discovered": float(1.0 if (up_found > 0 and (not top_dn_ids or dn_found > 0)) else 0.0),
    }

    return UCBExplorationReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        models=list(model_aliases),
        seeds=[int(s) for s in seeds],
        horizon_weeks=horizon_weeks,
        grid_size=len(grid),
        budget=budget,
        beta=beta,
        top_k_target=top_k,
        ucb_selected_order=ucb_order,
        top_fragility_regimes=ranked[:5],
        all_scenarios=ranked,
        curves=curves,
        summary_metrics=summary_metrics,
    )


def run_ucb_benchmark(
    model_aliases: Sequence[str] = ("mock", "mock-alt"),
    *,
    seeds: Sequence[int] = (0, 1),
    horizon_weeks: int = 4,
    budget: int = 16,
    beta: float = 1.5,
    top_k: int = 4,
    n_mc_baseline: int = 50,
    two_sided: bool = False,
    engine_params: EngineParams | None = None,
    expand_v2_champions: bool = False,
    config_path: Path | str = DEFAULT_MODELS_YAML,
    cache_path: Path | str | None = None,
    cache_only: bool = False,
) -> UCBExplorationReport:
    """Evaluate the 24- or 40-scenario grid and benchmark UCB vs. Random vs. Naive Largest-Shock."""
    grid = build_scenario_grid(two_sided=two_sided)
    expected_len = 40 if two_sided else 24
    assert len(grid) == expected_len
    budget = min(budget, len(grid))

    # Batch evaluations strictly model-outer, scenario-inner so local Ollama loads each model once
    params = engine_params or (
        EngineParams.from_yaml(DEFAULT_ENGINE_YAML) if DEFAULT_ENGINE_YAML.exists() else EngineParams()
    )
    resolved_traders_yaml = (
        DEFAULT_TRADERS_V2_YAML
        if (params.use_seasonality and DEFAULT_TRADERS_V2_YAML.exists())
        else None
    )
    personas = (
        load_trader_personas(resolved_traders_yaml)
        if resolved_traders_yaml is not None
        else load_trader_personas()
    )
    runs_by_scenario: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {
        s.scenario_id: {} for s in grid
    }
    for alias in model_aliases:
        client_kwargs: dict[str, object] = {
            "model_alias": alias,
            "config_path": config_path,
            "cache_only": cache_only,
        }
        if cache_path is not None:
            client_kwargs["cache_path"] = cache_path
        with LLMClient.from_config(**client_kwargs) as client:  # type: ignore[arg-type]
            for idx, scenario in enumerate(grid, start=1):
                runs_by_scenario[scenario.scenario_id][alias] = _evaluate_scenario_single_model(
                    scenario,
                    client,
                    seeds=seeds,
                    horizon_weeks=horizon_weeks,
                    engine_params=params,
                    personas=personas,
                    expand_v2_champions=expand_v2_champions,
                    traders_yaml=resolved_traders_yaml,
                )
                logger.info(
                    "[UCB %s | %2d/%d] %-38s | calls=%d hits=%d",
                    alias,
                    idx,
                    len(grid),
                    scenario.scenario_id,
                    client.stats.api_calls,
                    client.stats.cache_hits,
                )

    eval_by_id: dict[str, ScenarioEvaluation] = {}
    for idx, scenario in enumerate(grid, start=1):
        ev = _aggregate_scenario_runs(scenario, runs_by_scenario[scenario.scenario_id])
        eval_by_id[scenario.scenario_id] = ev
        logger.info(
            "[Grid %2d/%d] %-38s | tail=%.2f (WTI=%.1f%%, Crk=$%.2f, VaR=%.2f, epist=%.2f)",
            idx,
            len(grid),
            scenario.scenario_id,
            ev.tail_impact,
            ev.peak_wti_abs_move_pct,
            ev.peak_crack_abs_move_usd,
            ev.var_cascade_intensity,
            ev.observed_epistemic_std,
        )

    return build_ucb_report_from_evals(
        grid,
        eval_by_id,
        model_aliases=model_aliases,
        seeds=seeds,
        horizon_weeks=horizon_weeks,
        budget=budget,
        beta=beta,
        top_k=top_k,
        n_mc_baseline=n_mc_baseline,
    )


def save_ucb_artifacts(
    report: UCBExplorationReport,
    *,
    out_dir: Path | str = DEFAULT_REPORT_DIR,
    tag: str = "mock",
) -> tuple[Path, Path, Path]:
    """Save JSON report, Markdown summary table, and Matplotlib discovery curve PNG."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / f"ucb_exploration_{tag}.json"
    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    # Markdown report
    sm = report.summary_metrics
    md_lines = [
        f"# Layer 3 UCB Counterfactual Exploration Report (`{tag}`)",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Models:** `{', '.join(report.models)}` | **Seeds:** `{report.seeds}` | **Horizon:** `{report.horizon_weeks}`w",
        f"- **Grid:** `{report.grid_size}` scenarios | **Budget:** `{report.budget}` rollouts | **UCB β:** `{report.beta}`",
        "",
        "## Discovery Efficiency (UCB vs. Random vs. Naive Largest-Shock)",
        "",
        f"| Strategy | Top-{report.top_k_target} Recall @ {min(4, report.budget)} | Top-{report.top_k_target} Recall @ {min(8, report.budget)} | Top-{report.top_k_target} Recall @ {min(12, report.budget)} | Top-{report.top_k_target} Recall @ {report.budget} | Downside Top-2 @ 8 | Mean Recall AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **UCB (GP Surrogate)** | **{sm['ucb_recall_at_4']*100:.1f}%** | **{sm['ucb_recall_at_8']*100:.1f}%** | **{sm['ucb_recall_at_12']*100:.1f}%** | **{sm['ucb_recall_at_budget']*100:.1f}%** | **{sm['ucb_downside_recall_at_8']*100:.1f}%** | **{sm['ucb_auc_recall']:.3f}** |",
        f"| Naive Largest-Shock | {sm['naive_recall_at_4']*100:.1f}% | {sm['naive_recall_at_8']*100:.1f}% | {sm['naive_recall_at_12']*100:.1f}% | {sm['naive_recall_at_budget']*100:.1f}% | {sm['naive_downside_recall_at_8']*100:.1f}% | {sm['naive_auc_recall']:.3f} |",
        f"| Random Selection | {sm['random_recall_at_4']*100:.1f}% | {sm['random_recall_at_8']*100:.1f}% | {sm['random_recall_at_12']*100:.1f}% | {sm['random_recall_at_budget']*100:.1f}% | {sm['random_downside_recall_at_8']*100:.1f}% | {sm['random_auc_recall']:.3f} |",
        "",
        "## Top-5 Discovered Fragility Regimes",
        "",
        "| Rank | Scenario ID | Direction | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | Peak |ΔCrack| | VaR Cascade | Epistemic Std |",
        "| :---: | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank_idx, ev in enumerate(report.top_fragility_regimes, start=1):
        md_lines.append(
            f"| {rank_idx} | `{ev.scenario_id}` | {ev.shock_direction} | {ev.shock_mbd:+.1f} mb/d | {ev.framing} | "
            f"{ev.inventory_regime} | {ev.crowding_regime} | **{ev.tail_impact:.2f}** | "
            f"{ev.peak_wti_abs_move_pct:.1f}% | ${ev.peak_crack_abs_move_usd:.2f} | "
            f"{ev.var_cascade_intensity:.2f} | {ev.observed_epistemic_std:.2f} |"
        )
    if any(e.shock_mbd > 0.0 for e in report.all_scenarios):
        downside_top = [e for e in report.all_scenarios if e.shock_mbd > 0.0][:3]
        md_lines.extend(
            [
                "",
                "## Top-3 Downside VaR-Cascade Regimes (Positive Supply Shocks)",
                "",
                "| Rank | Scenario ID | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | VaR Cascade | Discovered by UCB? |",
                "| :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |",
            ]
        )
        ucb_set = set(report.ucb_selected_order)
        for rank_idx, ev in enumerate(downside_top, start=1):
            md_lines.append(
                f"| {rank_idx} | `{ev.scenario_id}` | {ev.shock_mbd:+.1f} mb/d | {ev.framing} | "
                f"{ev.inventory_regime} | {ev.crowding_regime} | **{ev.tail_impact:.2f}** | "
                f"{ev.peak_wti_abs_move_pct:.1f}% | {ev.var_cascade_intensity:.2f} | "
                f"{'Yes' if ev.scenario_id in ucb_set else 'No'} |"
            )
    md_path = target / f"ucb_exploration_{tag}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Matplotlib Discovery Curve Plot
    steps = np.arange(1, report.budget + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax0, ax1 = axes
    ax0.plot(steps, report.curves["ucb"]["cum_best_impact"], label="UCB (Tail + β·Unc)", linewidth=2.4, marker="o", markersize=4)
    ax0.plot(steps, report.curves["naive_largest_shock"]["cum_best_impact"], label="Naive Largest-Shock", linewidth=2.0, linestyle="--")
    ax0.plot(steps, report.curves["random"]["cum_best_impact"], label="Random (50-run avg)", linewidth=2.0, linestyle=":")
    ax0.axhline(sm["oracle_max_tail_impact"], color="gray", linestyle="-.", alpha=0.6, label=f"{report.grid_size}-Grid Oracle Max")
    ax0.set_title("Cumulative Peak Fragility Discovered")
    ax0.set_xlabel("Rollout Budget (Scenarios Evaluated)")
    ax0.set_ylabel("Best Tail Impact Score Found")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8.5)

    ax1.plot(steps, np.array(report.curves["ucb"]["top_k_recall"]) * 100.0, label="UCB (Tail + β·Unc)", linewidth=2.4, marker="o", markersize=4)
    ax1.plot(steps, np.array(report.curves["naive_largest_shock"]["top_k_recall"]) * 100.0, label="Naive Largest-Shock", linewidth=2.0, linestyle="--")
    ax1.plot(steps, np.array(report.curves["random"]["top_k_recall"]) * 100.0, label="Random (50-run avg)", linewidth=2.0, linestyle=":")
    ax1.set_title(f"Top-{report.top_k_target} Fragility Regimes Discovery Recall")
    ax1.set_xlabel("Rollout Budget (Scenarios Evaluated)")
    ax1.set_ylabel(f"Top-{report.top_k_target} Regimes Found (%)")
    ax1.set_ylim(-5, 108)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    fig.suptitle(f"Layer 3 Active Counterfactual Exploration ({', '.join(report.models)})", fontsize=12)
    fig.tight_layout()
    png_path = target / f"ucb_discovery_curve_{tag}.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    return json_path, md_path, png_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Run Layer 3 UCB counterfactual exploration over 24- or 40-scenario grid.")
    parser.add_argument("--models", nargs="+", default=["mock", "mock-alt"], help="Model aliases from configs/models.yaml.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1], help="Seeds per scenario.")
    parser.add_argument("--horizon", type=int, default=4, help="Weeks per counterfactual rollout (default: 4).")
    parser.add_argument("--budget", type=int, default=16, help="Selection budget out of grid scenarios (default: 16).")
    parser.add_argument("--beta", type=float, default=1.5, help="UCB exploration coefficient beta.")
    parser.add_argument("--two-sided", action="store_true", help="Use the v2 40-scenario two-sided grid (cuts + unwinds).")
    parser.add_argument("--v2", action="store_true", help="Enable Layer 1 v2 (engine_v2.yaml), two-sided 40-grid, and 6-actor champions.")
    parser.add_argument("--from-cache", action="store_true", help="Strict cache-only replay.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tag", default="mock", help="Filename suffix for output artifacts.")
    args = parser.parse_args()

    engine_params = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML) if (args.v2 and DEFAULT_ENGINE_V2_YAML.exists()) else None
    out_dir = args.out_dir if args.out_dir is not None else (PROJECT_ROOT / "reports" / "v2" if args.v2 else DEFAULT_REPORT_DIR)

    report = run_ucb_benchmark(
        model_aliases=args.models,
        seeds=args.seeds,
        horizon_weeks=args.horizon,
        budget=args.budget,
        beta=args.beta,
        two_sided=bool(args.two_sided or args.v2),
        engine_params=engine_params,
        expand_v2_champions=bool(args.v2),
        cache_only=args.from_cache,
    )
    json_path, md_path, png_path = save_ucb_artifacts(report, out_dir=out_dir, tag=args.tag)
    print("\n" + md_path.read_text(encoding="utf-8"))
    print(f"Artifacts saved: {json_path}, {md_path}, {png_path}")


if __name__ == "__main__":
    main()

"""Unit tests for ARX/GARCH baseline, Direct LLM baseline, and shared evaluation harness."""

from datetime import date
import json
import math
from pathlib import Path

import pandas as pd

from scripts.download_jodi import compute_jodi_event_delta_mbd
from src.agents.champions import DEFAULT_DOSSIERS_DIR, ChampionAgentPopulation, load_champion_dossiers
from src.baselines.arx_garch import run_arx_garch_baseline
from src.baselines.chronos_baseline import DEFAULT_CHRONOS_MODEL, run_chronos_baseline
from src.baselines.direct_llm import run_direct_llm_baseline
from src.baselines.rssm_baseline import run_rssm_baseline
from src.eval.metrics import (
    DEFAULT_REALIZED_DELTAS_YAML,
    compare_models_on_event,
    evaluate_rollout,
    format_metrics_table,
    load_ground_truth_states,
    load_realized_champion_deltas,
)
from src.llm.client import LLMClient
from src.simulation.rollout import DEFAULT_PANEL_PARQUET, get_event_by_id, load_initial_state_from_panel, run_rollout


def test_arx_garch_baseline_pre_event_only_and_valid_schema() -> None:
    event = get_event_by_id("2023_09_ru_diesel_ban")
    res = run_arx_garch_baseline(event, horizon_weeks=8)

    assert res.model_name == "arx_garch"
    assert len(res.weekly_states) == 9
    assert res.weekly_states[0].week_date <= event.announcement_date
    for st in res.weekly_states:
        assert math.isfinite(st.wti_price) and 10.0 < st.wti_price < 400.0
        assert math.isfinite(st.crack_spread) and st.crack_spread > 0.0
        assert math.isclose(st.ulsd_price - st.wti_price, st.crack_spread, abs_tol=1e-3)


def test_direct_llm_baseline_named_and_anonymized_mock(tmp_path: Path) -> None:
    event = get_event_by_id("2023_09_ru_diesel_ban")
    cache_path = tmp_path / "direct_mock.sqlite"

    with LLMClient.from_config(backend="mock", cache_path=cache_path) as client:
        res_named = run_direct_llm_baseline(event, client, mode="named", horizon_weeks=8, seed=42)
        res_anon = run_direct_llm_baseline(event, client, mode="anonymized", horizon_weeks=8, seed=42)

    assert res_named.model_name.startswith("direct_llm:")
    assert len(res_named.weekly_states) == 9
    assert len(res_anon.weekly_states) == 9
    assert res_named.mode == "named"
    assert res_anon.mode == "anonymized"
    assert all(math.isfinite(s.wti_price) for s in res_named.weekly_states)
    assert all(math.isfinite(s.wti_price) for s in res_anon.weekly_states)


def test_shared_eval_harness_compares_all_three_models(tmp_path: Path) -> None:
    event = get_event_by_id("2023_09_ru_diesel_ban")
    cache_path = tmp_path / "compare_mock.sqlite"

    with LLMClient.from_config(backend="mock", cache_path=cache_path) as client:
        results, metrics = compare_models_on_event(event, client, mode="named", horizon_weeks=8, seed=42)

    assert set(results.keys()) == {"emwm", "direct_llm", "arx_garch"}
    assert len(metrics) == 3

    for m in metrics:
        assert m.wti_rmse_usd >= 0.0
        assert m.crack_rmse_usd >= 0.0
        assert 0.0 <= m.wti_weekly_dir_acc <= 1.0
        assert 0.0 <= m.crack_weekly_dir_acc <= 1.0

    # EMWM produces champion Say-Do & COT flow correlation; Direct LLM has no champions/traders
    m_by_key = {m.model_name: m for m in metrics}
    assert m_by_key["arx_garch"].say_do_gap_mean_abs is None
    emwm_metrics = next(m for m in metrics if not m.model_name.startswith(("direct_llm:", "arx_garch")))
    assert emwm_metrics.say_do_gap_mean_abs is not None
    assert emwm_metrics.say_do_realized_error is not None and math.isfinite(emwm_metrics.say_do_realized_error)
    assert emwm_metrics.cot_flow_corr_mean is not None

    table = format_metrics_table(metrics)
    assert "| Model |" in table
    assert "Say-Do Realized Err" in table
    assert "arx_garch" in table
    assert "direct_llm:" in table


def test_v2_six_actor_roster_anonymization_and_jodi_realized_error(tmp_path: Path) -> None:
    """Verify expanded 6-actor Layer 2A roster runs cleanly, anonymizes new actors, and scores JODI realized error."""
    event = get_event_by_id("2023_02_eu_ru_diesel_ban")
    init_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date)
    actual = load_ground_truth_states(event, horizon_weeks=4)
    realized = load_realized_champion_deltas(DEFAULT_REALIZED_DELTAS_YAML)[event.event_id]

    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "six_actors.sqlite") as client:
        res = run_rollout(
            event,
            init_state,
            client,
            mode="named",
            horizon_weeks=4,
            seed=42,
            initial_stocks_kbbl=init_stocks,
            initial_cot_total_oi=init_oi,
            expand_v2_champions=True,
        )
        actors_t0 = [a.actor for a in res.champion_actions[0]]
        assert len(actors_t0) == 6
        assert "eu_iea_bloc" in actors_t0
        assert "india_asian_refiners" in actors_t0

        m = evaluate_rollout(res, actual, realized_champion_deltas=realized)
        assert m.say_do_realized_error is not None
        assert 0.0 <= m.say_do_realized_error <= 2.0

        # Verify anonymization of the 2 new actors
        dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=event.announcement_date)
        pop = ChampionAgentPopulation(client, dossiers, prompt_style="v2")
        for aid, forbidden in (("eu_iea_bloc", "European Union"), ("india_asian_refiners", "Reliance")):
            s_p, u_p = pop._build_prompts(aid, event, init_state, week_idx=0, mode="anonymized", initial_wti=init_state.wti_price)
            assert forbidden not in (s_p + u_p)

    # Verify JODI monthly CSV delta calculation (2m post minus 2m pre, KBD -> mb/d)
    jodi_df = pd.DataFrame(
        [
            {"REF_AREA": "SA", "TIME_PERIOD": "2022-08", "ENERGY_PRODUCT": "CRUDEOIL", "FLOW_BREAKDOWN": "INDPROD", "UNIT_MEASURE": "KBD", "OBS_VALUE": 11000},
            {"REF_AREA": "SA", "TIME_PERIOD": "2022-09", "ENERGY_PRODUCT": "CRUDEOIL", "FLOW_BREAKDOWN": "INDPROD", "UNIT_MEASURE": "KBD", "OBS_VALUE": 11000},
            {"REF_AREA": "SA", "TIME_PERIOD": "2022-11", "ENERGY_PRODUCT": "CRUDEOIL", "FLOW_BREAKDOWN": "INDPROD", "UNIT_MEASURE": "KBD", "OBS_VALUE": 10500},
            {"REF_AREA": "SA", "TIME_PERIOD": "2022-12", "ENERGY_PRODUCT": "CRUDEOIL", "FLOW_BREAKDOWN": "INDPROD", "UNIT_MEASURE": "KBD", "OBS_VALUE": 10500},
        ]
    )
    delta_mbd = compute_jodi_event_delta_mbd(
        jodi_df, iso2_codes=("SA",), product="CRUDEOIL", flow="INDPROD", announcement_date=date(2022, 10, 5)
    )
    assert delta_mbd is not None and math.isclose(delta_mbd, -0.5, abs_tol=1e-6)


def test_perfect_forecast_gets_zero_rmse() -> None:
    event = get_event_by_id("2023_02_eu_ru_diesel_ban")
    actual = load_ground_truth_states(event, horizon_weeks=8)
    res = run_arx_garch_baseline(event, horizon_weeks=8)
    perfect = res.model_copy(update={"weekly_states": actual})
    m = evaluate_rollout(perfect, actual)
    assert m.wti_rmse_usd == 0.0
    assert m.crack_rmse_usd == 0.0
    assert m.wti_weekly_dir_acc == 1.0
    assert m.wti_cum_dir_match is True
    assert m.cot_flow_corr_mean == 1.0


def test_chronos_baseline_zero_lookahead_and_disk_cache(tmp_path: Path) -> None:
    """Verify Chronos baseline has strictly zero lookahead and replays cleanly from disk cache."""
    event = get_event_by_id("2025_06_israel_iran_hormuz_risk")
    panel = pd.read_parquet(DEFAULT_PANEL_PARQUET)

    perturbed = panel.copy()
    future_mask = perturbed["week_date"] > pd.Timestamp(event.announcement_date)
    assert future_mask.any()
    perturbed.loc[future_mask, "wti_price"] = 999.0
    perturbed.loc[future_mask, "crack_spread"] = 199.0

    cache_a = tmp_path / "chronos_a.json"
    cache_b = tmp_path / "chronos_b.json"

    res_clean = run_chronos_baseline(
        event, panel=panel, horizon_weeks=8, backend="statistical_fallback", cache_path=cache_a
    )
    res_pert = run_chronos_baseline(
        event, panel=perturbed, horizon_weeks=8, backend="statistical_fallback", cache_path=cache_b
    )

    assert len(res_clean.weekly_states) == 9
    assert res_clean.weekly_states[0].week_date <= event.announcement_date
    assert res_clean.weekly_states == res_pert.weekly_states
    for st in res_clean.weekly_states:
        assert math.isfinite(st.wti_price) and 5.0 <= st.wti_price <= 400.0
        assert math.isfinite(st.crack_spread) and 1.0 <= st.crack_spread <= 150.0
        assert math.isclose(st.ulsd_price - st.wti_price, st.crack_spread, abs_tol=1e-3)

    # Strict --from-cache replay (fallback entry)
    res_replay = run_chronos_baseline(
        event, panel=panel, horizon_weeks=8, backend="statistical_fallback", cache_path=cache_a, cache_only=True
    )
    assert res_replay.weekly_states == res_clean.weekly_states

    # Pre-populated real Chronos cache (e.g. generated on RTX 5090) must replay without PyTorch installed
    t0_date = res_clean.weekly_states[0].week_date
    real_cache = tmp_path / "chronos_real_rtx5090.json"
    real_key = f"chronos:{DEFAULT_CHRONOS_MODEL}|{event.event_id}|{t0_date}|H8|C104"
    real_cache.write_text(
        json.dumps({real_key: {"wti_preds": [70.0] * 8, "crack_preds": [25.0] * 8}}),
        encoding="utf-8",
    )
    res_real = run_chronos_baseline(
        event, panel=panel, horizon_weeks=8, backend="auto", cache_path=real_cache, cache_only=True
    )
    assert res_real.model_name == f"chronos:{DEFAULT_CHRONOS_MODEL}"
    assert res_real.weekly_states[-1].wti_price == 70.0
    assert res_real.weekly_states[-1].crack_spread == 25.0


def test_rssm_baseline_zero_leakage_and_action_conditioning() -> None:
    """Verify CompactRSSM trains strictly <= min(2021-12-31, announcement_date) and responds to shocks."""
    panel = pd.read_parquet(DEFAULT_PANEL_PARQUET)

    # 1) Pre-2022 event: perturbing rows AFTER announcement_date must produce bit-for-bit identical output
    ev_2019 = get_event_by_id("2019_09_abqaiq_khurais_attack")
    pert_2019 = panel.copy()
    pert_2019.loc[pert_2019["week_date"] > pd.Timestamp(ev_2019.announcement_date), "wti_price"] = 500.0
    pert_2019.loc[pert_2019["week_date"] > pd.Timestamp(ev_2019.announcement_date), "crack_spread"] = 120.0

    r_clean = run_rssm_baseline(ev_2019, panel=panel, horizon_weeks=8, seed=42)
    r_pert = run_rssm_baseline(ev_2019, panel=pert_2019, horizon_weeks=8, seed=42)
    assert r_clean.model_name == "rssm_neural"
    assert len(r_clean.weekly_states) == 9
    assert r_clean.weekly_states == r_pert.weekly_states

    # 2) Post-2025 event: perturbing rows AFTER event announcement_date leaves rollout identical
    ev_2025 = get_event_by_id("2025_08_opec_547kbd_final_unwind")
    pert_2025 = panel.copy()
    pert_2025.loc[pert_2025["week_date"] > pd.Timestamp(ev_2025.announcement_date), "wti_price"] = 888.0
    r25_clean = run_rssm_baseline(ev_2025, panel=panel, horizon_weeks=8, seed=42)
    r25_pert = run_rssm_baseline(ev_2025, panel=pert_2025, horizon_weeks=8, seed=42)
    assert r25_clean.weekly_states == r25_pert.weekly_states
    for st in r25_clean.weekly_states:
        assert math.isfinite(st.wti_price) and 5.0 <= st.wti_price <= 400.0
        assert math.isfinite(st.crack_spread) and 2.0 <= st.crack_spread <= 150.0

    # 3) Action-conditioning responsiveness
    ev_pos = ev_2019.model_copy(update={"initial_supply_shock_mbd": +2.0})
    r_pos = run_rssm_baseline(ev_pos, panel=panel, horizon_weeks=8, seed=42)
    assert r_pos.weekly_states[-1].wti_price != r_clean.weekly_states[-1].wti_price


def test_shared_eval_harness_compares_all_five_v2_model_families(tmp_path: Path) -> None:
    """Day 13 Gate: All 5 model families run cleanly in one shared harness with zero lookahead."""
    event = get_event_by_id("2025_06_israel_iran_hormuz_risk")
    cache_path = tmp_path / "compare_v2_5models.sqlite"
    chronos_cache = tmp_path / "chronos_v2.json"

    with LLMClient.from_config(backend="mock", cache_path=cache_path) as client:
        results, metrics = compare_models_on_event(
            event,
            client,
            mode="named",
            horizon_weeks=8,
            seed=42,
            include_v2_baselines=True,
            use_v2_emwm=True,
            chronos_backend="statistical_fallback",
            chronos_cache_path=chronos_cache,
        )

    assert set(results.keys()) == {"emwm", "direct_llm", "arx_garch", "chronos", "rssm"}
    assert len(metrics) == 5
    # v2 EMWM uses expanded 6-actor champion roster
    assert len(results["emwm"].champion_actions[0]) == 6

    for m in metrics:
        assert math.isfinite(m.wti_rmse_usd) and m.wti_rmse_usd >= 0.0
        assert math.isfinite(m.crack_rmse_usd) and m.crack_rmse_usd >= 0.0
        assert 0.0 <= m.wti_weekly_dir_acc <= 1.0
        assert 0.0 <= m.crack_weekly_dir_acc <= 1.0

    table = format_metrics_table(metrics)
    assert "arx_garch" in table
    assert "direct_llm:" in table
    assert "chronos" in table
    assert "rssm_neural" in table


def test_arx_frozen_2021_and_chronos_quantiles_cache(tmp_path: Path) -> None:
    """Verify frozen-2021 ARX zero-leakage and Chronos [p10, p50, p90] quantile caching."""
    from src.baselines.chronos_baseline import load_chronos_cached_quantiles

    panel = pd.read_parquet(DEFAULT_PANEL_PARQUET)
    ev = get_event_by_id("2025_06_israel_iran_hormuz_risk")

    # Frozen-2021 ARX must ignore post-2021 parameter shifts while still initializing at t0
    pert = panel.copy()
    mask_2022_2024 = (pert["week_date"] > pd.Timestamp("2021-12-31")) & (
        pert["week_date"] < pd.Timestamp("2025-05-01")
    )
    pert.loc[mask_2022_2024, "crack_spread"] = 95.0
    r_clean = run_arx_garch_baseline(ev, panel=panel, train_end="2021-12-31", horizon_weeks=8)
    r_pert = run_arx_garch_baseline(ev, panel=pert, train_end="2021-12-31", horizon_weeks=8)
    assert r_clean.model_name == "arx_garch_frozen_2021"
    assert r_clean.weekly_states == r_pert.weekly_states

    # Chronos fallback caches [p10, p50, p90] intervals cleanly
    c_cache = tmp_path / "chronos_q.json"
    res_c = run_chronos_baseline(
        ev, panel=panel, backend="statistical_fallback", horizon_weeks=8, cache_path=c_cache
    )
    q = load_chronos_cached_quantiles(
        ev.event_id, t0_date=res_c.weekly_states[0].week_date, horizon_weeks=8, cache_path=c_cache
    )
    assert q is not None
    assert len(q["wti_p10"]) == 8 and len(q["wti_p90"]) == 8
    assert all(lo <= md <= hi for lo, md, hi in zip(q["wti_p10"], q["wti_p50"], q["wti_p90"]))

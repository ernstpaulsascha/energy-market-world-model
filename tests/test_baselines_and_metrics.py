"""Unit tests for ARX/GARCH baseline, Direct LLM baseline, and shared evaluation harness."""

from datetime import date
import math
from pathlib import Path

import pandas as pd

from scripts.download_jodi import compute_jodi_event_delta_mbd
from src.agents.champions import DEFAULT_DOSSIERS_DIR, ChampionAgentPopulation, load_champion_dossiers
from src.baselines.arx_garch import run_arx_garch_baseline
from src.baselines.direct_llm import run_direct_llm_baseline
from src.eval.metrics import (
    DEFAULT_REALIZED_DELTAS_YAML,
    compare_models_on_event,
    evaluate_rollout,
    format_metrics_table,
    load_ground_truth_states,
    load_realized_champion_deltas,
)
from src.llm.client import LLMClient
from src.simulation.rollout import get_event_by_id, load_initial_state_from_panel, run_rollout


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

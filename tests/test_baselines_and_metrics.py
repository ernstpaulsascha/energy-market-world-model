"""Unit tests for ARX/GARCH baseline, Direct LLM baseline, and shared evaluation harness."""

import math
from pathlib import Path

from src.baselines.arx_garch import run_arx_garch_baseline
from src.baselines.direct_llm import run_direct_llm_baseline
from src.eval.metrics import (
    compare_models_on_event,
    evaluate_rollout,
    format_metrics_table,
    load_ground_truth_states,
)
from src.llm.client import LLMClient
from src.simulation.rollout import get_event_by_id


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

    assert set(results.keys()) == {"simile_wm", "direct_llm", "arx_garch"}
    assert len(metrics) == 3

    for m in metrics:
        assert m.wti_rmse_usd >= 0.0
        assert m.crack_rmse_usd >= 0.0
        assert 0.0 <= m.wti_weekly_dir_acc <= 1.0
        assert 0.0 <= m.crack_weekly_dir_acc <= 1.0

    # Simile WM produces champion Say-Do & COT flow correlation; Direct LLM has no champions/traders
    m_by_key = {m.model_name: m for m in metrics}
    assert m_by_key["arx_garch"].say_do_gap_mean_abs is None
    simile_metrics = next(m for m in metrics if not m.model_name.startswith(("direct_llm:", "arx_garch")))
    assert simile_metrics.say_do_gap_mean_abs is not None
    assert simile_metrics.cot_flow_corr_mean is not None

    table = format_metrics_table(metrics)
    assert "| Model |" in table
    assert "arx_garch" in table
    assert "direct_llm:" in table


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

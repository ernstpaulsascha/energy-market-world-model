"""Fast (<2s) end-to-end 8-week walking skeleton test with --backend mock."""

import json
import math
import time
from datetime import date
from pathlib import Path

from src.llm.client import LLMClient
from src.schemas import COTNetPositions, MarketState, RolloutResult
from src.simulation.rollout import (
    DEFAULT_PANEL_PARQUET,
    get_event_by_id,
    load_initial_state_from_panel,
    run_rollout,
)


def _fallback_initial_state() -> MarketState:
    return MarketState(
        week_date=date(2023, 2, 3),
        wti_price=76.5,
        ulsd_price=121.0,
        crack_spread=44.5,
        distillate_inv_z=-0.8,
        refinery_util=86.5,
        realized_vol=0.34,
        cot_net_by_group=COTNetPositions(
            producer=-105_000.0,
            swap_dealer=-190_000.0,
            managed_money=225_000.0,
        ),
    )


def test_full_eight_week_mock_rollout_fast_and_deterministic(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    event = get_event_by_id("2023_02_eu_ru_diesel_ban")

    if DEFAULT_PANEL_PARQUET.exists():
        initial_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date)
        assert initial_state.week_date <= event.announcement_date
    else:
        initial_state, init_stocks, init_oi = _fallback_initial_state(), None, None

    log_path = tmp_path / "trace.jsonl"
    cache_path = tmp_path / "mock_cache.sqlite"

    with LLMClient.from_config(backend="mock", cache_path=cache_path) as client:
        result = run_rollout(
            event,
            initial_state,
            client,
            mode="named",
            horizon_weeks=8,
            seed=42,
            initial_stocks_kbbl=init_stocks,
            initial_cot_total_oi=init_oi,
            log_path=log_path,
        )
        # Replay with same seed must be bit-for-bit identical and 100% cache hit
        hits_before = client.stats.cache_hits
        replayed = run_rollout(
            event,
            initial_state,
            client,
            mode="named",
            horizon_weeks=8,
            seed=42,
            initial_stocks_kbbl=init_stocks,
            initial_cot_total_oi=init_oi,
        )
        assert replayed == result
        assert client.stats.cache_hits > hits_before

    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Mock rollout took too long: {elapsed:.2f}s"

    # Contract & structure assertions
    assert isinstance(result, RolloutResult)
    assert len(result.weekly_states) == 9  # t=0 .. t=8
    assert 0 in result.champion_actions and 4 in result.champion_actions
    assert len(result.champion_actions[0]) == 4
    assert len(result.trader_actions) == 8
    for week_idx in range(8):
        assert len(result.trader_actions[week_idx]) == 6

    # Physical stability across all 8 weeks
    for st in result.weekly_states:
        assert math.isfinite(st.wti_price) and 10.0 < st.wti_price < 400.0
        assert math.isfinite(st.ulsd_price) and 15.0 < st.ulsd_price < 600.0
        assert math.isclose(st.ulsd_price - st.wti_price, st.crack_spread, abs_tol=1e-3)
        assert 0.0 <= st.refinery_util <= 100.0
        assert st.realized_vol >= 0.0

    # Verify JSONL trace has 8 valid JSON records
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 8
    first_rec = json.loads(lines[0])
    assert first_rec["week_idx"] == 0
    assert len(first_rec["champion_actions"]) == 4
    assert len(first_rec["trader_actions"]) == 6


def test_mock_rollout_supports_anonymized_and_ablation_flags(tmp_path: Path) -> None:
    event = get_event_by_id("2023_02_eu_ru_diesel_ban")
    init_state = _fallback_initial_state()

    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "ablation.sqlite") as client:
        res_anon = run_rollout(
            event,
            init_state,
            client,
            mode="anonymized",
            horizon_weeks=8,
            seed=7,
            use_dossiers=False,
            enforce_constraints=False,
        )
        assert res_anon.mode == "anonymized"
        assert len(res_anon.weekly_states) == 9
        assert all(math.isfinite(s.wti_price) for s in res_anon.weekly_states)

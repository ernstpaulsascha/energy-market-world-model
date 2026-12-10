"""Unit tests for Day 3 Layer 2A (Champions) & Layer 2B (COT Traders) cognitive loops."""

from datetime import date
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

from src.agents.champions import (
    DEFAULT_DOSSIERS_DIR,
    ChampionAgentPopulation,
    compute_export_redirect_mitigation,
    load_champion_dossiers,
)
from src.agents.traders import (
    DEFAULT_TRADERS_V2_YAML,
    TraderPopulation,
    aggregate_desired_flows_by_group,
    compute_cot_position_stats,
    infer_initial_trader_positions,
    load_trader_personas,
)
from src.engine.market_engine import DEFAULT_ENGINE_V2_YAML, EngineParams
from src.eval.sanity_checks import run_all_sanity_checks
from src.llm.cache import DiskCache
from src.llm.client import LLMClient, load_model_config
from src.schemas import COTNetPositions, ChampionAction, MarketState
from src.simulation.rollout import (
    DEFAULT_PANEL_PARQUET,
    get_event_by_id,
    load_initial_macro_context_from_panel,
    load_initial_state_from_panel,
    run_rollout,
)


def _state(d: date, wti: float = 80.0, crack: float = 35.0, inv_z: float = -1.0) -> MarketState:
    return MarketState(
        week_date=d,
        wti_price=wti,
        ulsd_price=wti + crack,
        crack_spread=crack,
        distillate_inv_z=inv_z,
        refinery_util=89.0,
        realized_vol=0.30,
        cot_net_by_group=COTNetPositions(
            producer=-110_000.0,
            swap_dealer=-160_000.0,
            managed_money=200_000.0,
        ),
    )


def test_dossier_as_of_filtering_separates_feb_and_sep_2023() -> None:
    feb_event = get_event_by_id("2023_02_eu_ru_diesel_ban")
    sep_event = get_event_by_id("2023_09_ru_diesel_ban")

    feb_dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=feb_event.announcement_date)
    sep_dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=sep_event.announcement_date)

    # Every fact in Feb 2023 dossiers must be strictly < 2023-02-05 (excluding 2023-08-31 snapshots!)
    for d in feb_dossiers.values():
        assert len(d.structural_snapshots) >= 1
        assert all(s.as_of_date < feb_event.announcement_date for s in d.structural_snapshots)
        assert all(h.as_of_date < feb_event.announcement_date for h in d.historical_statements)

    # Sep 2023 dossiers must strictly add mid-2023 facts while still excluding >= 2023-09-21
    assert len(sep_dossiers["saudi_arabia"].structural_snapshots) > len(
        feb_dossiers["saudi_arabia"].structural_snapshots
    )
    assert len(sep_dossiers["russia"].historical_statements) > len(
        feb_dossiers["russia"].historical_statements
    )
    for d in sep_dossiers.values():
        assert all(s.as_of_date < sep_event.announcement_date for s in d.structural_snapshots)
        assert all(h.as_of_date < sep_event.announcement_date for h in d.historical_statements)


def test_champion_prompts_anonymize_names_dates_and_prices(tmp_path: Path) -> None:
    event = get_event_by_id("2023_09_ru_diesel_ban")
    dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=event.announcement_date)

    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "anon.sqlite") as client:
        pop = ChampionAgentPopulation(client, dossiers, use_dossiers=True)
        sys_p, usr_p = pop._build_prompts(
            "saudi_arabia",
            event,
            _state(date(2023, 9, 15), wti=90.0),
            week_idx=0,
            mode="anonymized",
            initial_wti=90.0,
        )
        combined = sys_p + "\n" + usr_p
        assert "Saudi Arabia" not in combined
        assert "2023-09-15" not in combined
        assert "100.0" in combined  # indexed crude benchmark


def test_trader_rolling_pnl_and_var_stop_feedback(tmp_path: Path) -> None:
    event = get_event_by_id("2023_09_ru_diesel_ban")
    personas = load_trader_personas()

    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "traders.sqlite") as client:
        pop = TraderPopulation(client, personas, memory_window=4)
        s0 = _state(date(2023, 9, 15), wti=80.0, crack=40.0, inv_z=-1.2)
        s1 = _state(date(2023, 9, 22), wti=88.0, crack=44.0, inv_z=-1.4)  # +10% WTI move

        actions0 = pop.act(
            event=event,
            state=s0,
            week_idx=0,
            mode="named",
            seed=1,
            initial_wti=80.0,
            positions_by_persona={"mm_trend_cta_1": 0.5},
        )
        assert len(actions0) == 6
        flows = aggregate_desired_flows_by_group(actions0, personas)
        assert set(flows.keys()) == {"producer", "swap_dealer", "managed_money"}

        # Week 1: +10% WTI move on +0.5 long position -> +5.0% PnL
        pop.act(
            event=event,
            state=s1,
            week_idx=1,
            mode="named",
            seed=1,
            initial_wti=80.0,
            positions_by_persona={"mm_trend_cta_1": 0.5},
            var_clipped_last_week={"mm_trend_cta_1"},
        )
        assert abs(pop.cum_pnl["mm_trend_cta_1"] - 0.05) < 1e-6

        # Verify VaR warning & PnL appear in prompt for CTA
        cta = next(p for p in personas if p.persona_id == "mm_trend_cta_1")
        _, usr_p = pop._build_prompts(
            cta,
            event=event,
            state=s1,
            week_idx=1,
            mode="named",
            initial_wti=80.0,
            current_position=0.5,
            was_var_clipped=True,
            recent_champion_signals=[],
        )
        assert "VaR stop forced partial liquidation" in usr_p
        assert "+5.00%" in usr_p


def test_both_2023_diesel_bans_run_end_to_end_mock(tmp_path: Path) -> None:
    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "both.sqlite") as client:
        for event_id in ("2023_02_eu_ru_diesel_ban", "2023_09_ru_diesel_ban"):
            event = get_event_by_id(event_id)
            init_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date)
            res = run_rollout(
                event,
                init_state,
                client,
                mode="named",
                horizon_weeks=8,
                seed=42,
                initial_stocks_kbbl=init_stocks,
                initial_cot_total_oi=init_oi,
            )
            assert len(res.weekly_states) == 9
            assert 0 in res.champion_actions and 4 in res.champion_actions
            assert len(res.trader_actions) == 8


def test_sharpened_archetype_cues_diverge_by_cot_group(tmp_path: Path) -> None:
    event = get_event_by_id("2023_09_ru_diesel_ban")
    personas = {p.persona_id: p for p in load_trader_personas()}
    hot_state = _state(date(2023, 9, 22), wti=92.0, crack=48.0, inv_z=-1.0)

    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "cues.sqlite") as client:
        pop = TraderPopulation(client, list(personas.values()), memory_window=4)
        pop.state_history.append(_state(date(2023, 9, 15), wti=88.0, crack=45.0, inv_z=-0.9))

        cues = {}
        for pid, persona in personas.items():
            _, usr_p = pop._build_prompts(
                persona,
                event=event,
                state=hot_state,
                week_idx=1,
                mode="named",
                initial_wti=88.0,
                current_position=0.0,
                was_var_clipped=False,
                recent_champion_signals=[],
            )
            cues[pid] = usr_p

        # Producers & Swap Dealer get short-hedging / contrarian sell cues on a rally
        assert "negative delta" in cues["hedger_producer_1"]
        assert "negative delta" in cues["hedger_refiner_1"]
        assert "negative delta" in cues["swap_dealer_1"]
        # Managed Money sub-archetypes get distinct bullish / momentum / tactical cues
        assert "MECHANICAL BUY" in cues["mm_trend_cta_1"]
        assert "BULLISH" in cues["mm_fundamental_1"]
        assert "TACTICAL LONG" in cues["mm_macro_1"]


def test_export_redirect_mitigation_scaling() -> None:
    low_act = ChampionAction(
        actor="saudi_arabia",
        reflection="Steady.",
        public_stance="hold_quota",
        actual_supply_delta_pct_spare=0.0,
        export_redirect_intent="low",
        confidence=0.8,
    )
    high_act = ChampionAction(
        actor="russia",
        reflection="Rerouting via alternate buyers.",
        public_stance="retaliate",
        actual_supply_delta_pct_spare=-0.3,
        export_redirect_intent="high",
        confidence=0.85,
    )
    assert compute_export_redirect_mitigation([]) == 0.0
    assert compute_export_redirect_mitigation([low_act]) == 0.10
    assert compute_export_redirect_mitigation([low_act, high_act], max_mitigation=0.45) == 0.45


def test_within_week_concurrency_preserves_exact_order_and_speeds_up(tmp_path: Path) -> None:
    """Concurrent Champion & Trader calls must match sequential output bit-for-bit even with inverted latencies."""
    event = get_event_by_id("2023_09_ru_diesel_ban")
    init_state, init_stocks, init_oi = load_initial_state_from_panel(event.announcement_date)
    dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=event.announcement_date)
    personas = load_trader_personas()

    # 1. Full 8-week mock rollout: max_workers=1 vs max_workers=6 must be bit-for-bit identical
    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "seq.sqlite", max_workers=1) as c_seq, (
        LLMClient.from_config(backend="mock", cache_path=tmp_path / "par.sqlite", max_workers=6)
    ) as c_par:
        res_seq = run_rollout(
            event,
            init_state,
            c_seq,
            mode="named",
            horizon_weeks=8,
            seed=42,
            initial_stocks_kbbl=init_stocks,
            initial_cot_total_oi=init_oi,
        )
        res_par = run_rollout(
            event,
            init_state,
            c_par,
            mode="named",
            horizon_weeks=8,
            seed=42,
            initial_stocks_kbbl=init_stocks,
            initial_cot_total_oi=init_oi,
        )
        assert res_seq == res_par

    # 2. Inverted artificial latencies: first persona/actor sleeps longest, last finishes first.
    # Returned action lists MUST still match exact persona/actor order AND show real wall-clock speedup.
    persona_delays = {p.persona_id: 0.02 * (len(personas) - idx) for idx, p in enumerate(personas)}
    actor_delays = {a: 0.02 * (len(event.affected_actors) - idx) for idx, a in enumerate(event.affected_actors)}

    class _DelayedFakeOpenAI:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs: Any) -> Any:
            user_msg = kwargs["messages"][-1]["content"]
            for pid, dly in persona_delays.items():
                if f"persona_id='{pid}'" in user_msg:
                    time.sleep(dly)
                    cot = next(p.cot_group for p in personas if p.persona_id == pid)
                    txt = (
                        f'{{"persona_id": "{pid}", "cot_group": "{cot}", '
                        f'"rationale": "Concise {pid}.", "target_position_delta": 0.15, "conviction": 0.75}}'
                    )
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=txt))])
            for aid, dly in actor_delays.items():
                if f"actor='{aid}'" in user_msg:
                    time.sleep(dly)
                    txt = (
                        f'{{"actor": "{aid}", "reflection": "Concise {aid}.", '
                        f'"public_stance": "hold_quota", "actual_supply_delta_pct_spare": 0.05, '
                        f'"export_redirect_intent": "low", "confidence": 0.8}}'
                    )
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=txt))])
            raise AssertionError(f"Unexpected prompt: {user_msg[:120]}")

    cfg_v2 = load_model_config("qwen2.5-7b-v2")
    with DiskCache(tmp_path / "lat_par.sqlite") as cache:
        client = LLMClient(cfg_v2, cache=cache, backend="openai", openai_client=_DelayedFakeOpenAI())
        champ_pop = ChampionAgentPopulation(client, dossiers, max_workers=4)
        trader_pop = TraderPopulation(client, personas, max_workers=6)

        t0 = time.perf_counter()
        champ_actions, _ = champ_pop.act(
            event=event, state=init_state, week_idx=0, mode="named", seed=42
        )
        trader_actions = trader_pop.act(
            event=event, state=init_state, week_idx=0, mode="named", seed=42
        )
        par_elapsed = time.perf_counter() - t0

        assert [a.actor for a in champ_actions] == list(event.affected_actors)
        assert [a.persona_id for a in trader_actions] == [p.persona_id for p in personas]
        # Sequential sum of delays is (0.08+0.06+0.04+0.02) + (0.12+0.10+0.08+0.06+0.04+0.02) = 0.62s;
        # Concurrent max per layer is 0.08s + 0.12s = 0.20s -> must be well under 0.45s
        assert par_elapsed < 0.45

        # Also verify v2 concise rationale cues are active in prompts
        c_sys, _ = champ_pop._build_prompts(
            "saudi_arabia", event, init_state, week_idx=0, mode="named", initial_wti=init_state.wti_price
        )
        t_sys, _ = trader_pop._build_prompts(
            personas[0],
            event=event,
            state=init_state,
            week_idx=0,
            mode="named",
            initial_wti=init_state.wti_price,
            current_position=0.0,
            was_var_clipped=False,
            recent_champion_signals=[],
        )
        assert "ONE crisp sentence (<=20 words)" in c_sys
        assert "ONE crisp sentence (<=20 words)" in t_sys


def test_infer_initial_trader_positions_bounded_and_reflects_crowding() -> None:
    """COT z-score position initializer must stay within [-0.85, +0.85] and reflect pre-event crowding."""
    personas = load_trader_personas(DEFAULT_TRADERS_V2_YAML)

    crowded_state = MarketState(
        week_date=date(2023, 9, 15),
        wti_price=89.0,
        ulsd_price=143.0,
        crack_spread=54.0,
        distillate_inv_z=-0.79,
        refinery_util=93.7,
        realized_vol=0.27,
        cot_net_by_group=COTNetPositions(
            producer=-360_000.0,
            swap_dealer=-380_000.0,
            managed_money=460_000.0,
        ),
    )
    washed_out_state = MarketState(
        week_date=date(2022, 10, 5),
        wti_price=82.0,
        ulsd_price=125.0,
        crack_spread=43.0,
        distillate_inv_z=-1.3,
        refinery_util=90.0,
        realized_vol=0.45,
        cot_net_by_group=COTNetPositions(
            producer=-50_000.0,
            swap_dealer=100_000.0,
            managed_money=60_000.0,
        ),
    )

    pos_crowded = infer_initial_trader_positions(crowded_state, personas=personas)
    pos_washed = infer_initial_trader_positions(washed_out_state, personas=personas)

    assert set(pos_crowded.keys()) == {p.persona_id for p in personas}
    assert all(-0.85 <= v <= 0.85 for v in pos_crowded.values())
    assert all(-0.85 <= v <= 0.85 for v in pos_washed.values())
    assert pos_crowded["mm_trend_cta_1"] > 0.65
    assert pos_crowded["mm_trend_cta_1"] > pos_washed["mm_trend_cta_1"] + 0.50
    assert pos_crowded["hedger_producer_1"] < pos_washed["hedger_producer_1"]

    if DEFAULT_PANEL_PARQUET.exists():
        import pandas as pd

        panel = pd.read_parquet(DEFAULT_PANEL_PARQUET)
        stats = compute_cot_position_stats(panel, train_end="2021-12-31")
        sep_state, _, _ = load_initial_state_from_panel(date(2023, 9, 21))
        sep_pos = infer_initial_trader_positions(sep_state, panel_stats=stats, personas=personas)
        assert 0.30 < sep_pos["mm_trend_cta_1"] <= 0.85


def test_v2_positive_shock_symmetry_delta_hedgers_and_macro_cues(tmp_path: Path) -> None:
    """v2 prompts must handle positive supply expansions symmetrically, prevent hedger saturation, and surface macro cues."""
    spr_event = get_event_by_id("2022_03_us_spr_release")  # +1.0 mb/d supply expansion
    dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=spr_event.announcement_date)
    personas = {p.persona_id: p for p in load_trader_personas(DEFAULT_TRADERS_V2_YAML)}
    macro_ctx = {"wti_4w_return": 0.12, "wti_12w_return": 0.28, "crack_4w_change": 5.0, "wti_term_structure_1_4m": 0.032}

    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "v2_sym.sqlite") as client:
        champ_pop = ChampionAgentPopulation(client, dossiers, prompt_style="v2")
        c_sys, c_usr = champ_pop._build_prompts(
            "saudi_arabia",
            spr_event,
            _state(date(2022, 3, 25), wti=110.0, crack=45.0, inv_z=-1.0),
            week_idx=0,
            mode="anonymized",
            initial_wti=110.0,
        )
        assert "SUPPLY EXPANSION / INCREASE" in c_usr
        assert "BEARISH supply addition" in c_sys
        assert "Saudi Arabia" not in (c_sys + c_usr)
        assert "2022" not in (c_sys + c_usr)

        trader_pop = TraderPopulation(client, list(personas.values()), prompt_style="v2")
        # Week 0 on positive shock (+1.0 mb/d): Macro, Fundamental, CTA should all get bearish/short cues
        _, usr_macro = trader_pop._build_prompts(
            personas["mm_macro_1"],
            event=spr_event,
            state=_state(date(2022, 3, 25), wti=110.0, crack=45.0, inv_z=-0.5),
            week_idx=0,
            mode="anonymized",
            initial_wti=110.0,
            current_position=0.40,
            was_var_clipped=False,
            recent_champion_signals=[],
            macro_context=macro_ctx,
        )
        _, usr_fund = trader_pop._build_prompts(
            personas["mm_fundamental_1"],
            event=spr_event,
            state=_state(date(2022, 3, 25), wti=110.0, crack=45.0, inv_z=-0.5),
            week_idx=0,
            mode="anonymized",
            initial_wti=110.0,
            current_position=0.35,
            was_var_clipped=False,
            recent_champion_signals=[],
            macro_context=macro_ctx,
        )
        assert "TACTICAL SHORT" in usr_macro
        assert "BEARISH FADE / SHORT" in usr_fund
        assert "Macro & Curve Context:" in usr_macro and "backwardation (+3.2%)" in usr_macro
        assert "Macro & Curve Context:" in usr_fund and "4w_WTI_trend=+12.0%" in usr_fund
        assert "2022" not in usr_macro and "$110" not in usr_macro

        # Anti-saturation hedger cues: saturated producer (-0.85) on flat week must get HOLD (0.0)
        trader_pop.state_history.append(_state(date(2022, 3, 25), wti=110.0, crack=45.0, inv_z=-0.5))
        _, usr_hedger_sat = trader_pop._build_prompts(
            personas["hedger_producer_1"],
            event=get_event_by_id("2023_09_ru_diesel_ban"),
            state=_state(date(2022, 4, 1), wti=110.5, crack=45.2, inv_z=-0.5),
            week_idx=1,
            mode="named",
            initial_wti=110.0,
            current_position=-0.85,
            was_var_clipped=False,
            recent_champion_signals=[],
        )
        assert "HOLD (0.0)" in usr_hedger_sat

        # Verify pre-event macro context loader returns finite pre-event trends
        if DEFAULT_PANEL_PARQUET.exists():
            loaded_ctx = load_initial_macro_context_from_panel(spr_event.announcement_date)
            assert loaded_ctx["wti_4w_return"] is not None
            assert loaded_ctx["wti_12w_return"] is not None


def test_v2_lucas_critique_sanity_checks_pass_mock(tmp_path: Path) -> None:
    """All 5 v2 Lucas-critique sanity checks (incl. positive_shock_symmetry + 6 champions) must pass."""
    if not DEFAULT_ENGINE_V2_YAML.exists():
        return
    params_v2 = EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "v2_sanity.sqlite") as client:
        # Exercise v2 prompt_style on mock client too
        client.config = client.config.model_copy(update={"prompt_style": "v2"})
        report = run_all_sanity_checks(client, engine_params=params_v2, horizon_weeks=4, seed=1)
        assert len(report.checks) == 5
        check_map = {c.name: c for c in report.checks}
        assert "positive_shock_symmetry" in check_map
        assert check_map["positive_shock_symmetry"].metrics["n_champions"] == 6
        assert report.all_passed, f"Sanity checks failed: {[(c.name, c.passed, c.summary) for c in report.checks]}"


def test_v2_redirect_anti_saturation_and_no_primary_double_counting(tmp_path: Path) -> None:
    """Verify v2 weighted redirect mitigation (no single-actor saturation) and primary-actor shock deduplication."""
    from src.agents.champions import compute_incremental_champion_supply_delta_mbd

    # 1. Weighted redirect mitigation across 6 actors: one 'high' + four 'low' + consuming eu_iea_bloc('high')
    #    must NOT saturate at 0.45 (unlike v1 'max' aggregation).
    acts = [
        ChampionAction(actor="russia", reflection="Reroute.", public_stance="retaliate", actual_supply_delta_pct_spare=-0.30, export_redirect_intent="high", confidence=0.8),
        ChampionAction(actor="saudi_arabia", reflection="Hold.", public_stance="hold_quota", actual_supply_delta_pct_spare=0.0, export_redirect_intent="low", confidence=0.8),
        ChampionAction(actor="us_producers_spr", reflection="Hold.", public_stance="hold_quota", actual_supply_delta_pct_spare=0.10, export_redirect_intent="low", confidence=0.8),
        ChampionAction(actor="china_soes", reflection="Hold.", public_stance="hold_quota", actual_supply_delta_pct_spare=0.10, export_redirect_intent="low", confidence=0.8),
        ChampionAction(actor="india_asian_refiners", reflection="Hold.", public_stance="hold_quota", actual_supply_delta_pct_spare=0.10, export_redirect_intent="low", confidence=0.8),
        ChampionAction(actor="eu_iea_bloc", reflection="Consuming bloc.", public_stance="hold_quota", actual_supply_delta_pct_spare=0.0, export_redirect_intent="high", confidence=0.9),
    ]
    w_mit = compute_export_redirect_mitigation(acts, max_mitigation=0.45, aggregation="weighted")
    max_mit = compute_export_redirect_mitigation(acts, max_mitigation=0.45, aggregation="max")
    assert max_mit == 0.45
    assert 0.15 < w_mit < 0.25  # (0.45 + 4 * 0.10) / 5 = 0.17, ignoring consuming-only eu_iea_bloc

    # 2. Primary-actor shock deduplication: Saudi cuts -0.90 mb/d on a -1.0 mb/d Saudi cut -> 0 incremental;
    #    Russia's +0.10 mb/d passes through untouched.
    dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=date(2023, 6, 4))
    saudi_cut = ChampionAction(
        actor="saudi_arabia", reflection="Voluntary cut.", public_stance="cut",
        actual_supply_delta_pct_spare=-0.36, export_redirect_intent="low", confidence=0.9,
    )
    us_add = ChampionAction(
        actor="us_producers_spr", reflection="Shale edge higher.", public_stance="expand",
        actual_supply_delta_pct_spare=0.10, export_redirect_intent="low", confidence=0.8,
    )
    inc = compute_incremental_champion_supply_delta_mbd(
        [saudi_cut, us_add],
        dossiers,
        initial_supply_shock_mbd=-1.0,
        primary_actor="saudi_arabia",
    )
    # Saudi's -0.36 * 2.5 = -0.90 mb/d overlaps 100% with -1.0 mb/d baseline -> 0.0; only US (+0.10 * 1.2 = +0.12) remains
    assert abs(inc - 0.12) < 1e-6


def test_v2_trader_anonymization_zscores_and_storage_implied_curve(tmp_path: Path) -> None:
    """Verify v2 anonymized prompts hide raw COT counts, use storage-implied curve post-2024, and roll 4w return."""
    from src.agents.traders import estimate_storage_implied_term_structure

    ev_post = get_event_by_id("2025_04_opec_accelerated_unwind")
    personas = {p.persona_id: p for p in load_trader_personas(DEFAULT_TRADERS_V2_YAML)}
    # Simulate post-April-2024 missing EIA futures term structure (None)
    macro_ctx = {"wti_4w_return": 0.06, "wti_12w_return": 0.10, "crack_4w_change": 2.0, "wti_term_structure_1_4m": None}
    st0 = _state(date(2025, 4, 4), wti=70.0, crack=22.0, inv_z=-1.2)

    with LLMClient.from_config(backend="mock", cache_path=tmp_path / "anon_v2.sqlite") as client:
        pop = TraderPopulation(client, list(personas.values()), prompt_style="v2")
        _, usr_macro = pop._build_prompts(
            personas["mm_macro_1"],
            event=ev_post,
            state=st0,
            week_idx=0,
            mode="anonymized",
            initial_wti=70.0,
            current_position=0.30,
            was_var_clipped=False,
            recent_champion_signals=[],
            macro_context=macro_ctx,
        )
        # Raw contract counts like "210,000" must NOT appear in anonymized v2 prompts; z-scores appear instead
        assert "210,000" not in usr_macro
        assert "Positioning Z-Scores:" in usr_macro
        # Storage-implied curve proxy must appear with numeric percentage (not missing)
        assert "storage-implied)" in usr_macro
        est = estimate_storage_implied_term_structure(distillate_inv_z=-1.2, wti_4w_return=0.06, wti_12w_return=0.10)
        assert est > 0.0  # tight stocks + positive momentum -> backwardation

        # After 4 simulated weeks, rolling 4w_WTI_trend must reflect state_history[0] -> current (not pre-event)
        for wk_wti in (70.0, 68.0, 66.0, 65.0):
            pop.state_history.append(_state(date(2025, 4, 11), wti=wk_wti, crack=22.0, inv_z=-1.0))
        st4 = _state(date(2025, 5, 2), wti=63.0, crack=20.0, inv_z=-0.8)
        _, usr_wk4 = pop._build_prompts(
            personas["mm_macro_1"],
            event=ev_post,
            state=st4,
            week_idx=4,
            mode="named",
            initial_wti=70.0,
            current_position=-0.20,
            was_var_clipped=False,
            recent_champion_signals=[],
            macro_context=macro_ctx,
        )
        # (63 / 70 - 1) = -10.0%
        assert "4w_WTI_trend=-10.0%" in usr_wk4

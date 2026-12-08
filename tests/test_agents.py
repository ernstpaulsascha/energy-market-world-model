"""Unit tests for Day 3 Layer 2A (Champions) & Layer 2B (COT Traders) cognitive loops."""

from datetime import date
from pathlib import Path

from src.agents.champions import (
    DEFAULT_DOSSIERS_DIR,
    ChampionAgentPopulation,
    compute_export_redirect_mitigation,
    load_champion_dossiers,
)
from src.agents.traders import (
    TraderPopulation,
    aggregate_desired_flows_by_group,
    load_trader_personas,
)
from src.llm.client import LLMClient
from src.schemas import COTNetPositions, ChampionAction, MarketState
from src.simulation.rollout import get_event_by_id, load_initial_state_from_panel, run_rollout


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

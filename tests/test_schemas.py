"""Unit tests for frozen Pydantic contracts in src/schemas.py."""

from datetime import date

import pytest
from pydantic import ValidationError

from src.schemas import (
    COTNetPositions,
    ChampionAction,
    ChampionDossier,
    ComplianceRecord,
    HistoricalStatement,
    MarketState,
    PolicyEvent,
    RolloutResult,
    StructuralSnapshot,
    TraderAction,
    TraderPersonaConfig,
)


def _sample_market_state() -> MarketState:
    return MarketState(
        week_date=date(2023, 9, 22),
        wti_price=90.0,
        ulsd_price=138.6,
        crack_spread=48.6,
        distillate_inv_z=-1.2,
        refinery_util=89.5,
        realized_vol=0.28,
        cot_net_by_group=COTNetPositions(
            producer=-120000.0,
            swap_dealer=-45000.0,
            managed_money=195000.0,
        ),
    )


def test_market_state_valid_and_getitem() -> None:
    state = _sample_market_state()
    assert state.wti_price == 90.0
    assert state.cot_net_by_group["managed_money"] == 195000.0
    assert state.cot_net_by_group.producer == -120000.0


def test_market_state_rejects_invalid_bounds_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        MarketState(
            week_date=date(2023, 9, 22),
            wti_price=-5.0,
            ulsd_price=138.6,
            crack_spread=48.6,
            distillate_inv_z=-1.2,
            refinery_util=89.5,
            realized_vol=0.28,
            cot_net_by_group=COTNetPositions(
                producer=0.0, swap_dealer=0.0, managed_money=0.0
            ),
        )

    with pytest.raises(ValidationError):
        MarketState(
            week_date=date(2023, 9, 22),
            wti_price=90.0,
            ulsd_price=138.6,
            crack_spread=48.6,
            distillate_inv_z=-1.2,
            refinery_util=105.0,  # > 100%
            realized_vol=0.28,
            cot_net_by_group=COTNetPositions(
                producer=0.0, swap_dealer=0.0, managed_money=0.0
            ),
        )

    with pytest.raises(ValidationError):
        COTNetPositions(
            producer=0.0,
            swap_dealer=0.0,
            managed_money=0.0,
            unknown_group=1.0,  # type: ignore[call-arg]
        )


def test_policy_event_modes() -> None:
    event = PolicyEvent(
        event_id="2023_09_ru_diesel_ban",
        announcement_date=date(2023, 9, 21),
        split="dev_pre2025",
        named_description="Russia announced a temporary diesel export ban.",
        anonymized_description="A major exporter announced a temporary diesel export ban.",
        initial_supply_shock_mbd=-0.9,
        duration_weeks=4,
        framing="temporary",
        affected_actors=["russia", "saudi_arabia", "us_producers_spr", "china_soes"],
    )
    assert "Russia" in event.description_for_mode("named")
    assert "Russia" not in event.description_for_mode("anonymized")


def test_champion_action_bounds() -> None:
    action = ChampionAction(
        actor="saudi_arabia",
        reflection="Maintain OPEC+ discipline while avoiding demand destruction.",
        public_stance="hold_quota",
        actual_supply_delta_pct_spare=0.1,
        export_redirect_intent="medium",
        confidence=0.8,
    )
    assert action.public_stance == "hold_quota"

    with pytest.raises(ValidationError):
        ChampionAction(
            actor="saudi_arabia",
            reflection="Invalid delta",
            public_stance="expand",
            actual_supply_delta_pct_spare=1.5,
            export_redirect_intent="low",
            confidence=0.5,
        )


def test_trader_action_bounds() -> None:
    action = TraderAction(
        persona_id="cta_trend_1",
        cot_group="managed_money",
        rationale="Positive momentum in distillate cracks; adding long exposure.",
        target_position_delta=0.45,
        conviction=0.75,
    )
    assert action.cot_group == "managed_money"

    with pytest.raises(ValidationError):
        TraderAction(
            persona_id="cta_trend_1",
            cot_group="managed_money",
            rationale="Invalid conviction",
            target_position_delta=0.2,
            conviction=1.2,
        )


def test_rollout_result_json_roundtrip() -> None:
    result = RolloutResult(
        event_id="2023_09_ru_diesel_ban",
        mode="named",
        model_name="mock",
        seed=42,
        weekly_states=[_sample_market_state()],
        champion_actions={
            0: [
                ChampionAction(
                    actor="russia",
                    reflection="Domestic fuel prices require temporary export curbs.",
                    public_stance="cut",
                    actual_supply_delta_pct_spare=-0.5,
                    export_redirect_intent="high",
                    confidence=0.85,
                )
            ]
        },
        trader_actions={
            0: [
                TraderAction(
                    persona_id="fund_energy_1",
                    cot_group="managed_money",
                    rationale="Tight distillate stocks amplify ban impact.",
                    target_position_delta=0.6,
                    conviction=0.8,
                )
            ]
        },
    )

    dumped = result.model_dump_json()
    restored = RolloutResult.model_validate_json(dumped)
    assert restored == result
    assert 0 in restored.champion_actions
    assert 0 in restored.trader_actions


def test_champion_dossier_strict_as_of_filter() -> None:
    dossier = ChampionDossier(
        actor_id="saudi_arabia",
        display_name="Saudi Arabia (Ministry of Energy / Saudi Aramco)",
        structural_snapshots=[
            StructuralSnapshot(
                as_of_date=date(2022, 12, 31),
                fiscal_breakeven_usd=80.9,
                spare_capacity_mbd=2.5,
                export_dependency="very_high",
                sanction_exposure="low",
                notes="Pre-event snapshot.",
            ),
            StructuralSnapshot(
                as_of_date=date(2023, 9, 21),  # Equal to cutoff -> must be excluded
                fiscal_breakeven_usd=82.0,
                spare_capacity_mbd=2.4,
                export_dependency="very_high",
                sanction_exposure="low",
                notes="Same-day snapshot should not leak.",
            ),
        ],
        historical_statements=[
            HistoricalStatement(
                as_of_date=date(2022, 10, 5),
                summary="OPEC+ announced 2.0 mb/d cut.",
            ),
            HistoricalStatement(
                as_of_date=date(2023, 10, 1),
                summary="Post-event statement.",
            ),
        ],
        compliance_track_record=[
            ComplianceRecord(
                as_of_date=date(2022, 12, 31),
                announced_vs_actual="Historically high compliance.",
            )
        ],
    )

    filtered = dossier.filter_as_of(date(2023, 9, 21))
    assert len(filtered.structural_snapshots) == 1
    assert filtered.structural_snapshots[0].as_of_date == date(2022, 12, 31)
    assert len(filtered.historical_statements) == 1
    assert filtered.historical_statements[0].as_of_date == date(2022, 10, 5)
    assert len(filtered.compliance_track_record) == 1


def test_trader_persona_config() -> None:
    persona = TraderPersonaConfig(
        persona_id="hedger_refiner_1",
        name="US Gulf Coast Refiner Hedger",
        cot_group="producer",
        mandate="Lock in favorable diesel crack spreads and hedge physical inventory.",
        risk_budget=1.0,
        var_limit=0.05,
        horizon_weeks=8,
    )
    assert persona.cot_group == "producer"

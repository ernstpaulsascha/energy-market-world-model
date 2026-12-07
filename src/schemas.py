"""Frozen Pydantic contracts for the Energy Market World Model (v1).

All layers (data ingestion, Layer 1 market engine, Layer 2A national champions,
Layer 2B COT traders, baselines, Layer 3 exploration, and evaluation) communicate
exclusively through these schemas.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Shared Literals & Constants
# ---------------------------------------------------------------------------

COTGroup = Literal["producer", "swap_dealer", "managed_money"]
EventSplit = Literal["dev_pre2025", "test_post_cutoff"]
PolicyFraming = Literal["temporary", "permanent"]
RolloutMode = Literal["named", "anonymized"]
PublicStance = Literal["cut", "hold_quota", "expand", "retaliate", "release_spr"]
RedirectIntent = Literal["low", "medium", "high"]
ExposureLevel = Literal["low", "medium", "high", "very_high"]

V1_CHAMPION_ACTORS: tuple[str, ...] = (
    "saudi_arabia",
    "russia",
    "us_producers_spr",
    "china_soes",
)


class _StrictModel(BaseModel):
    """Base contract forbidding unexpected fields for strict JSON/YAML validation."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Core Simulation Contracts
# ---------------------------------------------------------------------------


class COTNetPositions(_StrictModel):
    """Weekly CFTC Disaggregated COT net positions (Long - Short) by trader group."""

    producer: float = Field(
        ..., description="Producer/Merchant/Processor/User net position (contracts or normalized)."
    )
    swap_dealer: float = Field(
        ..., description="Swap Dealer net position (contracts or normalized)."
    )
    managed_money: float = Field(
        ..., description="Managed Money net position (contracts or normalized)."
    )

    def __getitem__(self, key: COTGroup) -> float:
        return getattr(self, key)


class MarketState(_StrictModel):
    """Weekly observable physical and financial market state (zero lookahead)."""

    week_date: date = Field(..., description="Decision/observation date for the weekly step.")
    wti_price: float = Field(..., gt=0.0, description="WTI Cushing OK spot price ($/bbl).")
    ulsd_price: float = Field(
        ..., gt=0.0, description="NY Harbor ULSD spot price converted to $/bbl ($/gal * 42)."
    )
    crack_spread: float = Field(
        ..., description="ULSD diesel crack spread in $/bbl (ulsd_price - wti_price)."
    )
    distillate_inv_z: float = Field(
        ..., description="US distillate ending stocks z-score vs. 5-year seasonal norm."
    )
    refinery_util: float = Field(
        ..., ge=0.0, le=100.0, description="US refinery operable capacity utilization (%)."
    )
    realized_vol: float = Field(
        ..., ge=0.0, description="Realized / EWMA WTI return volatility."
    )
    cot_net_by_group: COTNetPositions = Field(
        ..., description="CFTC Disaggregated net positioning across the three COT groups."
    )


class PolicyEvent(_StrictModel):
    """Structured geopolitical / energy policy shock used to seed a rollout."""

    event_id: str = Field(..., min_length=1, description="Unique identifier for the event.")
    announcement_date: date = Field(..., description="Public announcement date of the event.")
    split: EventSplit = Field(
        ..., description="Evaluation split: pre-2025 dev or strictly post-cutoff test."
    )
    named_description: str = Field(
        ..., min_length=1, description="Original factual description naming countries/entities."
    )
    anonymized_description: str = Field(
        ...,
        min_length=1,
        description="Anti-memorization description masking names/dates with indexed prices.",
    )
    initial_supply_shock_mbd: float = Field(
        ...,
        description="Estimated initial direct flow impact in mb/d (negative = supply loss).",
    )
    duration_weeks: int = Field(
        ..., ge=1, description="Expected or announced duration of the policy shock in weeks."
    )
    framing: PolicyFraming = Field(
        ..., description="Whether the policy is framed as temporary or permanent."
    )
    affected_actors: list[str] = Field(
        ..., min_length=1, description="List of national champion actor IDs affected by the event."
    )

    def description_for_mode(self, mode: RolloutMode) -> str:
        """Return the event prompt text corresponding to the requested rollout mode."""
        return self.named_description if mode == "named" else self.anonymized_description


class ChampionAction(_StrictModel):
    """Layer 2A National Champion strategic response capturing the Say-Do Gap."""

    actor: str = Field(..., min_length=1, description="National champion actor ID.")
    reflection: str = Field(
        ..., min_length=1, description="One-paragraph strategic reasoning / rolling reflection."
    )
    public_stance: PublicStance = Field(
        ..., description="Publicly announced policy stance ('Say')."
    )
    actual_supply_delta_pct_spare: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Actual physical supply adjustment as a fraction of spare capacity ('Do') in [-1, 1].",
    )
    export_redirect_intent: RedirectIntent = Field(
        ..., description="Intent to reroute sanctioned/displaced barrels to alternate buyers."
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Agent confidence in this strategic assessment."
    )


class TraderAction(_StrictModel):
    """Layer 2B CFTC COT trader persona weekly positioning decision."""

    persona_id: str = Field(..., min_length=1, description="Unique ID of the trader persona.")
    cot_group: COTGroup = Field(
        ..., description="CFTC Disaggregated COT category this persona belongs to."
    )
    rationale: str = Field(
        ..., min_length=1, description="Concise trading rationale and rolling reflection."
    )
    target_position_delta: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Desired normalized position change in [-1, 1] prior to Layer 1 VaR clipping.",
    )
    conviction: float = Field(
        ..., ge=0.0, le=1.0, description="Trader conviction level in [0, 1]."
    )


class RolloutResult(_StrictModel):
    """Complete output of a single multi-week world model or baseline rollout."""

    event_id: str = Field(..., min_length=1, description="ID of the simulated PolicyEvent.")
    mode: RolloutMode = Field(..., description="Whether named or anonymized event framing was used.")
    model_name: str = Field(
        ..., min_length=1, description="LLM or baseline identifier (e.g., 'Qwen2.5-7B-Instruct', 'arx_garch', 'mock')."
    )
    seed: int = Field(..., description="Random seed for reproducibility.")
    weekly_states: list[MarketState] = Field(
        ..., min_length=1, description="Ordered weekly MarketState trajectory from t=0..T."
    )
    champion_actions: dict[int, list[ChampionAction]] = Field(
        default_factory=dict,
        description="Layer 2A champion actions keyed by week index t when triggered.",
    )
    trader_actions: dict[int, list[TraderAction]] = Field(
        default_factory=dict,
        description="Layer 2B trader actions keyed by week index t.",
    )


# ---------------------------------------------------------------------------
# Dossier & Configuration Contracts (Anti-Leakage Enforced)
# ---------------------------------------------------------------------------


class StructuralSnapshot(_StrictModel):
    """Time-stamped structural snapshot of a national champion."""

    as_of_date: date
    fiscal_breakeven_usd: float | None = Field(default=None, gt=0.0)
    spare_capacity_mbd: float = Field(..., ge=0.0)
    export_dependency: ExposureLevel
    sanction_exposure: ExposureLevel
    notes: str = Field(..., min_length=1)


class HistoricalStatement(_StrictModel):
    """Time-stamped historical public statement or policy announcement."""

    as_of_date: date
    summary: str = Field(..., min_length=1)


class ComplianceRecord(_StrictModel):
    """Time-stamped historical compliance / Say-Do track record entry."""

    as_of_date: date
    announced_vs_actual: str = Field(..., min_length=1)


class ChampionDossier(_StrictModel):
    """Pre-event grounding dossier for a Layer 2A national champion."""

    actor_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    structural_snapshots: list[StructuralSnapshot] = Field(default_factory=list)
    historical_statements: list[HistoricalStatement] = Field(default_factory=list)
    compliance_track_record: list[ComplianceRecord] = Field(default_factory=list)

    def filter_as_of(self, cutoff_date: date) -> ChampionDossier:
        """Return a strictly leak-free dossier keeping only facts with as_of_date < cutoff_date."""
        return ChampionDossier(
            actor_id=self.actor_id,
            display_name=self.display_name,
            structural_snapshots=[
                s for s in self.structural_snapshots if s.as_of_date < cutoff_date
            ],
            historical_statements=[
                h for h in self.historical_statements if h.as_of_date < cutoff_date
            ],
            compliance_track_record=[
                c for c in self.compliance_track_record if c.as_of_date < cutoff_date
            ],
        )


class TraderPersonaConfig(_StrictModel):
    """Configuration spec for a Layer 2B CFTC COT trader persona (configs/traders.yaml)."""

    persona_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    cot_group: COTGroup
    mandate: str = Field(..., min_length=1)
    risk_budget: float = Field(..., gt=0.0)
    var_limit: float = Field(..., gt=0.0)
    horizon_weeks: int = Field(..., ge=1)

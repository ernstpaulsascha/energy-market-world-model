"""Natural-language scenario parser for the Chat-to-Simulation Copilot.

Converts free-text user prompts (e.g. "What happens to diesel cracks if OPEC+
permanently unwinds 2 mb/d while Managed Money is crowded long?") into a
validated, user-editable ParsedScenario confirmation pill. Supports both live
LLM-structured extraction (via LLMClient) and an instant deterministic fallback.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.llm.client import LLMClient
from src.schemas import PolicyEvent, PolicyFraming

logger = logging.getLogger(__name__)

ALL_CHAMPION_ACTORS: tuple[str, ...] = (
    "saudi_arabia",
    "russia",
    "us_producers_spr",
    "china_soes",
    "eu_iea_bloc",
    "india_asian_refiners",
)

InventoryOverride = Literal["live", "tight", "ample"]
CrowdingOverride = Literal["live", "crowded", "neutral"]


class ParsedScenarioDraft(BaseModel):
    """Strict LLM extraction target for free-text scenario prompts."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=3, max_length=120)
    named_description: str = Field(..., min_length=10)
    anonymized_description: str = Field(..., min_length=10)
    initial_supply_shock_mbd: float = Field(..., ge=-4.5, le=4.5)
    framing: PolicyFraming
    duration_weeks: int = Field(..., ge=1, le=12)
    horizon_weeks: int = Field(default=8, ge=2, le=12)
    affected_actors: list[str] = Field(..., min_length=1)
    inventory_override: InventoryOverride = "live"
    crowding_override: CrowdingOverride = "live"
    rationale: str = Field(..., min_length=5)


class ParsedScenario(ParsedScenarioDraft):
    """Confirmed / editable scenario configuration returned to the frontend."""

    golden_event_id: str | None = None
    announcement_date: date | None = None
    parser_source: Literal["llm", "heuristic", "golden_event"] = "heuristic"

    def to_policy_event(
        self,
        *,
        event_id: str,
        reference_date: date,
    ) -> PolicyEvent:
        valid_actors = [a for a in self.affected_actors if a in ALL_CHAMPION_ACTORS]
        if not valid_actors:
            valid_actors = ["saudi_arabia", "russia", "us_producers_spr", "china_soes"]
        return PolicyEvent(
            event_id=event_id,
            announcement_date=self.announcement_date or reference_date,
            split="test_post_cutoff",
            named_description=self.named_description.strip(),
            anonymized_description=self.anonymized_description.strip(),
            initial_supply_shock_mbd=round(float(self.initial_supply_shock_mbd), 3),
            duration_weeks=int(self.duration_weeks),
            framing=self.framing,
            affected_actors=valid_actors,
        )


_ANONYMIZE_SUBS: tuple[tuple[str, str], ...] = (
    (r"\bSaudi Arabia\b|\bSaudi Aramco\b|\bSaudi\b", "Swing Exporter A"),
    (r"\bOPEC\+\b|\bOPEC\b", "a major oil-exporting alliance"),
    (r"\bRussia(?:n)?\b|\bMoscow\b", "Sanctioned Exporter B"),
    (r"\bUnited States\b|\bU\.S\.A?\.?\b|\bUS\b", "Private Producer & Strategic Reserve Bloc C"),
    (r"\bChina\b|\bChinese\b|\bBeijing\b", "Major Importer & State Refining Bloc D"),
    (r"\bEuropean Union\b|\bEurope(?:an)?\b|\bEU\b|\bIEA\b|\bG7\b", "Consuming & Strategic Reserve Bloc E"),
    (r"\bIndia(?:n)?\b|\bAsian refiners?\b", "Swing Refining & Arbitrage Hub F"),
    (r"\bIran(?:ian)?\b", "a Persian Gulf crude exporter"),
    (r"\bStrait of Hormuz\b|\bHormuz\b", "a critical maritime crude chokepoint"),
    (r"\bRed Sea\b|\bSuez\b", "a major intercontinental tanker corridor"),
    (r"\bWTI\b|\bBrent\b", "benchmark crude"),
    (r"\bSPR\b", "strategic petroleum reserves"),
)


def anonymize_text(text: str) -> str:
    """Mask country/entity names for anti-memorization anonymized rollouts."""
    out = text.strip()
    for pattern, repl in _ANONYMIZE_SUBS:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


_POSITIVE_WORDS = (
    "unwind",
    "release",
    "spr",
    "strategic reserve",
    "expand",
    "expansion",
    "increase",
    "surge",
    "boost",
    "add",
    "adding",
    "lift ban",
    "lift sanction",
    "restore",
    "price war",
    "abandon quota",
    "flood",
    "pump more",
    "raise output",
    "raise production",
    "hike output",
    "supply addition",
)

_NEGATIVE_WORDS = (
    "cut",
    "cuts",
    "ban",
    "embargo",
    "sanction",
    "disrupt",
    "disruption",
    "blockade",
    "hormuz",
    "attack",
    "strike",
    "outage",
    "halt",
    "restrict",
    "restriction",
    "freeze",
    "closure",
    "close",
    "curb",
    "curtail",
    "shortage",
    "offline",
    "knock out",
    "loss",
    "tighten",
    "reduce",
)

_ACTOR_PATTERNS: tuple[tuple[str, str], ...] = (
    ("saudi_arabia", r"\b(saudi|aramco|opec|gulf|hormuz|iran|riyadh)\b"),
    ("russia", r"\b(russia|russian|moscow|urals|siberia|ukraine)\b"),
    ("us_producers_spr", r"\b(us|u\.s\.|united states|spr|strategic petroleum|shale|permian|doe|america|washington)\b"),
    ("china_soes", r"\b(china|chinese|beijing|sinopec|petrochina|cnooc)\b"),
    ("eu_iea_bloc", r"\b(eu|europe|european|iea|g7|brussels|uk|britain)\b"),
    ("india_asian_refiners", r"\b(india|indian|asia|asian|refiner|reliance|singapore)\b"),
)


def _extract_shock_mbd(text: str) -> tuple[float, int]:
    """Return (signed_shock_mbd, direction_hint: +1/-1)."""
    low = text.lower()
    pos_score = sum(1 for w in _POSITIVE_WORDS if w in low)
    neg_score = sum(1 for w in _NEGATIVE_WORDS if w in low)

    # 1. Explicit mb/d or million barrels per day
    m_mbd = re.search(
        r"([+-]?\s*\d+(?:\.\d+)?)\s*(?:mb/d|mbd|mmb/d|mmbd|m\s*b/d|million\s+barrels?\s*(?:per|/)\s*day)",
        low,
    )
    explicit_sign: int | None = None
    magnitude: float | None = None
    if m_mbd:
        raw_num = m_mbd.group(1).replace(" ", "")
        if raw_num.startswith("+"):
            explicit_sign = 1
        elif raw_num.startswith("-"):
            explicit_sign = -1
        magnitude = abs(float(raw_num))
    else:
        # 2. kb/d or thousand barrels per day
        m_kbd = re.search(
            r"([+-]?\s*\d[\d,]*(?:\.\d+)?)\s*(?:kb/d|kbd|b/d|bpd|thousand\s+barrels?\s*(?:per|/)\s*day)",
            low,
        )
        if m_kbd:
            raw_num = m_kbd.group(1).replace(" ", "").replace(",", "")
            if raw_num.startswith("+"):
                explicit_sign = 1
            elif raw_num.startswith("-"):
                explicit_sign = -1
            val = abs(float(raw_num))
            # Handle 400,000 b/d vs 400 kb/d
            if "kb" in m_kbd.group(0) or "thousand" in m_kbd.group(0):
                magnitude = val / 1000.0
            else:
                magnitude = val / 1_000_000.0 if val >= 5000 else val / 1000.0
        else:
            # 3. Total million barrels release (e.g. "50 million barrel SPR release")
            m_tot = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|million)\s*(?:bbl|barrels?)", low)
            if m_tot:
                tot_mb = float(m_tot.group(1))
                # Spread across ~60-90 days as effective daily rate, clamped
                magnitude = max(0.3, min(2.5, round(tot_mb / 90.0, 2)))

    if explicit_sign is not None:
        sign = explicit_sign
    elif pos_score > neg_score:
        sign = 1
    elif neg_score > pos_score:
        sign = -1
    else:
        sign = -1

    if magnitude is None:
        # Sensible domain defaults by severity words
        if any(w in low for w in ("massive", "severe", "hormuz", "blockade", "full embargo", "price war")):
            magnitude = 2.5
        elif any(w in low for w in ("spr", "release", "mild", "modest", "small")):
            magnitude = 1.0
        else:
            magnitude = 1.5

    signed = max(-4.5, min(4.5, round(sign * magnitude, 2)))
    return signed, sign


def _extract_duration_and_framing(text: str, sign: int) -> tuple[PolicyFraming, int]:
    low = text.lower()
    dur_weeks: int | None = None

    m_wk = re.search(r"(\d+)\s*[-]?\s*(?:weeks?|wks?|w\b)", low)
    m_day = re.search(r"(\d+)\s*[-]?\s*days?", low)
    m_mo = re.search(r"(\d+)\s*[-]?\s*months?", low)

    if m_wk:
        dur_weeks = max(1, min(12, int(m_wk.group(1))))
    elif m_day:
        dur_weeks = max(1, min(12, round(int(m_day.group(1)) / 7.0)))
    elif m_mo:
        dur_weeks = max(1, min(12, int(m_mo.group(1)) * 4))

    perm_hits = any(
        w in low
        for w in ("permanent", "structural", "indefinite", "no sunset", "long-term", "embargo", "sanction", "abandon")
    )
    temp_hits = any(
        w in low
        for w in ("temporary", "short-term", "emergency", "spr", "attack", "strike", "outage", "60-day", "30-day")
    )

    if perm_hits and not temp_hits:
        framing: PolicyFraming = "permanent"
    elif temp_hits and not perm_hits:
        framing = "temporary"
    elif dur_weeks is not None:
        framing = "temporary" if dur_weeks <= 4 else "permanent"
    else:
        framing = "temporary" if sign > 0 and "spr" in low else "permanent"

    if dur_weeks is None:
        dur_weeks = 8 if framing == "permanent" else 4
    return framing, dur_weeks


def _extract_actors(text: str) -> list[str]:
    low = text.lower()
    matched: list[tuple[int, str]] = []
    for actor_id, pat in _ACTOR_PATTERNS:
        m = re.search(pat, low)
        if m:
            matched.append((m.start(), actor_id))
    matched.sort(key=lambda item: item[0])
    ordered = [actor_id for _, actor_id in matched]
    for fallback in ("saudi_arabia", "russia", "us_producers_spr", "china_soes", "eu_iea_bloc", "india_asian_refiners"):
        if fallback not in ordered:
            ordered.append(fallback)
    return ordered


def _extract_regimes(text: str) -> tuple[InventoryOverride, CrowdingOverride]:
    low = text.lower()
    if any(w in low for w in ("tight invent", "tight stock", "tight market", "low stock", "low invent", "tight distillate", "stocks are tight")):
        inv: InventoryOverride = "tight"
    elif any(w in low for w in ("ample invent", "ample stock", "high stock", "glut", "oversuppl", "surplus")):
        inv = "ample"
    else:
        inv = "live"

    if any(w in low for w in ("crowded", "crowded long", "stretched long", "high vol", "var cascade", "leveraged long")):
        crowd: CrowdingOverride = "crowded"
    elif any(w in low for w in ("neutral position", "light position", "un-crowded", "uncrowded", "washed out", "neutral cot")):
        crowd = "neutral"
    else:
        crowd = "live"
    return inv, crowd


def _make_title(text: str, shock_mbd: float, framing: PolicyFraming) -> str:
    clean = re.sub(r"^(?:what\s+(?:happens|if)\s+(?:to\s+[\w\s]+?\s+)?(?:if|when)?\s*)", "", text.strip(), flags=re.I)
    clean = clean.rstrip("?!. ")
    if len(clean) > 64:
        clean = clean[:61].rsplit(" ", 1)[0] + "..."
    if len(clean) >= 8:
        return clean[0].upper() + clean[1:]
    direction = "Supply Expansion" if shock_mbd > 0 else "Supply Disruption"
    return f"{framing.title()} {abs(shock_mbd):.1f} mb/d {direction}"


def parse_scenario_heuristic(prompt: str, *, horizon_weeks: int = 8) -> ParsedScenario:
    """Fast, deterministic NLP parser for energy policy shock prompts."""
    cleaned = " ".join(prompt.strip().split())
    if not cleaned:
        cleaned = "OPEC+ announces a 1.5 mb/d supply cut amid tight distillate inventories."

    shock_mbd, sign = _extract_shock_mbd(cleaned)
    framing, duration_weeks = _extract_duration_and_framing(cleaned, sign)
    actors = _extract_actors(cleaned)
    inv_override, crowd_override = _extract_regimes(cleaned)

    m_hor = re.search(r"(?:over|horizon|simulate|next)\s+(\d+)\s*[-]?\s*weeks?", cleaned.lower())
    eff_horizon = max(2, min(12, int(m_hor.group(1)))) if m_hor else max(2, min(12, int(horizon_weeks)))

    dir_phrase = (
        f"adding roughly +{abs(shock_mbd):.2f} mb/d of global supply"
        if shock_mbd > 0
        else f"disrupting roughly {abs(shock_mbd):.2f} mb/d of global supply"
    )
    named_desc = (
        f"Custom scenario: {cleaned} "
        f"(Structured framing: {framing}, {dir_phrase} over an expected {duration_weeks}-week window.)"
    )
    anon_desc = anonymize_text(named_desc)
    title = _make_title(cleaned, shock_mbd, framing)

    regime_bits = []
    if inv_override != "live":
        regime_bits.append(f"inventory={inv_override}")
    if crowd_override != "live":
        regime_bits.append(f"crowding={crowd_override}")
    regime_note = f" with {', '.join(regime_bits)}" if regime_bits else " on latest live market state"

    rationale = (
        f"Parsed as {framing} {shock_mbd:+.2f} mb/d shock ({duration_weeks}w duration, "
        f"primary actor: {actors[0]}){regime_note}."
    )

    return ParsedScenario(
        title=title,
        named_description=named_desc,
        anonymized_description=anon_desc,
        initial_supply_shock_mbd=shock_mbd,
        framing=framing,
        duration_weeks=duration_weeks,
        horizon_weeks=eff_horizon,
        affected_actors=actors,
        inventory_override=inv_override,
        crowding_override=crowd_override,
        rationale=rationale,
        parser_source="heuristic",
    )


def parse_scenario_prompt(
    prompt: str,
    *,
    llm_client: LLMClient | None = None,
    horizon_weeks: int = 8,
) -> ParsedScenario:
    """Parse a natural-language user prompt using the LLM when live, else heuristic fallback."""
    fallback = parse_scenario_heuristic(prompt, horizon_weeks=horizon_weeks)
    if llm_client is None or llm_client.backend == "mock" or llm_client.cache_only:
        return fallback

    sys_prompt = (
        "You are the intake parser for an Energy Market World Model simulator.\n"
        "Convert the user's natural-language geopolitical/energy policy question into a strict JSON scenario.\n"
        "Conventions:\n"
        "- initial_supply_shock_mbd < 0 for supply cuts, bans, embargoes, outages, chokepoint closures.\n"
        "- initial_supply_shock_mbd > 0 for OPEC+ quota unwinds, SPR releases, supply surges.\n"
        "- framing: 'temporary' (short-term, emergency, SPR, attacks) or 'permanent' (structural embargo, quota abandonment).\n"
        "- affected_actors: ordered list from ['saudi_arabia', 'russia', 'us_producers_spr', 'china_soes', 'eu_iea_bloc', 'india_asian_refiners'], putting the primary actor FIRST.\n"
        "- inventory_override: 'tight' if user asks for tight/low stocks, 'ample' for high stocks/glut, else 'live'.\n"
        "- crowding_override: 'crowded' if user asks for crowded longs/high vol/VaR stress, 'neutral' for neutral positioning, else 'live'.\n"
        "- anonymized_description: rewrite named_description replacing country/alliance names with neutral anonymized descriptors."
    )
    usr_prompt = (
        f"User prompt: {prompt.strip()}\n"
        f"Default horizon_weeks: {horizon_weeks}.\n"
        "Output ParsedScenarioDraft JSON."
    )
    try:
        draft = llm_client.complete_structured(
            sys_prompt,
            usr_prompt,
            ParsedScenarioDraft,
            seed=42,
            temperature=0.1,
            max_tokens=360,
        )
        clean_actors = [a for a in draft.affected_actors if a in ALL_CHAMPION_ACTORS]
        for a in ALL_CHAMPION_ACTORS:
            if a not in clean_actors:
                clean_actors.append(a)
        return ParsedScenario(
            **draft.model_dump(exclude={"affected_actors"}),
            affected_actors=clean_actors,
            parser_source="llm",
        )
    except Exception as exc:
        logger.warning("LLM intake parsing failed (%s); falling back to heuristic parser.", exc)
        return fallback

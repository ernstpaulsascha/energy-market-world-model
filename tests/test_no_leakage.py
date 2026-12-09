"""Mechanical zero-leakage & benchmark integrity audit across all Golden Events.

Verifies for EVERY event in data/events/golden_events.yaml:
  1. Event split matches announcement_date (< 2025-01-01 for dev_pre2025; >= 2025-01-01 for test_post_cutoff).
  2. Every dossier fact loaded via load_champion_dossiers(cutoff_date=event.announcement_date)
     strictly satisfies as_of_date < event.announcement_date, AND every affected actor has at least
     one pre-event structural snapshot (no empty dossiers).
  3. Anonymized descriptions contain zero leaked country/organization names or calendar years.
  4. Complete t=0..8 (9 consecutive weekly Friday rows) ground truth exists in
     data/processed/weekly_panel.parquet with zero gaps and zero NaNs in core columns.
"""

from datetime import date
import math
from pathlib import Path
import re

import pandas as pd

from src.agents.champions import (
    DEFAULT_DOSSIERS_DIR,
    V2_EXTRA_CHAMPION_ACTORS,
    load_champion_dossiers,
)
from src.eval.metrics import DEFAULT_REALIZED_DELTAS_YAML, load_realized_champion_deltas
from src.simulation.rollout import DEFAULT_PANEL_PARQUET, load_golden_events

POST_CUTOFF_DATE = date(2025, 1, 1)

BANNED_ANONYMIZED_TOKENS = (
    r"\brussia\b",
    r"\brussian\b",
    r"\bsaudi\b",
    r"\bopec\b",
    r"\bunited states\b",
    r"\bu\.s\.\b",
    r"\bchina\b",
    r"\bchinese\b",
    r"\beuropean union\b",
    r"\beu\b",
    r"\beurope\b",
    r"\bg7\b",
    r"\biea\b",
    r"\biran\b",
    r"\bgazprom\b",
    r"\bsurgutneftegas\b",
    r"\brosneft\b",
    r"\blukoil\b",
    r"\btrump\b",
    r"\bbiden\b",
    r"\bisrael\b",
    r"\bisraeli\b",
    r"\bhormuz\b",
    r"\babqaiq\b",
    r"\bkhurais\b",
    r"\bjcpoa\b",
    r"\b201[0-9]\b",
    r"\b202[0-9]\b",
)


def test_golden_events_cover_pre2025_and_post_cutoff_splits() -> None:
    events = load_golden_events()
    assert len(events) >= 16, f"Expected 16-20 Golden Events (Day 13), found {len(events)}."

    dev_events = [e for e in events if e.split == "dev_pre2025"]
    test_events = [e for e in events if e.split == "test_post_cutoff"]
    assert len(dev_events) >= 10, f"Expected >= 10 pre-2025 events, found {len(dev_events)}."
    assert len(test_events) >= 8, f"Expected >= 8 post-cutoff 2025-2026 events, found {len(test_events)}."

    # Verify split dates strictly respect the 2025-01-01 post-cutoff boundary
    for ev in dev_events:
        assert ev.announcement_date < POST_CUTOFF_DATE, (
            f"dev_pre2025 event {ev.event_id} has date {ev.announcement_date} >= 2025-01-01"
        )
    for ev in test_events:
        assert ev.announcement_date >= POST_CUTOFF_DATE, (
            f"test_post_cutoff event {ev.event_id} has date {ev.announcement_date} < 2025-01-01"
        )


def test_zero_future_dated_dossier_facts_for_every_event() -> None:
    events = load_golden_events()
    for ev in events:
        dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR, cutoff_date=ev.announcement_date)
        required_actors = list(ev.affected_actors) + [
            a for a in V2_EXTRA_CHAMPION_ACTORS if a not in ev.affected_actors
        ]
        for actor_id in required_actors:
            assert actor_id in dossiers, f"Missing dossier for actor '{actor_id}' on {ev.event_id}."
            d = dossiers[actor_id]
            assert len(d.structural_snapshots) >= 1, (
                f"Actor '{actor_id}' has 0 pre-event structural snapshots before {ev.announcement_date} ({ev.event_id})."
            )
            for snap in d.structural_snapshots:
                assert snap.as_of_date < ev.announcement_date, (
                    f"Leakage: {actor_id} snapshot {snap.as_of_date} >= {ev.announcement_date} ({ev.event_id})."
                )
            for stmt in d.historical_statements:
                assert stmt.as_of_date < ev.announcement_date, (
                    f"Leakage: {actor_id} statement {stmt.as_of_date} >= {ev.announcement_date} ({ev.event_id})."
                )
            for rec in d.compliance_track_record:
                assert rec.as_of_date < ev.announcement_date, (
                    f"Leakage: {actor_id} compliance record {rec.as_of_date} >= {ev.announcement_date} ({ev.event_id})."
                )


def test_realized_champion_deltas_integrity_and_zero_agent_leakage() -> None:
    """Verify champion_realized_deltas.yaml covers all events/actors and is NEVER read by agents or rollout."""
    assert DEFAULT_REALIZED_DELTAS_YAML.exists(), f"Missing {DEFAULT_REALIZED_DELTAS_YAML}"
    deltas = load_realized_champion_deltas(DEFAULT_REALIZED_DELTAS_YAML)
    events = load_golden_events()

    for ev in events:
        assert ev.event_id in deltas, f"Missing realized champion deltas for {ev.event_id}."
        ev_map = deltas[ev.event_id]
        expected_actors = set(ev.affected_actors) | set(V2_EXTRA_CHAMPION_ACTORS)
        for actor_id in expected_actors:
            assert actor_id in ev_map, f"Missing realized delta for {ev.event_id}/{actor_id}."
            val = float(ev_map[actor_id])
            assert math.isfinite(val) and -1.0 <= val <= 1.0

    # Mechanical anti-leakage guard: simulation & agent code must never reference post-event realized deltas
    src_root = Path(__file__).resolve().parents[1] / "src"
    for rel in ("agents/champions.py", "agents/traders.py", "simulation/rollout.py", "engine/market_engine.py"):
        code = (src_root / rel).read_text(encoding="utf-8")
        assert "champion_realized_deltas" not in code, f"Leakage: {rel} references post-event realized deltas!"
        assert "load_realized_champion_deltas" not in code, f"Leakage: {rel} imports realized deltas loader!"


def test_anonymized_descriptions_contain_no_leaked_entities_or_years() -> None:
    events = load_golden_events()
    for ev in events:
        anon_lower = ev.anonymized_description.lower()
        for pattern in BANNED_ANONYMIZED_TOKENS:
            assert re.search(pattern, anon_lower) is None, (
                f"Anonymization leak in {ev.event_id}: matched pattern {pattern!r} in {ev.anonymized_description!r}"
            )


def test_complete_eight_week_ground_truth_in_panel_for_every_event() -> None:
    assert DEFAULT_PANEL_PARQUET.exists(), f"Panel not found at {DEFAULT_PANEL_PARQUET}"
    panel = pd.read_parquet(DEFAULT_PANEL_PARQUET).sort_values("week_date").reset_index(drop=True)
    events = load_golden_events()

    core_cols = [
        "wti_price",
        "ulsd_price",
        "crack_spread",
        "distillate_inv_z",
        "refinery_util",
        "realized_vol",
        "cot_producer_net",
        "cot_swap_dealer_net",
        "cot_managed_money_net",
    ]

    for ev in events:
        pre = panel[panel["week_date"] <= pd.Timestamp(ev.announcement_date)]
        assert not pre.empty, f"No pre-event panel row for {ev.event_id} ({ev.announcement_date})."
        start_idx = int(pre.index[-1])
        window = panel.iloc[start_idx : start_idx + 9]
        assert len(window) == 9, (
            f"Incomplete t=0..8 ground truth for {ev.event_id} ({ev.announcement_date}): only {len(window)} rows."
        )
        diffs = window["week_date"].diff().dropna()
        assert (diffs == pd.Timedelta(days=7)).all(), f"Date gap inside t=0..8 ground truth for {ev.event_id}."
        assert window[core_cols].notna().all().all(), f"NaN in ground truth core columns for {ev.event_id}."

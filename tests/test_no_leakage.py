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
import re

import pandas as pd

from src.agents.champions import DEFAULT_DOSSIERS_DIR, load_champion_dossiers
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
    r"\b202[0-9]\b",
)


def test_golden_events_cover_pre2025_and_post_cutoff_splits() -> None:
    events = load_golden_events()
    assert len(events) >= 8, f"Expected 8-10 Golden Events, found {len(events)}."

    dev_events = [e for e in events if e.split == "dev_pre2025"]
    test_events = [e for e in events if e.split == "test_post_cutoff"]
    assert len(dev_events) >= 4, f"Expected >= 4 pre-2025 events, found {len(dev_events)}."
    assert len(test_events) >= 4, f"Expected >= 4 post-cutoff 2025-2026 events, found {len(test_events)}."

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
        for actor_id in ev.affected_actors:
            assert actor_id in dossiers, f"Missing dossier for affected actor '{actor_id}' on {ev.event_id}."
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

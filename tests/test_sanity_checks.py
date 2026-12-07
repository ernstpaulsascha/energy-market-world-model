"""Automated tests for all 4 Day 4 Lucas-critique behavioral sanity checks."""

import json
from pathlib import Path

from src.eval.sanity_checks import run_all_sanity_checks, write_sanity_report
from src.llm.client import LLMClient


def test_all_four_lucas_critique_sanity_checks_pass_mock(tmp_path: Path) -> None:
    cache_path = tmp_path / "sanity_mock.sqlite"
    with LLMClient.from_config(backend="mock", cache_path=cache_path) as client:
        report = run_all_sanity_checks(client, horizon_weeks=4, seed=42)

    assert len(report.checks) == 4
    check_map = {c.name: c for c in report.checks}
    assert set(check_map.keys()) == {
        "monotonicity",
        "inventory_tightness",
        "policy_framing",
        "var_cascade",
    }
    for name, outcome in check_map.items():
        assert outcome.passed, f"Sanity check '{name}' failed: {outcome.summary} | {outcome.metrics}"
    assert report.all_passed

    # Verify automated JSON + Markdown report generation
    json_path, md_path = write_sanity_report(report, out_dir=tmp_path)
    assert json_path.exists() and md_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["all_passed"] is True
    assert "PASS" in md_path.read_text(encoding="utf-8")

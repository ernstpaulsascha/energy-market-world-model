"""End-to-end tests for the Chat-to-Simulation Copilot backend (parser, REST, SSE streaming, branching)."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from src.web.parser import parse_scenario_heuristic
from src.web.server import CopilotHTTPHandler


class _FakeSocket:
    """In-memory socket for testing CopilotHTTPHandler without binding TCP ports."""

    def __init__(self, request_bytes: bytes) -> None:
        self._rfile = io.BytesIO(request_bytes)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *_args: Any, **_kwargs: Any) -> io.BytesIO:
        if "r" in mode:
            return self._rfile
        return self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


class _DummyServer:
    server_name = "127.0.0.1"
    server_port = 8080


def _dispatch_http(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, str], str]:
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1:8080"]
    if body is not None:
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(payload)}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + payload

    sock = _FakeSocket(raw_req)
    CopilotHTTPHandler(sock, ("127.0.0.1", 12345), _DummyServer())
    raw_resp = sock._wfile.getvalue().decode("utf-8")

    head_raw, _, body_text = raw_resp.partition("\r\n\r\n")
    head_lines = head_raw.split("\r\n")
    status_code = int(head_lines[0].split()[1])
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, body_text


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_parser_unwind_crowded_longs() -> None:
    parsed = parse_scenario_heuristic(
        "What happens to diesel cracks if OPEC+ permanently unwinds 2.0 mb/d while Managed Money is crowded long?"
    )
    assert parsed.initial_supply_shock_mbd == pytest.approx(2.0)
    assert parsed.framing == "permanent"
    assert parsed.crowding_override == "crowded"
    assert parsed.inventory_override == "live"
    assert parsed.affected_actors[0] == "saudi_arabia"
    assert "OPEC+" not in parsed.anonymized_description


def test_parser_disruption_tight_stocks() -> None:
    parsed = parse_scenario_heuristic(
        "Strait of Hormuz disruption cuts 2.5 mb/d for 4 weeks amid tight inventories."
    )
    assert parsed.initial_supply_shock_mbd == pytest.approx(-2.5)
    assert parsed.framing == "temporary"
    assert parsed.duration_weeks == 4
    assert parsed.inventory_override == "tight"
    assert "Hormuz" not in parsed.anonymized_description


def test_parser_kbd_spr_release() -> None:
    parsed = parse_scenario_heuristic(
        "US coordinates a temporary 500 kb/d SPR release for 6 weeks."
    )
    assert parsed.initial_supply_shock_mbd == pytest.approx(0.5)
    assert parsed.framing == "temporary"
    assert parsed.duration_weeks == 6
    assert parsed.affected_actors[0] == "us_producers_spr"


def test_copilot_bootstrap_parse_stream_and_branch() -> None:
    # 1. Static assets served
    status, headers, html = _dispatch_http("GET", "/")
    assert status == 200
    assert "text/html" in headers["content-type"]
    assert "Energy World Model" in html

    status_js, _, js_text = _dispatch_http("GET", "/static/app.js")
    assert status_js == 200
    assert "runSimulationStream" in js_text

    # 2. Bootstrap returns live state, golden events, 6 champions, 6 personas
    status, _, boot_raw = _dispatch_http("GET", "/api/bootstrap")
    assert status == 200
    boot = json.loads(boot_raw)
    assert boot["live_market"]["state"]["wti_price"] > 0
    assert len(boot["golden_events"]) >= 9
    assert len(boot["champions"]) == 6
    assert len(boot["personas"]) == 6
    assert len(boot["models_info"]["models"]) >= 3

    # 3. Parse natural-language prompt
    status, _, raw_parse = _dispatch_http(
        "POST",
        "/api/parse",
        {
            "prompt": "OPEC+ permanently unwinds 2.0 mb/d while Managed Money is crowded long",
            "horizon_weeks": 4,
            "model_alias": "mock-third",
            "use_llm": False,
        },
    )
    assert status == 200
    scenario = json.loads(raw_parse)["scenario"]
    assert scenario["initial_supply_shock_mbd"] == pytest.approx(2.0)
    assert scenario["horizon_weeks"] == 4
    assert scenario["crowding_override"] == "crowded"

    # 4. Stream baseline 4-week rollout via SSE
    status, headers, sse_text = _dispatch_http(
        "POST",
        "/api/simulate/stream",
        {
            "scenario": scenario,
            "model_alias": "mock-third",
            "mode": "named",
            "seed": 42,
        },
    )
    assert status == 200
    assert "text/event-stream" in headers["content-type"]
    events = _parse_sse_stream(sse_text)
    names = [n for n, _ in events]
    assert names[0] == "init"
    assert names[-1] == "done"
    week_events = [d for n, d in events if n == "week"]
    assert len(week_events) == 4
    # Layer 2A should trigger at week 0 (display_week == 1) with 6 v2 champions
    assert len(week_events[0]["champion_actions"]) == 6
    assert len(week_events[0]["trader_actions"]) == 6
    assert "actual_supply_delta_mbd" in week_events[0]["champion_actions"][0]
    assert abs(week_events[0]["diagnostics"]["conservation_residual_kbbl"]) < 1e-6

    init_payload = events[0][1]

    # 5. Fork counterfactual branch from Week 2 (exact state & trader book handoff)
    wk2 = week_events[1]
    branch_scenario = parse_scenario_heuristic(
        "US releases 1.0 mb/d from the SPR temporarily for 2 weeks",
        horizon_weeks=2,
    ).model_dump(mode="json")

    status_b, _, sse_branch = _dispatch_http(
        "POST",
        "/api/simulate/stream",
        {
            "scenario": branch_scenario,
            "model_alias": "mock-third",
            "mode": "named",
            "seed": 42,
            "branch_from": {
                "week_idx": 2,
                "state": wk2["state_next"],
                "stocks_kbbl": wk2["diagnostics"]["next_stocks_kbbl"],
                "trader_positions": wk2["trader_positions_next"],
                "cot_total_oi": init_payload["initial_cot_total_oi"],
                "parent_run_id": init_payload["run_id"],
            },
        },
    )
    assert status_b == 200
    b_events = _parse_sse_stream(sse_branch)
    b_init = b_events[0][1]
    b_weeks = [d for n, d in b_events if n == "week"]
    assert b_init["is_branch"] is True
    assert b_init["branch_start_week"] == 2
    assert b_init["initial_state"]["wti_price"] == pytest.approx(wk2["state_next"]["wti_price"])
    assert len(b_weeks) == 2
    assert b_weeks[0]["display_week"] == 3
    assert b_weeks[1]["display_week"] == 4


def test_golden_event_includes_realized_overlay() -> None:
    status, _, boot_raw = _dispatch_http("GET", "/api/bootstrap")
    assert status == 200
    boot = json.loads(boot_raw)
    ev = next(e for e in boot["golden_events"] if e["event_id"] == "2023_02_eu_ru_diesel_ban")
    scenario = {
        "title": ev["event_id"],
        "named_description": ev["named_description"],
        "anonymized_description": ev["anonymized_description"],
        "initial_supply_shock_mbd": ev["initial_supply_shock_mbd"],
        "framing": ev["framing"],
        "duration_weeks": ev["duration_weeks"],
        "horizon_weeks": 4,
        "affected_actors": ev["affected_actors"],
        "inventory_override": "live",
        "crowding_override": "live",
        "golden_event_id": ev["event_id"],
        "announcement_date": ev["announcement_date"],
        "parser_source": "golden_event",
        "rationale": "Golden event test",
    }
    status, _, sse_text = _dispatch_http(
        "POST",
        "/api/simulate/stream",
        {"scenario": scenario, "model_alias": "mock-third", "mode": "named", "seed": 42},
    )
    assert status == 200
    events = _parse_sse_stream(sse_text)
    init_data = events[0][1]
    assert len(init_data["realized_trajectory"]) == 5  # t=0..4

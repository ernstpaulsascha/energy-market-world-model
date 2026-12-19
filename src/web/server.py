"""Zero-dependency HTTP + Server-Sent Events (SSE) backend for the Chat-to-Simulation Copilot.

Wires the interactive frontend directly to the real v2 Energy Market World Model:
  - Layer 2A: 6 National Champions (Say-Do Gap, pre-event dossiers)
  - Layer 2B: 6 CFTC COT Trader Personas (4-week memory, PnL, VaR stops)
  - Layer 1:  Explicit Market Engine v2 (seasonality, log-crack ECM, physical bounds)
  - Layer 3:  Precomputed UCB fragility regimes (reports/v2/ucb_exploration_v2.json)

Run:
  uv run python -m src.web.server --port 8080
"""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import date, datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import yaml

from src.agents.champions import (
    DEFAULT_DOSSIERS_DIR,
    latest_spare_capacity_mbd,
    load_champion_dossiers,
)
from src.agents.traders import (
    DEFAULT_TRADERS_V2_YAML,
    infer_initial_trader_positions,
    load_trader_personas,
)
from src.engine.market_engine import (
    DEFAULT_ENGINE_V2_YAML,
    EngineParams,
    ExplicitMarketEngine,
)
from src.llm.client import DEFAULT_MODELS_YAML, LLMClient
from src.schemas import COTNetPositions, MarketState, RolloutMode
from src.simulation.rollout import (
    DEFAULT_EVENTS_YAML,
    DEFAULT_PANEL_PARQUET,
    load_golden_events,
    load_initial_macro_context_from_panel,
    load_initial_state_from_panel,
    run_rollout,
)
from src.web.parser import ALL_CHAMPION_ACTORS, ParsedScenario, parse_scenario_prompt

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_UCB_V2_JSON = PROJECT_ROOT / "reports" / "v2" / "ucb_exploration_v2.json"

_PANEL_DF_CACHE: pd.DataFrame | None = None


def _get_panel_df() -> pd.DataFrame:
    global _PANEL_DF_CACHE
    if _PANEL_DF_CACHE is None:
        df = pd.read_parquet(DEFAULT_PANEL_PARQUET)
        df = df.sort_values("week_date").reset_index(drop=True)
        _PANEL_DF_CACHE = df
    return _PANEL_DF_CACHE


def _check_ollama_live_models(timeout: float = 0.6) -> tuple[bool, list[str]]:
    """Probe local Ollama /api/tags quickly so the UI knows which live models are ready."""
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    tags_url = base_url[:-3] + "/api/tags" if base_url.endswith("/v1") else base_url + "/api/tags"
    req = urllib.request.Request(tags_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            names = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
            return True, names
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return False, []


def _list_configured_models() -> dict[str, Any]:
    raw = yaml.safe_load(DEFAULT_MODELS_YAML.read_text(encoding="utf-8")) or {}
    models_map = raw.get("models", {})
    ollama_up, pulled_names = _check_ollama_live_models()
    pulled_set = set(pulled_names)

    preferred_order = [
        "qwen2.5-7b-v2",
        "llama3.1-8b-v2",
        "gemma2-9b-v2",
        "mistral-7b-v2",
        "qwen2.5-14b-5090",
        "qwen2.5-32b-5090",
        "mock-third",
        "mock",
    ]
    ordered_keys = [k for k in preferred_order if k in models_map] + [
        k for k in models_map.keys() if k not in preferred_order
    ]

    entries = []
    for alias in ordered_keys:
        cfg = models_map[alias]
        provider = cfg.get("provider", "ollama")
        model_id = cfg.get("model", alias)
        is_mock = provider == "mock"
        is_ready = is_mock or (provider == "ollama" and ollama_up and (model_id in pulled_set or f"{model_id}:latest" in pulled_set))
        entries.append(
            {
                "alias": alias,
                "provider": provider,
                "model": model_id,
                "prompt_style": cfg.get("prompt_style", "v1"),
                "max_workers": cfg.get("max_workers", 1),
                "ready": is_ready,
            }
        )

    # Recommend the first ready v2 Ollama model if live, else mock-third (v2 prompt style)
    recommended = "mock-third"
    for item in entries:
        if item["provider"] == "ollama" and item["prompt_style"] == "v2" and item["ready"]:
            recommended = item["alias"]
            break

    return {
        "ollama_online": ollama_up,
        "ollama_pulled_models": pulled_names,
        "recommended_model": recommended,
        "models": entries,
    }


def _get_latest_live_state() -> dict[str, Any]:
    df = _get_panel_df()
    row = df.iloc[-1]
    week_dt = pd.Timestamp(row["week_date"]).date()
    state = MarketState(
        week_date=week_dt,
        wti_price=round(float(row["wti_price"]), 4),
        ulsd_price=round(float(row["ulsd_price"]), 4),
        crack_spread=round(float(row["crack_spread"]), 4),
        distillate_inv_z=round(float(row["distillate_inv_z"]), 4),
        refinery_util=round(float(row["refinery_util"]), 3),
        realized_vol=round(float(row["realized_vol"]), 5),
        cot_net_by_group=COTNetPositions(
            producer=round(float(row["cot_producer_net"]), 1),
            swap_dealer=round(float(row["cot_swap_dealer_net"]), 1),
            managed_money=round(float(row["cot_managed_money_net"]), 1),
        ),
    )
    macro_ctx = load_initial_macro_context_from_panel(week_dt)
    return {
        "state": state.model_dump(mode="json"),
        "stocks_kbbl": round(float(row["distillate_stocks"]), 1),
        "cot_total_oi": round(float(row["cot_total_oi"]), 1),
        "macro_context": macro_ctx,
    }


def _get_realized_trajectory(announcement_date: date, horizon_weeks: int) -> list[dict[str, Any]]:
    """Return actual historical weekly states starting at pre-event t=0 up to t=horizon."""
    df = _get_panel_df()
    ts = pd.Timestamp(announcement_date)
    pre_idx = df.index[df["week_date"] <= ts]
    if len(pre_idx) == 0:
        return []
    start_i = int(pre_idx[-1])
    end_i = min(len(df), start_i + horizon_weeks + 1)
    rows = df.iloc[start_i:end_i]
    out = []
    for offset, (_, r) in enumerate(rows.iterrows()):
        out.append(
            {
                "week_idx": offset,
                "week_date": str(pd.Timestamp(r["week_date"]).date()),
                "wti_price": round(float(r["wti_price"]), 3),
                "ulsd_price": round(float(r["ulsd_price"]), 3),
                "crack_spread": round(float(r["crack_spread"]), 3),
                "distillate_inv_z": round(float(r["distillate_inv_z"]), 3),
                "realized_vol": round(float(r["realized_vol"]), 4),
            }
        )
    return out


def detect_say_do_callouts(champion_actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify notable Say-Do divergences or high-intensity rerouting from Layer 2A actions."""
    callouts: list[dict[str, Any]] = []
    for act in champion_actions:
        actor = act["actor"]
        stance = act["public_stance"]
        delta_pct = float(act["actual_supply_delta_pct_spare"])
        delta_mbd = float(act.get("actual_supply_delta_mbd", 0.0))
        redirect = act.get("export_redirect_intent", "low")

        if stance in ("cut", "retaliate") and delta_pct >= -0.05:
            callouts.append(
                {
                    "type": "say_do_gap",
                    "severity": "warn",
                    "actor": actor,
                    "title": f"Say–Do Gap: {actor} talks hawkish ('{stance}') without cutting",
                    "detail": f"Publicly signaled '{stance}', but actual physical delta is {delta_pct:+.2f} ({delta_mbd:+.2f} mb/d).",
                }
            )
        elif stance == "hold_quota" and abs(delta_pct) >= 0.15:
            verb = "stealth expansion" if delta_pct > 0 else "stealth cut"
            callouts.append(
                {
                    "type": "say_do_gap",
                    "severity": "warn",
                    "actor": actor,
                    "title": f"Say–Do Gap: {actor} signals 'hold_quota' while executing {verb}",
                    "detail": f"Physical supply adjusted by {delta_pct:+.2f} of spare capacity ({delta_mbd:+.2f} mb/d).",
                }
            )
        elif stance in ("expand", "release_spr") and delta_pct <= 0.05:
            callouts.append(
                {
                    "type": "say_do_gap",
                    "severity": "warn",
                    "actor": actor,
                    "title": f"Say–Do Gap: {actor} pledges '{stance}' with minimal physical barrels",
                    "detail": f"Actual physical adjustment is only {delta_pct:+.2f} ({delta_mbd:+.2f} mb/d).",
                }
            )

        if redirect == "high":
            callouts.append(
                {
                    "type": "rerouting",
                    "severity": "info",
                    "actor": actor,
                    "title": f"Trade-Flow Rerouting: {actor} sets high redirect intent",
                    "detail": "Displaced barrels actively rerouted to alternate buyers, dampening net embargo impact.",
                }
            )
    return callouts


def build_bootstrap_payload() -> dict[str, Any]:
    """Assemble full initial UI state: live market snapshot, golden events, models, dossiers, personas."""
    live = _get_latest_live_state()
    events = load_golden_events(DEFAULT_EVENTS_YAML)
    dossiers = load_champion_dossiers(DEFAULT_DOSSIERS_DIR)
    personas = load_trader_personas(DEFAULT_TRADERS_V2_YAML)
    model_info = _list_configured_models()

    dossier_summaries = []
    for actor_id in ALL_CHAMPION_ACTORS:
        d = dossiers.get(actor_id)
        if not d:
            continue
        snap = max(d.structural_snapshots, key=lambda s: s.as_of_date) if d.structural_snapshots else None
        dossier_summaries.append(
            {
                "actor_id": d.actor_id,
                "display_name": d.display_name,
                "spare_capacity_mbd": round(latest_spare_capacity_mbd(d), 2),
                "fiscal_breakeven_usd": snap.fiscal_breakeven_usd if snap else None,
                "export_dependency": snap.export_dependency if snap else "medium",
                "sanction_exposure": snap.sanction_exposure if snap else "low",
            }
        )

    ucb_top: list[dict[str, Any]] = []
    if DEFAULT_UCB_V2_JSON.exists():
        try:
            ucb_raw = json.loads(DEFAULT_UCB_V2_JSON.read_text(encoding="utf-8"))
            ucb_top = ucb_raw.get("top_fragility_regimes", [])[:6]
        except (json.JSONDecodeError, OSError):
            ucb_top = []

    return {
        "live_market": live,
        "models_info": model_info,
        "golden_events": [e.model_dump(mode="json") for e in events],
        "champions": dossier_summaries,
        "personas": [p.model_dump(mode="json") for p in personas],
        "ucb_top_regimes": ucb_top,
    }


def _apply_regime_overrides(
    base_state: MarketState,
    base_stocks: float,
    engine_params: EngineParams,
    *,
    inventory_override: str,
    crowding_override: str,
    personas: list[Any],
) -> tuple[MarketState, float, dict[str, float]]:
    """Apply optional stress-test regime overrides cleanly (matching ucb_search.py)."""
    state_updates: dict[str, Any] = {}
    stocks = base_stocks

    temp_engine = ExplicitMarketEngine(params=engine_params, enforce_constraints=True)

    if inventory_override == "tight":
        state_updates["distillate_inv_z"] = -1.5
        state_updates["refinery_util"] = 92.5
        stocks = temp_engine.stocks_from_z(-1.5, week_date=base_state.week_date)
    elif inventory_override == "ample":
        state_updates["distillate_inv_z"] = 1.5
        state_updates["refinery_util"] = 85.0
        stocks = temp_engine.stocks_from_z(1.5, week_date=base_state.week_date)

    init_positions: dict[str, float] | None = None
    if crowding_override == "crowded":
        state_updates["cot_net_by_group"] = COTNetPositions(
            producer=-160_000.0,
            swap_dealer=-220_000.0,
            managed_money=310_000.0,
        )
        state_updates["realized_vol"] = max(float(base_state.realized_vol), 0.58)
        init_positions = {
            "hedger_producer_1": -0.45,
            "hedger_refiner_1": -0.35,
            "swap_dealer_1": -0.40,
            "mm_trend_cta_1": 0.95,
            "mm_fundamental_1": 0.85,
            "mm_macro_1": 0.80,
        }
    elif crowding_override == "neutral":
        state_updates["cot_net_by_group"] = COTNetPositions(
            producer=-90_000.0,
            swap_dealer=-130_000.0,
            managed_money=140_000.0,
        )
        state_updates["realized_vol"] = 0.26
        init_positions = {p.persona_id: 0.0 for p in personas}

    eff_state = base_state.model_copy(update=state_updates) if state_updates else base_state
    if init_positions is None:
        init_positions = infer_initial_trader_positions(eff_state, personas=personas)
    return eff_state, stocks, init_positions


class CopilotHTTPHandler(BaseHTTPRequestHandler):
    """Serves static frontend assets, JSON API endpoints, and live SSE rollout streams."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/") or "index.html"
        static_root = STATIC_DIR.resolve()
        target = (STATIC_DIR / clean).resolve()
        if not target.is_relative_to(static_root) or not target.is_file():
            self._send_json({"error": f"Not found: {rel_path}"}, status=HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(target))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
            content_type = f"{content_type}; charset=utf-8"
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json({"status": "ok", "timestamp_utc": datetime.now(timezone.utc).isoformat()})
            return

        if path == "/api/bootstrap":
            try:
                self._send_json(build_bootstrap_payload())
            except Exception as exc:
                logger.exception("Bootstrap failed")
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/ucb":
            if DEFAULT_UCB_V2_JSON.exists():
                data = json.loads(DEFAULT_UCB_V2_JSON.read_text(encoding="utf-8"))
                self._send_json(data)
            else:
                self._send_json({"error": "UCB v2 report not found."}, status=HTTPStatus.NOT_FOUND)
            return

        if path == "/" or path.startswith("/static/"):
            rel = "index.html" if path == "/" else path[len("/static/") :]
            self._serve_static(rel)
            return

        self._send_json({"error": f"Unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/parse":
            self._handle_parse()
            return

        if path == "/api/simulate/stream":
            self._handle_simulate_stream()
            return

        self._send_json({"error": f"Unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)

    def _handle_parse(self) -> None:
        try:
            body = self._read_json_body()
            prompt = str(body.get("prompt", "")).strip()
            horizon_weeks = int(body.get("horizon_weeks", 8))
            model_alias = body.get("model_alias")
            use_llm = bool(body.get("use_llm", False))

            if not prompt:
                self._send_json({"error": "Prompt cannot be empty."}, status=HTTPStatus.BAD_REQUEST)
                return

            if use_llm and model_alias and not str(model_alias).startswith("mock"):
                try:
                    with LLMClient.from_config(model_alias=str(model_alias)) as client:
                        parsed_scenario = parse_scenario_prompt(
                            prompt, llm_client=client, horizon_weeks=horizon_weeks
                        )
                except Exception as exc:
                    logger.warning("Could not init LLM parser for %s (%s); using heuristic.", model_alias, exc)
                    parsed_scenario = parse_scenario_prompt(prompt, llm_client=None, horizon_weeks=horizon_weeks)
            else:
                parsed_scenario = parse_scenario_prompt(prompt, llm_client=None, horizon_weeks=horizon_weeks)

            self._send_json({"scenario": parsed_scenario.model_dump(mode="json")})
        except Exception as exc:
            logger.exception("Parse failed")
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def _send_sse(self, event_name: str, data: dict[str, Any]) -> None:
        msg = f"event: {event_name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(msg)
        self.wfile.flush()

    def _handle_simulate_stream(self) -> None:
        try:
            body = self._read_json_body()
            scenario_raw = body.get("scenario", {})
            scenario = ParsedScenario.model_validate(scenario_raw)
        except Exception as exc:
            self._send_json({"error": f"Invalid simulation payload: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        model_alias = str(body.get("model_alias") or "mock-third")
        mode: RolloutMode = "anonymized" if body.get("mode") == "anonymized" else "named"
        seed = int(body.get("seed", 42))
        use_dossiers = bool(body.get("use_dossiers", True))
        enforce_constraints = bool(body.get("enforce_constraints", True))
        from_cache = bool(body.get("from_cache", False))
        branch_from = body.get("branch_from")  # Optional dict for counterfactual branching

        # Switch to SSE response headers
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        run_id = f"run_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()

        try:
            engine_params = (
                EngineParams.from_yaml(DEFAULT_ENGINE_V2_YAML)
                if DEFAULT_ENGINE_V2_YAML.exists()
                else EngineParams()
            )
            personas = load_trader_personas(DEFAULT_TRADERS_V2_YAML)
            live_snapshot = _get_latest_live_state()
            latest_date = date.fromisoformat(live_snapshot["state"]["week_date"])

            is_branch = isinstance(branch_from, dict) and "state" in branch_from
            branch_start_week = int(branch_from.get("week_idx", 0)) if is_branch else 0
            realized_traj: list[dict[str, Any]] = []

            if is_branch:
                init_state = MarketState.model_validate(branch_from["state"])
                init_stocks = float(branch_from["stocks_kbbl"])
                init_oi = float(branch_from.get("cot_total_oi") or live_snapshot["cot_total_oi"])
                init_positions = {
                    str(k): float(v) for k, v in (branch_from.get("trader_positions") or {}).items()
                }
                macro_ctx = live_snapshot["macro_context"]
                ref_date = init_state.week_date
                horizon_weeks = max(1, int(scenario.horizon_weeks))
            else:
                if scenario.golden_event_id and scenario.announcement_date is not None:
                    ref_date = scenario.announcement_date
                    base_state, base_stocks, init_oi = load_initial_state_from_panel(ref_date)
                    macro_ctx = load_initial_macro_context_from_panel(ref_date)
                    if scenario.inventory_override == "live" and scenario.crowding_override == "live":
                        realized_traj = _get_realized_trajectory(ref_date, scenario.horizon_weeks)
                else:
                    ref_date = latest_date
                    base_state = MarketState.model_validate(live_snapshot["state"])
                    base_stocks = float(live_snapshot["stocks_kbbl"])
                    init_oi = float(live_snapshot["cot_total_oi"])
                    macro_ctx = live_snapshot["macro_context"]

                init_state, init_stocks, init_positions = _apply_regime_overrides(
                    base_state,
                    base_stocks,
                    engine_params,
                    inventory_override=scenario.inventory_override,
                    crowding_override=scenario.crowding_override,
                    personas=personas,
                )
                horizon_weeks = int(scenario.horizon_weeks)

            event_id = scenario.golden_event_id or f"custom_{run_id}"
            event = scenario.to_policy_event(event_id=event_id, reference_date=ref_date)

            # Emit init event immediately before invoking LLMs
            self._send_sse(
                "init",
                {
                    "run_id": run_id,
                    "is_branch": is_branch,
                    "branch_start_week": branch_start_week,
                    "parent_run_id": branch_from.get("parent_run_id") if is_branch else None,
                    "model_alias": model_alias,
                    "mode": mode,
                    "seed": seed,
                    "horizon_weeks": horizon_weeks,
                    "scenario": scenario.model_dump(mode="json"),
                    "event": event.model_dump(mode="json"),
                    "initial_state": init_state.model_dump(mode="json"),
                    "initial_stocks_kbbl": round(init_stocks, 1),
                    "initial_cot_total_oi": round(init_oi, 1),
                    "initial_trader_positions": {k: round(v, 4) for k, v in init_positions.items()},
                    "realized_trajectory": realized_traj,
                },
            )

            # Track summary accumulators across weeks
            peak_wti_pct = 0.0
            peak_crack_chg = 0.0
            total_forced_mm_contracts = 0.0
            var_cascade_weeks: list[int] = []
            all_say_do_callouts: list[dict[str, Any]] = []
            wti_0 = init_state.wti_price
            crack_0 = init_state.crack_spread

            def _on_step(rec: dict[str, Any]) -> None:
                nonlocal peak_wti_pct, peak_crack_chg, total_forced_mm_contracts
                global_week = branch_start_week + int(rec["week_idx"]) + 1
                st_next = rec["state_next"]
                diag = rec["diagnostics"]

                wti_pct = (st_next["wti_price"] / wti_0 - 1.0) * 100.0
                crack_chg = st_next["crack_spread"] - crack_0
                if abs(wti_pct) > abs(peak_wti_pct):
                    peak_wti_pct = wti_pct
                if abs(crack_chg) > abs(peak_crack_chg):
                    peak_crack_chg = crack_chg

                forced_mm = float(diag.get("forced_liquidation_by_group", {}).get("managed_money", 0.0))
                clipped = diag.get("var_clipped_personas", [])
                callouts: list[dict[str, Any]] = []

                if abs(forced_mm) > 1.0 or clipped:
                    total_forced_mm_contracts += abs(forced_mm)
                    var_cascade_weeks.append(global_week)
                    callouts.append(
                        {
                            "type": "var_cascade",
                            "severity": "danger",
                            "title": f"VaR Stop-Out Triggered (Week {global_week})",
                            "detail": (
                                f"Forced liquidation on {', '.join(clipped)} "
                                f"(Managed Money forced flow: {forced_mm:+,.0f} contracts at Vol={st_next['realized_vol']:.2f})."
                            ),
                        }
                    )

                champ_callouts = detect_say_do_callouts(rec.get("champion_actions", []))
                for c in champ_callouts:
                    c["week"] = global_week
                    all_say_do_callouts.append(c)
                callouts.extend(champ_callouts)

                rec_out = dict(rec)
                rec_out["run_id"] = run_id
                rec_out["display_week"] = global_week
                rec_out["callouts"] = callouts
                self._send_sse("week", rec_out)

            backend_override = "mock" if model_alias.startswith("mock") else None
            with LLMClient.from_config(
                model_alias=model_alias,
                config_path=DEFAULT_MODELS_YAML,
                backend=backend_override,
                cache_only=from_cache,
            ) as client:
                result = run_rollout(
                    event,
                    init_state,
                    client,
                    mode=mode,
                    horizon_weeks=horizon_weeks,
                    seed=seed,
                    engine_params=engine_params,
                    traders_yaml=DEFAULT_TRADERS_V2_YAML,
                    use_dossiers=use_dossiers,
                    enforce_constraints=enforce_constraints,
                    initial_stocks_kbbl=init_stocks,
                    initial_cot_total_oi=init_oi,
                    initial_trader_positions=init_positions,
                    macro_context=macro_ctx,
                    expand_v2_champions=True,
                    on_step=_on_step,
                )
                elapsed_s = round(time.perf_counter() - t0, 2)
                end_state = result.weekly_states[-1]
                end_wti_pct = (end_state.wti_price / wti_0 - 1.0) * 100.0
                end_crack_chg = end_state.crack_spread - crack_0

                self._send_sse(
                    "done",
                    {
                        "run_id": run_id,
                        "is_branch": is_branch,
                        "branch_start_week": branch_start_week,
                        "model_name": result.model_name,
                        "elapsed_seconds": elapsed_s,
                        "summary": {
                            "start_wti": round(wti_0, 2),
                            "end_wti": round(end_state.wti_price, 2),
                            "end_wti_pct": round(end_wti_pct, 2),
                            "peak_wti_pct": round(peak_wti_pct, 2),
                            "start_crack": round(crack_0, 2),
                            "end_crack": round(end_state.crack_spread, 2),
                            "end_crack_chg": round(end_crack_chg, 2),
                            "peak_crack_chg": round(peak_crack_chg, 2),
                            "end_inv_z": round(end_state.distillate_inv_z, 2),
                            "end_vol": round(end_state.realized_vol, 3),
                            "var_cascade_weeks": var_cascade_weeks,
                            "total_forced_mm_contracts": round(total_forced_mm_contracts, 0),
                            "say_do_callout_count": len(all_say_do_callouts),
                            "api_calls": client.stats.api_calls,
                            "cache_hits": client.stats.cache_hits,
                        },
                    },
                )
        except Exception as exc:
            logger.exception("Streaming rollout failed")
            err_msg = str(exc)
            if "Connection" in err_msg or "refused" in err_msg.lower():
                err_msg = (
                    f"Could not connect to LLM backend for '{model_alias}'. "
                    "Make sure Ollama is running (`OLLAMA_NUM_PARALLEL=3 ollama serve`) and the model is pulled, "
                    "or switch to `mock-third` for instant offline simulation."
                )
            try:
                self._send_sse("error", {"run_id": run_id, "message": err_msg})
            except Exception:
                pass


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Create the multi-threaded HTTP/SSE server."""
    return ThreadingHTTPServer((host, port), CopilotHTTPHandler)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Run the Energy Market World Model Copilot Server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()

    # Warm the parquet panel cache before accepting traffic
    _get_panel_df()
    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print("\n  Energy Market World Model — Chat-to-Simulation Copilot")
    print(f"  Running at: {url}")
    print("  Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Copilot server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

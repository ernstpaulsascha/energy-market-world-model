# Energy Market World Model (v1)

An action-conditioned **World Model for Energy Markets** that simulates how geopolitical and energy policy shocks propagate across **WTI Crude Oil** and **NY Harbor ULSD (Diesel / Crack Spread)** over multi-week horizons.

Rather than treating oil markets as a black-box time series, the model couples **grounded LLM strategic agents** (national energy champions and futures trader archetypes) with an **explicit, calibrated physical & financial market engine**, evaluated under strict anti-leakage and anti-memorization protocols.

---

## Project Goal

Classical econometric models (`ARX/GARCH`) fail under structural policy shifts (Lucas critique), while naive single-prompt LLMs suffer from memorization, lack of physical conservation constraints, and poor numerical calibration.

This project builds and benchmarks a **multi-layer agentic world model** that:
1. **Captures strategic "Say–Do" gaps** among major state/energy actors (Saudi Arabia/OPEC+, Russia, US Producers/SPR, China SOEs).
2. **Models heterogeneous trader positioning** across real CFTC Disaggregated Commitments of Traders (COT) groups (Producers/Refiners, Swap Dealers, Managed Money).
3. **Enforces physical & risk constraints** (distillate inventory balance, refinery utilization bounds, and VaR volatility-stop deleveraging).
4. **Proves genuine generalization without memorization** using:
   - **Pre-2025 Named vs. Anonymized** event pairs (masked entities/dates, indexed prices).
   - **Strictly post-cutoff 2025–2026** events with zero future-dated facts.
5. **Quantifies uncertainty & discovers fragility regimes** via multi-seed statistical variance, cross-model epistemic disagreement (`Qwen2.5-7B` vs. `Llama-3.1-8B`), and Layer 3 UCB counterfactual search.

---

## Architecture Overview

Each 8-week simulation rollout runs a coupled weekly loop (`PolicyEvent → Layer 2A → Layer 2B → Layer 1 → Metrics`):

```text
                       PolicyEvent (t = 0)
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 2A: National Champions (src/agents/champions.py)      │
│  4 actors: Saudi/OPEC+, Russia, US/SPR, China SOEs           │
│  • Triggered at t=0, t=4, or >10% cumulative WTI move        │
│  • Grounded in time-stamped dossiers (as_of_date < event)    │
│  • Outputs Public Stance ("Say") vs. Actual Supply ("Do")    │
└───────────────────────────────┬──────────────────────────────┘
                                │ Net physical supply shock (mb/d)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 2B: CFTC COT Traders (src/agents/traders.py)          │
│  6 personas across Producer/Refiner, Swap Dealer,            │
│  and Managed Money (Trend/CTA, Fundamental, Macro)           │
│  • Weekly decisions with 4-week rolling memory & reflection  │
│  • Aggregated into simulated COT group order flows           │
└───────────────────────────────┬──────────────────────────────┘
                                │ Desired group flows (Δq_t)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 1: Explicit Market Engine (src/engine/)               │
│  • Distillate inventory balance & refinery utilization caps  │
│  • VaR volatility stops (forced liquidation on vol spikes)   │
│  • Calibrated (~6-param) WTI return, ULSD crack & EWMA vol   │
└───────────────────────────────┬──────────────────────────────┘
                                │ Next weekly MarketState (s_{t+1})
                                ▼
            Evaluation, Baselines & Layer 3 UCB Search
```

### Key Components
- **`src/schemas.py` (Frozen Contracts):** Strict Pydantic v2 models (`MarketState`, `PolicyEvent`, `ChampionAction`, `TraderAction`, `RolloutResult`, `ChampionDossier`, `TraderPersonaConfig`) shared by every layer.
- **`src/llm/`:** Local Ollama (OpenAI-compatible) client (`num_ctx: 2048`, `max_tokens: 250`) with automatic 2-try Pydantic JSON repair, a deterministic `--backend mock` mode for `<2s` offline tests, and a WAL-mode SQLite disk cache (`data/cache/llm_cache.sqlite`) for exact `--from-cache` replay.
- **`src/engine/`:** Explicit Layer 1 market engine with exact weekly US distillate mass conservation, hard refinery/storage bounds, nonlinear storage-tightness amplification, 99% VaR forced-liquidation stops, and Ridge calibration (`2010–2021`, standalone OOS validated on `2022–2024`: **72.9%** 1-week WTI directional accuracy, `$5.83/bbl` 8-week WTI RMSE, zero explosions).
- **`src/agents/` & `src/simulation/`:** Grounded Layer 2A National Champions (fiscal breakeven gap, peer public stances, `export_redirect_intent` supply mitigation, anonymized index-100 framing), Layer 2B 6-persona CFTC COT Traders (4-week rolling state/action/PnL memory, VaR stop feedback, anti-variance-collapse desk cues), and the coupled 8-week rollout loop with `--no-dossiers` / `--no-constraints` ablation switches and live JSONL trace logging.
- **`scripts/`:** Reproducible EIA + CFTC data downloaders and a zero-lookahead weekly panel builder (`data/processed/weekly_panel.parquet`, `860` weekly rows `2010-06-11` → `2026-11-27`).
- **`src/eval/`:** 4 automated Lucas-critique behavioral sanity checks (`sanity_checks.py` — monotonicity, inventory tightness, policy framing, VaR cascade) + evaluation metrics (`metrics.py`, upcoming).
- **`src/baselines/` & `src/exploration/`:** `ARX/GARCH` & `Direct LLM` baselines and Layer 3 UCB counterfactual search (upcoming).

---

## Current Build Status

| Stage | Status | Highlights |
| :--- | :---: | :--- |
| **Day 1:** Repo, EIA+CFTC Panel (`2010–2026`), Frozen Schemas, Ollama+SQLite Cache | Done | `860` zero-lookahead weekly rows; `qwen2.5:7b` verified locally |
| **Day 2:** Layer 1 Engine, Ridge Calibration (`2010–2021`), `--backend mock` Loop | Done | `72.9%` 2022–2024 OOS WTI dir acc; `<2s` mock rollout |
| **Day 3:** Grounded Layer 2A Champions & Layer 2B COT Traders | Done | Both 2023 diesel bans ran cleanly on local `qwen2.5:7b` (0 schema failures) |
| **Day 4:** Sharpened Trader Cues, Pre-2025 Adapter Tuning, 4 Sanity Checks | Done | Dev RMSE `-46%` WTI / `-51%` Crack; 4/4 sanity checks passing; **32/32 tests green** |
| **Day 5:** Full 8–10 Golden Events, `ARX/GARCH` + `Direct LLM`, `metrics.py`, Leakage Audit | Next | Ready for teammate Drop-In Tasks A, B, C |
| **Day 6–7:** `llama3.1:8b` Epistemic Uncertainty, Layer 3 UCB Search, `run_v1.py` Figures | Planned | — |

---

## Repository Layout

```text
energy_market_world_model/
├── pyproject.toml              # uv project & dependencies
├── configs/
│   ├── models.yaml             # Local Ollama endpoints (qwen2.5:7b, llama3.1:8b, mock)
│   ├── engine.yaml             # Calibrated Layer 1 parameters
│   └── traders.yaml            # 6 COT trader persona specs
├── data/
│   ├── raw/                    # Untouched EIA / CFTC downloads (gitignored)
│   ├── cache/                  # Local SQLite LLM response cache (gitignored)
│   ├── processed/              # weekly_panel.parquet (2010–2026, zero lookahead)
│   ├── events/
│   │   └── golden_events.yaml  # 8–10 curated events (pre-2025 + post-cutoff 2025–2026)
│   └── dossiers/               # Time-stamped pre-event actor dossiers (*.yaml)
├── scripts/
│   ├── download_eia.py         # EIA weekly petroleum API v2 / XLS downloader
│   ├── download_cftc.py        # CFTC Disaggregated COT annual ZIP downloader
│   ├── build_panel.py          # Zero-lookahead panel builder & schema verifier
│   └── run_v1.py               # End-to-end v1 experiment & figure generator
├── src/
│   ├── schemas.py              # FROZEN Pydantic contracts
│   ├── llm/                    # client.py + cache.py
│   ├── engine/                 # market_engine.py + calibrate.py
│   ├── agents/                 # champions.py + traders.py
│   ├── simulation/             # rollout.py
│   ├── baselines/              # arx_garch.py + direct_llm.py
│   ├── exploration/            # ucb_search.py
│   └── eval/                   # metrics.py + sanity_checks.py
├── tests/                      # pytest suite (schemas, data, llm, engine, leakage, mock rollout)
└── reports/v1/                 # Generated figures & summary tables
```

---

## Quickstart (Setup for Teammates)

### 1. Install `uv` and sync the environment
```bash
cd energy_market_world_model
uv sync
```

### 2. Run the test suite (32 tests, works completely offline in ~2s)
```bash
uv run pytest -v
```

### 3. Build the weekly market panel (2010–2026)
Get a free instant API key from [eia.gov/opendata/register.php](https://www.eia.gov/opendata/register.php) and put it in `.env` (gitignored):
```bash
echo 'EIA_API_KEY="your_key_here"' > .env
```
Then run the three data scripts:
```bash
uv run python scripts/download_eia.py
uv run python scripts/download_cftc.py
uv run python scripts/build_panel.py
```
This produces `data/processed/weekly_panel.parquet` with strict publication-lag alignment (EIA Weekly Petroleum Status Report lagged 5 days to Wednesday release; CFTC Tuesday positions lagged 3 days to Friday afternoon release).

### 4. Set up local LLMs with Ollama (for real rollouts)
Install [Ollama](https://ollama.com) (e.g., `brew install ollama`), start the background server, and pull the v1 models:
```bash
brew services start ollama
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
```

### 5. Run Calibration, Rollouts & Sanity Checks
```bash
# Re-calibrate Layer 1 on 2010–2021 (+ optional pre-2025 dev adapter tuning)
uv run python -m src.engine.calibrate --tune-dev-adapters

# Fast deterministic mock 8-week rollout (<1s, no Ollama needed)
uv run python -m src.simulation.rollout --backend mock --event-id 2023_09_ru_diesel_ban

# Real local Ollama 8-week rollout (cached to SQLite; safe to Ctrl+C & resume)
uv run python -m src.simulation.rollout --model qwen2.5-7b --event-id 2023_09_ru_diesel_ban --log-jsonl reports/v1/sep2023_qwen.jsonl

# Run the 4 Lucas-critique behavioral sanity checks (mock or live Ollama)
uv run python -m src.eval.sanity_checks --backend mock --stem sanity_checks_mock
uv run python -m src.eval.sanity_checks --model qwen2.5-7b --horizon 2 --stem sanity_checks_qwen
```

---

## How to Contribute (Zero-Conflict Teammate Tasks)

To avoid merge conflicts with the core simulation loop, teammate contributions are isolated behind the frozen contracts in `src/schemas.py`. You can work independently on any of these self-contained files:

### Task A: Golden Event Cards (`data/events/golden_events.yaml`)
Already populated with 2 pre-2025 dev events (`2023_02_eu_ru_diesel_ban` and `2023_09_ru_diesel_ban`). Expand to **8–10 events total**:
- **2 more Pre-2025 landmark events** (e.g., Apr 2022 US/IEA SPR release, Oct 2022 OPEC+ 2 mb/d cut) with both `named_description` and `anonymized_description` (mask country/org names and dates; rescale prices to index = 100).
- **4–6 Post-Cutoff (2025–2026) events** (OPEC+ unwind/cut decisions, energy sanctions, tariffs, refinery/shipping disruptions) written strictly from facts known on `announcement_date`.

Must conform to `PolicyEvent` in `src/schemas.py`:
```yaml
- event_id: "2023_09_ru_diesel_ban"
  announcement_date: "2023-09-21"
  split: "dev_pre2025"            # "dev_pre2025" | "test_post_cutoff"
  framing: "temporary"            # "temporary" | "permanent"
  initial_supply_shock_mbd: -0.9  # estimated initial direct flow impact (mb/d)
  duration_weeks: 4
  affected_actors: ["russia", "saudi_arabia", "us_producers_spr", "china_soes"]
  named_description: >
    On Sep 21, 2023, Russia announced a temporary ban on gasoline and diesel exports...
  anonymized_description: >
    A major seaborne refined-product exporter supplying ~11% of global traded diesel
    announced an immediate temporary export ban...
```

### Task B: National Champion Dossiers (`data/dossiers/*.yaml`)
All 4 files (`saudi_arabia.yaml`, `russia.yaml`, `us_producers_spr.yaml`, `china_soes.yaml`) currently contain `2022-12-31` and `2023-08-31` pre-event snapshots. Add pre-2022 snapshots (for 2022 events) and `2024–2026` pre-event snapshots (for post-cutoff events).
**Every fact must carry an `as_of_date`** so `ChampionDossier.filter_as_of(event_date)` automatically excludes anything dated `>= event_date`.

Must conform to `ChampionDossier` in `src/schemas.py`:
```yaml
actor_id: "saudi_arabia"
display_name: "Saudi Arabia (Ministry of Energy / Saudi Aramco)"
structural_snapshots:
  - as_of_date: "2022-12-31"
    fiscal_breakeven_usd: 80.9
    spare_capacity_mbd: 2.5
    export_dependency: "very_high"   # "low" | "medium" | "high" | "very_high"
    sanction_exposure: "low"         # "low" | "medium" | "high" | "very_high"
    notes: "Prioritizes OPEC+ cohesion and fiscal stability for Vision 2030 capex."
historical_statements:
  - as_of_date: "2022-10-05"
    summary: "OPEC+ announced 2.0 mb/d headline cut citing macro demand uncertainty."
compliance_track_record:
  - as_of_date: "2022-12-31"
    announced_vs_actual: "Historically high compliance; often absorbs overproduction via voluntary cuts."
```

### Task C: Classical Baseline (`src/baselines/arx_garch.py`)
Implement an action-conditioned `ARX + EWMA/GARCH` forecaster trained strictly on `weekly_panel.parquet` rows with `week_date < event.announcement_date`, returning an 8-week forecast in the frozen `RolloutResult` schema.

---

## Engineering & Scientific Ground Rules

1. **Do not modify `src/schemas.py` without coordinating** — all layers and tests depend on these frozen Pydantic contracts.
2. **Strict anti-leakage:** Never tune prompts, dossiers, or Layer 1 parameters by looking at **2025–2026** test outcomes. All calibration and prompt tuning happens strictly on `2010–2021` (Layer 1) and pre-2025 `dev_pre2025` events.
3. **Keep large/local files out of git:** `data/raw/`, `data/cache/`, and `.env` are gitignored; everything is reproducible via `scripts/`.
4. **Always run `uv run pytest -v` before opening a PR or pushing.**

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
- **`src/eval/` & `src/baselines/`:** 4 automated Lucas-critique behavioral sanity checks (`sanity_checks.py` — `4/4 PASS` on live `qwen2.5:7b`), shared evaluation harness (`metrics.py`), mechanical zero-leakage suite (`tests/test_no_leakage.py`), and both competing baselines (`arx_garch.py` and `direct_llm.py`).
- **`src/exploration/`:** Layer 3 UCB search over a 24-scenario counterfactual grid (upcoming in Day 6).

---

## Current Build Status

| Stage | Status | Highlights |
| :--- | :---: | :--- |
| **Day 1:** Repo, EIA+CFTC Panel (`2010–2026`), Frozen Schemas, Ollama+SQLite Cache | Done | `860` zero-lookahead weekly rows; `qwen2.5:7b` verified locally |
| **Day 2:** Layer 1 Engine, Ridge Calibration (`2010–2021`), `--backend mock` Loop | Done | `72.9%` 2022–2024 OOS WTI dir acc; `<2s` mock rollout |
| **Day 3:** Grounded Layer 2A Champions & Layer 2B COT Traders | Done | Both 2023 diesel bans ran cleanly on local `qwen2.5:7b` (0 schema failures) |
| **Day 4:** Sharpened Trader Cues, Pre-2025 Adapter Tuning, 4 Sanity Checks | Done | Sep 2023 WTI RMSE `$5.28/bbl`; `4/4 PASS` sanity checks on live `qwen2.5:7b` |
| **Day 5:** Full 9 Golden Events, Dossiers (`2022–2026`), `ARX/GARCH` + `Direct LLM`, `metrics.py`, Leakage Audit | Done | 4 pre-2025 + 5 post-cutoff events; **40/40 tests green** |
| **Day 6–7:** `llama3.1:8b` Epistemic Uncertainty, Layer 3 UCB Search, `run_v1.py` Figures | Done | Frozen v1 checkpoint in `reports/v1/` & `data/cache/llm_cache.sqlite` |
| **Day 8:** Within-Week Concurrency, Thread-Safe WAL Cache, v2 & RTX 5090 Profiles | Done | `ThreadPoolExecutor` in Layer 2A/2B, `max_tokens=160` v2 profile (`llm_cache_v2.sqlite`), RTX 5090 presets |
| **Day 9:** Layer 1 v2: 52-Week Seasonality, Elastic Exports & Working-Curve Crack ECM | Done | `75.5%` 1w WTI dir acc, `0.254` 1w crack corr (vs `0.026` v1), `<0.02σ` zero-shock drift across Q1–Q4 |
| **Day 10:** Layer 2B v2: COT-Initialized Books, Anti-Saturation Hedgers, Positive-Shock Symmetry & Macro Cues | Done | `infer_initial_trader_positions`, 10%/wk hedge roll-off, `traders_v2.yaml`, `4/4 PASS` live `qwen2.5-7b-v2` sanity checks (`0` repairs) |
| **Day 11:** Layer 2A v2: JODI-Oil Say–Do Ground Truth & 6-Actor Champion Roster | Done | `download_jodi.py`, `champion_realized_deltas.yaml` (9 events × 6 actors), `eu_iea_bloc` & `india_asian_refiners` dossiers |
| **Day 12:** 3rd Model Family, 32B/70B Scale Profiles & Two-Sided 40-Scenario Layer 3 UCB | Done | `gemma2`/`mistral`/`qwen2.5-32b`/`llama3.3-70b` profiles; 40-scenario two-sided GP-UCB discovers upside squeezes & downside VaR crashes |
| **Day 13:** Chronos TSFM + Compact RSSM Baselines & 18 Golden Events | Done | `chronos_baseline.py` (disk-cached TSFM + fallback), `rssm_baseline.py` (`2010–2021` neural latent-state model), 18 Golden Events (`10` pre-2025 + `8` post-cutoff), 5-model shared `metrics.py --v2` harness |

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
│   │   └── golden_events.yaml  # 18 curated events (10 pre-2025 + 8 post-cutoff 2025–2026)
│   └── dossiers/               # Time-stamped pre-event actor dossiers (*.yaml)
├── scripts/
│   ├── download_eia.py         # EIA weekly petroleum API v2 / XLS downloader
│   ├── download_cftc.py        # CFTC Disaggregated COT annual ZIP downloader
│   ├── download_jodi.py        # JODI-Oil / audited realized Say-Do delta builder
│   ├── build_panel.py          # Zero-lookahead panel builder & schema verifier
│   └── run_v1.py               # End-to-end v1 experiment & figure generator
├── src/
│   ├── schemas.py              # FROZEN Pydantic contracts
│   ├── llm/                    # client.py + cache.py
│   ├── engine/                 # market_engine.py + calibrate.py
│   ├── agents/                 # champions.py + traders.py
│   ├── simulation/             # rollout.py
│   ├── baselines/              # arx_garch.py + direct_llm.py + chronos_baseline.py + rssm_baseline.py
│   ├── exploration/            # ucb_search.py
│   └── eval/                   # metrics.py + sanity_checks.py + uncertainty.py
├── tests/                      # pytest suite (schemas, data, llm, engine, leakage, mock rollout)
└── reports/v1/                 # Generated figures & summary tables
```

---

## Quickstart (Setup for Teammates)

### 1. Install `uv` and sync the environment
```bash
cd energy_market_world_model
uv sync
# Optional (recommended on RTX 5090 / CUDA): install PyTorch + Chronos TSFM baseline
uv sync --extra tsfm
```

### 2. Run the test suite (62 tests including 18-event zero-leakage audit, runs offline)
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
Install [Ollama](https://ollama.com) (e.g., `brew install ollama`), start the server with parallel request slots enabled, and pull models:
```bash
# Apple M4 16GB (local dev — 3 parallel slots, 2048 ctx per slot to stay within Metal RAM):
OLLAMA_NUM_PARALLEL=3 OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve

# RTX 5090 32GB VRAM (big v2 sweeps — 6 parallel slots, plus local 32B scale test):
OLLAMA_NUM_PARALLEL=6 OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve

# Pull models:
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull gemma2:9b      # Day 12: 3rd model family
ollama pull qwen2.5:32b    # RTX 5090 32GB: local 32B scale test
```
Use `-v2` profiles locally (`qwen2.5-7b-v2`, `max_workers: 3`) or `-5090` profiles on the RTX 5090 (`qwen2.5-7b-5090`, `max_workers: 6`). Both share identical cache keys in `data/cache/llm_cache_v2.sqlite`, so copying `llm_cache_v2.sqlite` back to any laptop replays with `--from-cache` in `<10s` and `0` API calls. Optional env overrides: `OLLAMA_BASE_URL=http://<host>:11434/v1` and `EMWM_MAX_WORKERS=6`.

Verify live parallel speedup & zero-repair compliance on any machine:
```bash
uv run python scripts/benchmark_throughput.py --v2-model qwen2.5-7b-v2 --horizon 8 --skip-baseline --save-to-v2-cache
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

# Compare all 5 v2 model families (EMWM v2, Direct LLM, ARX/GARCH, Chronos, RSSM)
uv run python -m src.eval.metrics --event-id 2025_06_israel_iran_hormuz_risk --backend mock --v2
uv run python -m src.eval.metrics --event-id 2025_06_israel_iran_hormuz_risk --model qwen2.5-7b-v2 --v2
```

---

## Engineering & Scientific Ground Rules

1. **Do not modify `src/schemas.py` without coordinating** — all layers and tests depend on these frozen Pydantic contracts.
2. **Strict anti-leakage:** Never tune prompts, dossiers, or Layer 1 parameters by looking at **2025–2026** test outcomes. All calibration and prompt tuning happens strictly on `2010–2021` (Layer 1) and pre-2025 `dev_pre2025` events.
3. **Keep large/local files out of git:** `data/raw/`, `data/cache/`, and `.env` are gitignored; everything is reproducible via `scripts/`.
4. **Always run `uv run pytest -v` before opening a PR or pushing.**

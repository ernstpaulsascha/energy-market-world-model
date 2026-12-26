# Energy Market World Model

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![Pydantic v2](https://img.shields.io/badge/contracts-Pydantic%20v2-E92063.svg)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/pytest-73%2F73%20passing-brightgreen.svg)](tests/)
[![Models](https://img.shields.io/badge/LLMs-Qwen2.5%20%7C%20Llama3.1%20%7C%20Gemma2-7C3AED.svg)](configs/models.yaml)
[![TSFM](https://img.shields.io/badge/baseline-Chronos%20Bolt-0EA5E9.svg)](src/baselines/chronos_baseline.py)
[![Paper](https://img.shields.io/badge/paper-PDF-1E3A5F.svg)](paper/paper.pdf)
[![Poster](https://img.shields.io/badge/poster-A1%20PDF-0F2A4A.svg)](paper/poster.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

An **action-conditioned socio-physical World Model for Global Energy Markets** that simulates how geopolitical supply shocks, sanctions, and OPEC+ policy shifts propagate across **WTI Crude Oil**, **NY Harbor ULSD (Diesel) Crack Spreads**, **US Distillate Inventories**, and **CFTC Futures Positioning** over multi-week horizons.

Rather than forecasting prices as a black-box time series, the system couples **grounded LLM strategic agents** (6 national energy champions and 6 heterogeneous futures trader archetypes) with an **explicit, seasonally calibrated physical & financial market engine**, paired with a **GP-UCB active exploration layer** that discovers tail-risk fragility regimes.

> **Highlights from the 18-event benchmark (`24,204` cached LLM calls across 4 local models, `0` JSON repair failures, `73/73` tests passing):**
> - **Lowest Median WTI RMSE of all 5 model families (`$5.09`)** and **strongest performance on supply unwinds (`$10.37` vs. `$12.92–$14.34` for Direct LLM, Chronos, and Neural Latent)**, with `71.4%` 8-week directional accuracy.
> - **Mechanistic Trader Flow Realism:** Achieves **`+0.245`** Managed Money and **`+0.220`** Producer/Hedger correlation with real weekly CFTC COT flows (vs. `-0.036` / `-0.033` for ARX/GARCH and `-0.066` / `-0.134` for Neural Latent).
> - **Anti-Memorization Robustness:** Masking event entity names, calendar dates, nominal dollar prices, raw COT scales, and historical policy statements shifts WTI RMSE by only **`+$0.19`** (`$6.38 → $6.57`, identical `70%` 8w directional accuracy), whereas Direct LLM directional accuracy collapses from `60% → 30%`.
> - **Active Two-Sided Fragility Discovery:** Layer 3 GP-UCB finds **100% of Top-2 Downside VaR-Cascade crashes within 8 rollouts** (vs. **0%** for naive largest-shock stress testing; Recall AUC **`0.500`** vs. `0.405` Naive / `0.182` Random).

---

## Motivation: Why a World Model for Energy Markets?

Classical econometric models (`ARX/GARCH`) break down under structural policy shifts (**Lucas critique**) because reduced-form parameters cannot adapt when state actors retaliate, reroute sanctioned cargoes, or trigger leveraged fund liquidations. Conversely, zero-shot time-series foundation models (`Chronos`) and single-prompt LLMs (`Direct LLM`) cannot explain *who* moves the market, suffer from pre-training memorization, violate physical mass conservation, and cannot support counterfactual policy stress testing.

This project investigates whether decomposing energy market dynamics into **explicit physical laws + strategic multi-agent behavior + active counterfactual exploration** produces a more faithful, interpretable, and stress-testable world model.

---

## 3-Layer World Model Architecture

Each 8-week simulation rollout runs a closed-loop weekly transition (`PolicyEvent → Layer 2A → Layer 2B → Layer 1 → MarketState`):

```text
                       PolicyEvent (t = 0)
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 2A: National Champions (src/agents/champions.py)      │
│  6 state/energy actors: Saudi Arabia/OPEC+, Russia, US/SPR,  │
│  China SOEs, EU/IEA Bloc, India/Asian Refiners               │
│  • Triggered at t=0, t=4, or >10% cumulative WTI move        │
│  • Grounded in time-stamped dossiers (as_of_date < event)    │
│  • Outputs Public Stance ("Say") vs. Supply Delta ("Do")     │
│  • Scored quantitatively against JODI-Oil / IEA ground truth │
└───────────────────────────────┬──────────────────────────────┘
                                │ Net physical supply shock (mb/d)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 2B: CFTC COT Traders (src/agents/traders.py)          │
│  6 personas across Producer/Refiner, Swap Dealer, and        │
│  Managed Money (Trend/CTA, Fundamental, Macro)               │
│  • Books initialized from pre-event CFTC COT z-scores        │
│  • Weekly decisions with 4-week rolling PnL & VaR feedback   │
│  • Anti-saturation delta hedgers + 10%/wk hedge roll-off     │
└───────────────────────────────┬──────────────────────────────┘
                                │ Desired trader group flows (Δq_t)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 1: Explicit Market Engine (src/engine/)               │
│  • 52-week seasonal distillate norms & exact mass balance    │
│  • Crack-elastic distillate exports & Working-curve ECM      │
│  • Hard refinery utilization & storage capacity bounds       │
│  • 99% VaR volatility stops (forced crowded-long liquidation)│
│  • Calibrated strictly on 2010–2021 (configs/engine_v2.yaml) │
└───────────────────────────────┬──────────────────────────────┘
                                │ Next weekly MarketState (s_{t+1})
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 3: Active Fragility Discovery (src/exploration/)      │
│  • Two-sided 40-scenario grid (supply cuts + unwinds)        │
│  • GP-UCB surrogate actively selects high-impact regimes     │
│  • Discovers both upside squeezes & downside VaR crashes     │
└──────────────────────────────────────────────────────────────┘
```

### Layer Breakdown
1. **Layer 1 — Explicit Physical & Financial Market Engine (`src/engine/`):**
   Enforces exact weekly US distillate inventory mass conservation against 52-week seasonal norms (`configs/seasonal_norms.yaml`), crack-elastic net exports, a Working-curve crack-spread error-correction mechanism (ECM), nonlinear low-inventory convexity, hard refinery utilization bounds, and a **99% VaR volatility-stop** that triggers forced Managed Money deleveraging when volatility spikes into crowded positioning. All parameters (`configs/engine_v2.yaml`) are calibrated strictly on `2010–2021` (`75.5%` standalone 1-week WTI directional accuracy on `2022–2024` OOS; `<0.003σ` zero-shock seasonal drift across Q1–Q4, max `0.0025σ`).
2. **Layer 2A — Grounded National Champions (`src/agents/champions.py`):**
   Six strategic state/energy actors conditioned on strictly pre-event dossiers (`data/dossiers/`), fiscal breakeven gaps, spare capacity, and peer public stances. Explicitly models the **"Say–Do" gap** between public rhetoric (`public_stance`) and physical action (`actual_supply_delta_pct_spare`, `export_redirect_intent`), with incremental supply accounting so primary headline shocks are never double-counted.
3. **Layer 2B — Heterogeneous CFTC Futures Traders (`src/agents/traders.py`):**
   Six personas mapped 1-to-1 onto CFTC Disaggregated Commitments of Traders (COT) categories (`Producer/Merchant`, `Swap Dealer`, `Managed Money`). Positions initialize from real pre-event COT net-position z-scores, incorporate a `2010–2021`-fitted Working-curve storage proxy when futures curve data are unavailable post-April 2024, and track 4-week rolling PnL and VaR-stop triggers.
4. **Layer 3 — Two-Sided GP-UCB Counterfactual Exploration (`src/exploration/ucb_search.py`):**
   Treats the coupled world model as an expensive black-box simulator over a 40-scenario grid (`shock ∈ {-3.0, -1.5, -0.5, +1.0, +2.0} mb/d × framing × inventory tightness × COT crowding`). A Gaussian Process UCB surrogate explores the scenario space under a 16-rollout budget to surface both **upside supply squeezes** and **downside crowded-long VaR cascades**.

---

## Scientific Rigor & Anti-Leakage Protocol

Every stage of the data, calibration, and evaluation pipeline enforces strict zero-lookahead guarantees (verified automatically by [`tests/test_no_leakage.py`](tests/test_no_leakage.py)):

- **Publication-Lag Aligned Panel (`data/processed/weekly_panel.parquet`):** 862 weekly observations (`2010-06-11` to `2026-12-11`) aligning EIA Weekly Petroleum Status Reports (5-day lag to Wednesday release) and CFTC Disaggregated COT data (3-day lag to Friday afternoon release), with causal expanding seasonal z-scores.
- **Strict Temporal Separation:**
  - `2010–2021`: Layer 1 engine calibration, Working-curve storage proxy, Frozen ARX/GARCH, and Neural Latent State (`ESN-MLP`) training.
  - `2018–2023` (`10` events): Pre-2025 development split (evaluated in both **Named** and **Anonymized** modes).
  - `2025–2026` (`8` events): **Strictly post-cutoff test split** (untouched during calibration and prompt design, post-dating all 7B–32B model knowledge cutoffs).
- **Zero Future-Dated Dossiers:** Every champion dossier fact carries an `as_of_date` strictly prior to `event.announcement_date`.
- **Named vs. Anonymized Memorization Audit:** Anonymized rollouts mask event entity names and dates, rescale dollar prices to `100.0`, replace raw COT contract counts with `2010–2021` z-scores, anonymize actor display headers, and drop named historical statements (retaining static structural profile notes and schema IDs for structural grounding) to test sensitivity to surface identity and nominal price-level recall.
- **5 Automated Lucas-Critique Behavioral Sanity Checks (`src/eval/sanity_checks.py`):** Verify shock monotonicity, VaR-cascade liquidation amplification, tight-inventory convexity, persistent-vs-temporary framing divergence, and positive-shock symmetry across all models.

---

## Experimental Results

Full benchmark tables, paired statistical tests, and deep error analysis are available in [`reports/v2/table1_benchmark_and_ablations_v2.md`](reports/v2/table1_benchmark_and_ablations_v2.md), [`reports/v2/table_say_do_v2.md`](reports/v2/table_say_do_v2.md), [`reports/v2/ucb_exploration_v2.md`](reports/v2/ucb_exploration_v2.md), and [`reports/v2/v2_results_analysis.md`](reports/v2/v2_results_analysis.md).

### 1. Five-Family Benchmark & Shock-Direction Symmetry (18 Golden Events)

| Model Family | WTI Mean RMSE | WTI Median RMSE | WTI Ex-Outlier (16/18) | Supply Unwinds (`>0`, N=7) WTI | Crack RMSE | WTI 1w Dir | COT MM Corr | COT Mean Corr | JODI Say–Do MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM (3-Model Ensemble)** | $8.51 | **$5.09** | $6.15 | **$10.37** *(71.4% 8w dir)* | $12.93 | **53.5%** | **+0.245** | **+0.122** | **0.192** |
| Direct LLM (3-Model Ensemble) | $8.71 | $6.06 | $6.34 | $12.92 *(28.6% 8w dir)* | $10.94 | 47.2% | n/a | n/a | n/a |
| Classical ARX/GARCH (Expanding) | **$8.20** | $5.36 | **$5.89** | $11.72 *(71.4% 8w dir)* | $11.12 | 51.4% | -0.036 | +0.043 | n/a |
| Classical ARX/GARCH (Frozen `2010–21`) | $8.44 | $5.33 | $6.24 | $11.67 *(85.7% 8w dir)* | $10.75 | 47.9% | -0.048 | +0.036 | n/a |
| Chronos TSFM (`chronos-bolt-base`) | $8.77 | $5.96 | $6.36 | $13.96 *(28.6% 8w dir)* | $11.59 | 48.6% | n/a | n/a | n/a |
| Neural Latent State (`ESN-MLP 2010–21`) | $9.34 | $5.96 | $7.29 | $14.34 *(28.6% 8w dir)* | $12.98 | 52.1% | -0.066 | -0.025 | n/a |

*Paired 2,000-draw bootstrap 95% CIs and 4,000-draw sign-flip permutation tests (`reports/v2/` Table 1G) show WTI mean differences are statistically indistinguishable across `N=18` (`p = 0.50–0.91`), while EMWM leads on median WTI RMSE (`$5.09`), post-cutoff 2025 WTI RMSE (`$4.10` across all 5 events in 2025), and supply-unwind trajectories.*

![Fig 1: 8-Week WTI & ULSD Crack Trajectories vs. All Baselines](reports/v2/fig1_trajectories_v2.png)

### 2. Heterogeneous COT Flows, JODI Say–Do Grounding & Zero Memorization

- **CFTC COT Realism:** EMWM tracks real weekly positioning flows for both Managed Money (`+0.245`) and Producers/Hedgers (`+0.220`), maintaining strong post-cutoff correlation (`+0.224` MM, `+0.165` mean across `2025–2026`).
- **JODI-Oil / IEA Physical Ground Truth:** Across 6 national champions × 18 events, the 3-model ensemble achieves **`0.192` MAE** (`0.164` strictly post-cutoff), capturing Russian export rerouting (`50.6%` High Redirect intent; `0.008` error on `2023_09_ru_diesel_ban`).
- **Memorization Audit (`reports/v2/` Table 1B):** On pre-2025 events, EMWM shows minimal sensitivity under event/date/price anonymization (`$6.38 → $6.57` WTI, `+$0.19`; `70.0% → 70.0%` 8w directional accuracy), whereas Direct LLM drops from `60.0% → 30.0%`.

![Fig 2: CFTC COT Heterogeneous Flows & Quantitative JODI Say-Do Validation](reports/v2/fig2_cot_flows_and_say_do_v2.png)

### 3. Epistemic Calibration, 32B Scaling & Two-Sided GP-UCB Fragility Discovery

- **3-Model Epistemic Calibration (`Fig 3A`):** Cross-model disagreement across `Qwen2.5-7B`, `Llama-3.1-8B`, and `Gemma2-9B` correlates positively with realized out-of-sample error (**`r = +0.25`** on WTI; **`r = +0.34`, Spearman `ρ = +0.64`** on Crack Spread), spiking to `$4.38/bbl` (highest of all 18 events) on the anomalous `Sep'26` macro selloff.
- **Positive Scaling with Model Size (`reports/v2/` Table 1E):** Scaling `Qwen2.5-7B → Qwen2.5-32B` on the 8 post-cutoff events improves WTI RMSE (`$11.88 → $11.00`), Crack RMSE (`$15.60 → $13.21`), COT correlation (`+0.177 → +0.184`), and JODI Say–Do MAE (`0.277 → 0.231`), whereas Direct LLM degrades on WTI RMSE (`$10.19 → $11.15`) and 8w direction (`62.5% → 12.5%`).
- **Two-Sided 40-Grid UCB Exploration (`Fig 3B–C`):** Within 16 rollouts, GP-UCB achieves **Recall AUC `0.500`** (vs. `0.405` Naive Largest-Shock, `0.182` Random), hits **75% Top-4 Recall @ 8** (vs. `25%` Naive), and discovers **100% of Top-2 Downside VaR-Cascade crashes @ 8 vs. 0% for Naive**.

![Fig 3: 3-Model Epistemic Uncertainty Calibration & Two-Sided Active Fragility Discovery](reports/v2/fig3_uncertainty_and_ucb_v2.png)

---

## Limitations & Error Analysis

1. **2026 Exogenous Macro/Demand Regime Shift:** On the 5 post-cutoff `2025` events, EMWM achieves **`$4.10` WTI RMSE** (beating every baseline). Post-cutoff mean RMSE (`$11.27`) is dominated by 3 extreme `2026` events (`2026_03` `$33.26`, `2026_06` `$18.88`, `2026_09` `$17.49`) where prices moved sharply against supply headlines due to unmodeled macro/demand shocks — a regime break that hits all 5 model families equally (ARX `$31.32`, Chronos `$31.06`, Direct LLM `$29.41` on `2026_03`).
2. **Under-Dispersed Uncertainty Intervals (`±1σ = 12.5%`, `±2σ = 27.1%`):** Epistemic disagreement ranks event difficulty well (`r = +0.25` WTI, `ρ = +0.64` Crack), but total ensemble std (`~$1.36/bbl`) is narrower than realized 8-week price moves because Layer 1 is deterministic given agent actions and omits stochastic exogenous macro/demand residual variance.
3. **Single-Seed Dossier Over-Reaction vs. Ensemble Stability (`reports/v2/` Table 1C, `Fig 2D`):** On single-seed `Qwen2.5-7B`, removing dossiers had slightly lower JODI MAE (`0.295` vs. `0.329`) because dossiers caused 7B to over-react for EU/IEA and India while improving Saudi Arabia (`0.29` vs. `0.35`). Ensembling all 3 model families resolved this variance, lowering JODI MAE to **`0.192`**.
4. **Swap Dealer Dynamics (`-0.10` COT Corr):** EMWM strongly captures Managed Money (`+0.245`) and Producers (`+0.220`), but a single rule-prompted swap-dealer persona only approximates dynamic OTC dealer hedging books (`ARX +0.20`).

---

## Engineering & Systems Highlights

- **Strict Frozen Contracts (`src/schemas.py`):** Pydantic v2 schemas (`MarketState`, `PolicyEvent`, `ChampionAction`, `TraderAction`, `RolloutResult`) shared identically across the world model and all 4 baseline families.
- **High-Throughput Local LLM Client (`src/llm/`):** Within-week `ThreadPoolExecutor` concurrency, automatic 2-try Pydantic JSON repair (`34` repairs recovered, `0` failures across `24,204` cached Ollama calls), and a thread-safe WAL-mode SQLite disk cache with `PRAGMA wal_checkpoint(TRUNCATE)`.
- **Fast Deterministic Reproducibility:** Once populated locally via Ollama, the full 24,204-call 18-event SQLite cache replays bit-for-bit in **`5.60s`** with `0` API calls and `0` cache misses; committed evaluation artifacts (`reports/v2/`) and offline mock mode allow full pipeline verification in `<10s` with zero GPU or API keys.
- **Automated Test Suite (`tests/`):** **73/73** unit and integration tests covering physical mass conservation, zero-lookahead leakage guards, schema bounds, concurrency safety, uncertainty decomposition, UCB discovery, end-to-end cache replay, and the web Copilot backend.

---

## Quickstart & Reproducibility

All processed market data (`data/processed/weekly_panel.parquet`), calibrated Layer 1 parameters (`configs/engine_v2.yaml`), dossiers, 18 Golden Events, JODI ground truth, and real Chronos forecasts (`data/cache/chronos_cache.json`) are committed in this repository — **no API keys are required.**

### Prerequisites

1. **`uv`** — installs Python `3.13` (from `.python-version`) and project dependencies automatically:
   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # (or on macOS with Homebrew: brew install uv)

   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. **Ollama (optional — only needed for live local LLM rollouts):**
   ```bash
   # macOS (or download from https://ollama.com/download)
   brew install ollama

   # Linux
   curl -fsSL https://ollama.com/install.sh | sh

   # Windows: download installer from https://ollama.com/download
   ```
   *Hardware note:* 7B–9B models (`--preset local` and Copilot) run on 16 GB RAM/VRAM (e.g., Apple Silicon); `qwen2.5:32b` (`--preset 5090`) requires ~32 GB VRAM.

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/ernstpaulsascha/energy-market-world-model.git
cd energy-market-world-model

# Creates .venv with Python 3.13 and installs all core dependencies
uv sync
```

### Option A: Instant Offline Verification (No GPU / No Ollama Required)

```bash
# 1. Run full 73-test suite (schemas, physics, anti-leakage, baselines, copilot, e2e replay; ~20s)
uv run pytest -v

# 2. Run the full 18-event v2 pipeline + 40-grid UCB in deterministic mock mode (~5s)
uv run python scripts/run_v2.py --backend mock
```

### Option B: Interactive Local Web Copilot (Chat-to-Simulation UI)

Launch the local web app to run custom natural-language energy shock scenarios, inspect champion Say–Do gaps, and branch counterfactual trajectories in your browser:

```bash
uv run python scripts/run_copilot.py --port 8080
```

Then open `http://127.0.0.1:8080`. Select `mock-third` for instant offline simulation, or start Ollama and pull a local model (e.g., `ollama pull qwen2.5:7b`) to run live LLM agents.

### Option C: Full Local LLM Reproduction (Ollama + Optional Chronos TSFM)

Tested on a single RTX 5090 (32 GB VRAM, ~135 min full 3-seed + 32B sweep) and Apple Silicon 16 GB (`--preset local`):

```bash
# 1. (Optional) Install PyTorch + Chronos TSFM extra only if recomputing Chronos forecasts from scratch
#    (committed forecasts in data/cache/chronos_cache.json are reused automatically without this)
uv sync --extra tsfm

# 2. Start the Ollama server (leave this terminal open)
#    For 16 GB laptops / Apple Silicon (--preset local):
OLLAMA_NUM_PARALLEL=3 ollama serve
#    For 32 GB VRAM GPUs (--preset 5090, keeps qwen2.5:32b 100% in VRAM):
#    OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve

# 3. Pull the local models (in a second terminal)
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull gemma2:9b
#    Only needed for --preset 5090 / --preset 5090-fast:
ollama pull qwen2.5:32b

# 4. Run the 5 Lucas-critique behavioral sanity checks
#    For 16 GB laptops (7B/8B/9B):
uv run python -m src.eval.sanity_checks \
  --models qwen2.5-7b-v2 llama3.1-8b-v2 gemma2-9b-v2 \
  --v2 --horizon 2 --stem sanity_checks_v2_local
#    For 32 GB GPUs (all 4 models incl. 32B):
#    uv run python -m src.eval.sanity_checks \
#      --models qwen2.5-7b-5090 llama3.1-8b-5090 gemma2-9b-5090 qwen2.5-32b-5090 \
#      --v2 --horizon 2 --stem sanity_checks_v2_5090

# 5. Run the v2 benchmark sweep (automatically checkpoints every LLM call to data/cache/llm_cache_v2.sqlite)
uv run python scripts/run_v2.py --preset local
# (or --preset 5090 for full 3-seed + 32B sweep, or --preset 5090-fast for 1-seed + 32B)

# 6. Verify strict <10s zero-API-call cache replay (replays the SQLite cache populated in Step 5)
uv run python scripts/run_v2.py --from-cache
```

### Option D: Rebuild Raw Market Data & Layer 1 Calibration (Optional)

Requires a free [EIA Open Data API key](https://www.eia.gov/opendata/register.php) in `.env`:
```bash
echo 'EIA_API_KEY="your_key_here"' > .env
uv run python scripts/download_eia.py
uv run python scripts/download_cftc.py
uv run python scripts/download_jodi.py --source jodi
uv run python scripts/build_panel.py
uv run python -m src.engine.calibrate --v2
```

---

## Repository Structure

```text
energy-market-world-model/
├── pyproject.toml                  # uv project dependencies (+ optional [tsfm] extra)
├── configs/
│   ├── models.yaml                 # Local Ollama (v1, v2, 5090, 32B) + API + mock profiles
│   ├── engine.yaml                 # Calibrated v1 Layer 1 parameters (2010–2021)
│   ├── engine_v2.yaml              # Calibrated v2 Layer 1 parameters (strictly 2010–2021)
│   ├── seasonal_norms.yaml         # 52-week smoothed seasonal reference profiles (2010–2021)
│   ├── traders.yaml                # v1 CFTC COT trader specifications
│   └── traders_v2.yaml             # v2 anti-saturation CFTC COT trader specifications
├── data/
│   ├── cache/
│   │   └── chronos_cache.json      # Committed zero-shot Chronos-Bolt forecast cache
│   ├── processed/
│   │   ├── weekly_panel.parquet    # 2010–2026 publication-lagged weekly panel (862 rows)
│   │   └── champion_realized_deltas.yaml  # JODI-Oil / IEA evaluation-only ground truth
│   ├── events/
│   │   └── golden_events.yaml      # 18 curated events (10 pre-2025 + 8 post-cutoff 2025–2026)
│   └── dossiers/                   # Time-stamped pre-event dossiers for 6 National Champions
├── scripts/
│   ├── download_eia.py             # EIA weekly petroleum API v2 / XLS downloader
│   ├── download_cftc.py            # CFTC Disaggregated COT annual ZIP downloader
│   ├── download_jodi.py            # JODI-Oil realized supply delta builder
│   ├── build_panel.py              # Zero-lookahead panel builder & schema verifier
│   ├── benchmark_throughput.py     # Within-week LLM concurrency throughput benchmark
│   ├── run_copilot.py              # Interactive Chat-to-Simulation local web app launcher
│   ├── run_v1.py                   # Frozen v1 baseline benchmark script
│   └── run_v2.py                   # Full v2 5-family benchmark, presets & figure generator
├── src/
│   ├── schemas.py                  # Frozen Pydantic v2 data contracts (MarketState, PolicyEvent, actions, RolloutResult)
│   ├── llm/
│   │   ├── client.py               # Concurrent Ollama/OpenAI client with 2-try Pydantic JSON repair
│   │   └── cache.py                # Thread-safe SHA-256 WAL-mode SQLite disk cache
│   ├── engine/
│   │   ├── market_engine.py        # Layer 1 deterministic market game engine (mass balance, Working convexity, VaR stop, ECM)
│   │   └── calibrate.py            # 2010–2021 Ridge/OLS calibration & 2022–2024 standalone OOS validation
│   ├── agents/
│   │   ├── champions.py            # Layer 2A National Champions (pre-event dossier filtering, Say–Do separation, rerouting)
│   │   └── traders.py              # Layer 2B CFTC COT trader personas (COT initialization, PnL memory, curve proxy)
│   ├── simulation/
│   │   └── rollout.py              # Coupled weekly rollout loop, shock decay & ablation switches
│   ├── baselines/
│   │   ├── direct_llm.py           # Single-prompt Direct LLM baseline
│   │   ├── arx_garch.py            # Expanding & Frozen (2010–2021) ARX/GARCH(1,1) baselines
│   │   ├── chronos_baseline.py     # Zero-shot Chronos-Bolt TSFM baseline
│   │   └── rssm_baseline.py        # 2010–2021 neural latent-state baseline (ESN-MLP)
│   ├── exploration/
│   │   └── ucb_search.py           # Layer 3 two-sided 40-scenario GP-UCB active fragility search
│   ├── eval/
│   │   ├── metrics.py              # RMSE, directional accuracy, COT correlations, Say–Do MAE & bootstrap/permutation tests
│   │   ├── sanity_checks.py        # 5 automated Lucas-critique behavioral sanity checks
│   │   └── uncertainty.py          # Law of Total Variance decomposition, CRPS, NLL & coverage calibration
│   └── web/
│       ├── server.py               # Zero-dependency HTTP/SSE backend for the interactive Web Copilot
│       ├── parser.py               # Natural-language shock parser into strict PolicyEvent contracts
│       └── static/                 # Browser UI assets for the Chat-to-Simulation Web Copilot
├── tests/
│   ├── test_schemas.py             # Pydantic v2 schema contract & bound validation tests
│   ├── test_data_pipeline.py       # EIA/CFTC publication-lag & panel integrity tests
│   ├── test_no_leakage.py          # Zero-lookahead dossier, anonymization & realized-delta isolation guards
│   ├── test_engine.py              # Layer 1 mass conservation, zero-drift seasonality & VaR stop tests
│   ├── test_agents.py              # Layer 2A/2B prompt, incremental supply & COT initialization tests
│   ├── test_llm.py                 # Concurrency, JSON repair & SQLite cache tests
│   ├── test_baselines_and_metrics.py  # Baseline rollout & statistical metric tests
│   ├── test_uncertainty_and_exploration.py  # Epistemic decomposition & GP-UCB discovery tests
│   ├── test_sanity_checks.py       # 5-point behavioral sanity check tests
│   ├── test_mock_rollout.py        # Deterministic offline mock rollout tests
│   ├── test_run_v1.py / test_run_v2.py  # End-to-end pipeline & cache-replay integration tests
│   └── test_web_copilot.py         # Web Copilot parser & SSE streaming tests
├── paper/
│   ├── paper.pdf                   # Full compiled paper PDF
│   ├── references.bib              # Verified BibTeX bibliography (42 entries)
│   ├── figures/                    # Publication-grade vector PDF figures
│   ├── generate_paper_figures.py   # Vector figure generator from reports/v2/ artifacts
│   ├── verify_paper_numbers.py     # Programmatic audit script reconciling all paper metrics
│   └── poster.pdf                  # A1 scientific poster
└── reports/
    ├── v1/                         # Frozen v1 benchmark checkpoint
    └── v2/                         # Final paper figures, tables, summaries, analysis & 32B VaR diagnostic (`var_cascade_32b_diagnostic.md`)
```

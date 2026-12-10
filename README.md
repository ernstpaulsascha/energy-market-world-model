# Energy Market World Model (v2)

An action-conditioned **World Model for Energy Markets** that simulates how geopolitical and energy policy shocks propagate across **WTI Crude Oil** and **NY Harbor ULSD (Diesel / Crack Spread)** over multi-week horizons.

Rather than treating oil markets as a black-box time series, the model couples **grounded LLM strategic agents** (6 national energy champions and 6 CFTC futures trader archetypes) with an **explicit, seasonally calibrated physical & financial market engine**, evaluated across **18 historical & post-cutoff Golden Events** against 4 competing baseline families (`Direct LLM`, `ARX/GARCH`, `Chronos TSFM`, and `Compact RSSM`) under strict anti-leakage and anti-memorization protocols.

---

## Project Goal

Classical econometric models (`ARX/GARCH`) fail under structural policy shifts (Lucas critique), while naive single-prompt LLMs suffer from memorization, lack of physical conservation constraints, and poor numerical calibration.

This project builds and benchmarks a **multi-layer agentic world model** that:
1. **Captures quantitative "Say–Do" gaps** among 6 major state/energy actors (Saudi Arabia/OPEC+, Russia, US Producers/SPR, China SOEs, EU/IEA Bloc, India/Asian Refiners), scored against JODI-Oil / IEA realized physical production & export deltas.
2. **Models heterogeneous trader positioning** across real CFTC Disaggregated Commitments of Traders (COT) groups (Producers/Refiners, Swap Dealers, Managed Money), initialized from pre-event COT net-position z-scores with rolling commercial hedge decay.
3. **Enforces physical & risk constraints** (52-week seasonal distillate inventory balance with exact mass conservation, crack-elastic exports, refinery utilization bounds, and 99% VaR volatility-stop deleveraging).
4. **Proves genuine generalization without memorization** using:
   - **Pre-2025 Named vs. Anonymized** event pairs (10 events, masked entities/dates, indexed prices).
   - **Strictly post-cutoff 2025–2026** events (8 events) with zero future-dated facts.
5. **Quantifies uncertainty & discovers two-sided fragility regimes** via multi-seed statistical variance, 3-family cross-model epistemic disagreement (`Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma2-9B` + `Qwen2.5-32B` scale test), and a 40-scenario two-sided Layer 3 GP-UCB counterfactual search (upside supply squeezes + downside crowded-long VaR crashes).

---

## Architecture Overview

Each 8-week simulation rollout runs a coupled weekly loop (`PolicyEvent → Layer 2A → Layer 2B → Layer 1 → Metrics`):

```text
                       PolicyEvent (t = 0)
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 2A: National Champions (src/agents/champions.py)      │
│  6 actors: Saudi/OPEC+, Russia, US/SPR, China SOEs,          │
│            EU/IEA Bloc, India/Asian Refiners                 │
│  • Triggered at t=0, t=4, or >10% cumulative WTI move        │
│  • Grounded in time-stamped dossiers (as_of_date < event)    │
│  • Outputs Public Stance ("Say") vs. Actual Supply ("Do")    │
│  • Scored quantitatively against JODI/IEA realized deltas    │
└───────────────────────────────┬──────────────────────────────┘
                                │ Net physical supply shock (mb/d)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 2B: CFTC COT Traders (src/agents/traders.py)          │
│  6 personas across Producer/Refiner, Swap Dealer,            │
│  and Managed Money (Trend/CTA, Fundamental, Macro)           │
│  • Pre-event COT z-score initialized books ([-0.85, +0.85])  │
│  • Weekly decisions with 4-week rolling memory & macro cues  │
│  • Anti-saturation delta hedgers + 10%/wk hedge roll-off     │
└───────────────────────────────┬──────────────────────────────┘
                                │ Desired group flows (Δq_t)
                                ▼
┌──────────────────────────────────────────────────────────────┐
│  Layer 1: Explicit Market Engine (src/engine/)               │
│  • 52-week seasonal distillate norms & exact conservation    │
│  • Crack-elastic distillate exports & Working-curve ECM      │
│  • VaR volatility stops (forced liquidation on vol spikes)   │
│  • Calibrated strictly on 2010–2021 (configs/engine_v2.yaml) │
└───────────────────────────────┬──────────────────────────────┘
                                │ Next weekly MarketState (s_{t+1})
                                ▼
   5-Family Evaluation (EMWM v2, Direct LLM, ARX, Chronos, RSSM)
           & 40-Scenario Two-Sided Layer 3 GP-UCB Search
```

### Key Components
- **`src/schemas.py` (Frozen Contracts):** Strict Pydantic v2 models (`MarketState`, `PolicyEvent`, `ChampionAction`, `TraderAction`, `RolloutResult`, `ChampionDossier`, `TraderPersonaConfig`) shared by every layer.
- **`src/llm/`:** Local Ollama / OpenAI-compatible client with within-week `ThreadPoolExecutor` concurrency, automatic 2-try Pydantic JSON repair, deterministic `--backend mock` mode, and a thread-safe WAL-mode SQLite disk cache (`data/cache/llm_cache_v2.sqlite` for v2; `llm_cache.sqlite` frozen for v1) with automatic `PRAGMA wal_checkpoint(TRUNCATE)` on close.
- **`src/engine/`:** Explicit Layer 1 v2 market engine with 52-week seasonal norms (`configs/seasonal_norms.yaml`), exact weekly US distillate mass conservation, crack-elastic exports, Working-curve crack ECM, hard refinery/storage bounds, and 99% VaR forced-liquidation stops (strictly calibrated on `2010–2021`; standalone `2022–2024` OOS: **75.5%** 1w WTI dir acc, `0.254` 1w crack corr, `<0.02σ` zero-shock seasonal drift across Q1–Q4).
- **`src/agents/` & `src/simulation/`:** Grounded 6-actor Layer 2A National Champions (positive-shock symmetry, fiscal breakeven gap, peer public stances, `export_redirect_intent`, anonymized index-100 framing), COT-initialized 6-persona Layer 2B Traders (4-week rolling state/action/PnL memory, VaR stop feedback, macro/term-structure cues), and the coupled rollout loop with `--no-dossiers`, `--no-constraints`, and `--no-seasonality` ablation switches.
- **`src/baselines/`:** Four competing baseline families returning the identical frozen `RolloutResult` contract: `arx_garch.py` (expanding + frozen 2010–2021), `direct_llm.py`, `chronos_baseline.py` (zero-shot `amazon/chronos-bolt-base` with `[p10, p50, p90]` quantiles in `data/cache/chronos_cache.json`), and `rssm_baseline.py` (compact action-conditioned ESN-MLP neural latent-state model trained strictly on `2010–2021`).
- **`src/exploration/` & `src/eval/`:** 40-scenario two-sided Layer 3 GP-UCB search (`ucb_search.py`), 5 automated Lucas-critique sanity checks (`sanity_checks.py`), 3-family Law-of-Total-Variance uncertainty decomposition with CRPS/NLL/Spearman/empirical coverage (`uncertainty.py`), and shared 5-family evaluation harness (`metrics.py`).
- **`scripts/run_v2.py`:** End-to-end Day 14 benchmark & paper-figure pipeline with hardware presets (`--preset 5090`, `--preset 5090-fast`, `--preset local`, `--backend mock`), automatic v1 → v2 comparison against frozen `reports/v1/v1_summary_v1.json`, and strict `<10s` `--from-cache` reproducibility.

---

## Current Build Status

| Stage | Status | Highlights |
| :--- | :---: | :--- |
| **Days 1–7 (v1):** Panel (`2010–2026`), Layer 1/2/3, 9 Events, 2 Models, `run_v1.py` | Done | Frozen v1 checkpoint in `reports/v1/` & `data/cache/llm_cache.sqlite` |
| **Day 8:** Within-Week Concurrency, Thread-Safe WAL Cache, v2 & RTX 5090 Profiles | Done | `ThreadPoolExecutor` in Layer 2A/2B, `max_tokens=220` / `num_ctx=4096` v2 profile (`llm_cache_v2.sqlite`), RTX 5090 presets |
| **Day 9:** Layer 1 v2: 52-Week Seasonality, Elastic Exports & Working-Curve Crack ECM | Done | `75.5%` 1w WTI dir acc, `0.254` 1w crack corr (vs. `0.026` v1), `<0.02σ` zero-shock drift across Q1–Q4 |
| **Day 10:** Layer 2B v2: COT-Initialized Books, Anti-Saturation Hedgers, Positive-Shock Symmetry | Done | `infer_initial_trader_positions`, 10%/wk hedge roll-off, `traders_v2.yaml`, `4/4 PASS` live `qwen2.5-7b-v2` sanity checks (`0` repairs) |
| **Day 11:** Layer 2A v2: JODI-Oil Say–Do Ground Truth & 6-Actor Champion Roster | Done | `download_jodi.py`, `champion_realized_deltas.yaml` (18 events × 6 actors), `eu_iea_bloc` & `india_asian_refiners` dossiers |
| **Day 12:** 3rd Model Family, 32B/70B Scale Profiles & Two-Sided 40-Scenario Layer 3 UCB | Done | `gemma2`/`mistral`/`qwen2.5-32b`/`llama3.3-70b` profiles; 40-scenario two-sided GP-UCB discovers upside squeezes & downside VaR crashes |
| **Day 13:** Chronos TSFM + Compact RSSM Baselines & 18 Golden Events | Done | `chronos_baseline.py` (disk-cached TSFM + fallback), `rssm_baseline.py` (`2010–2021` neural latent-state), 18 Golden Events (`10` pre-2025 + `8` post-cutoff) |
| **Day 14:** Full v2 Benchmark Pipeline (`run_v2.py`), Paper Figures & `<10s` Cache Replay | Done | `scripts/run_v2.py` + `--preset 5090`, Figs 1–3 + Table 1 (1A–1H: 5 families, 3 ablations, v1→v2, 32B scale, paired bootstrap/permutation significance, shock symmetry), CRPS/NLL/Spearman calibration, **68/68 tests green**, `<2s` `--from-cache` replay |

---

## Step-by-Step Tutorial: Running the Full v2 Benchmark on an RTX 5090 (32 GB VRAM)

Everything needed to run the full v2 benchmark (including `data/processed/weekly_panel.parquet`, calibrated `configs/engine_v2.yaml`, dossiers, all 18 Golden Events, and JODI realized deltas) is **already committed in this repository**. You do **not** need an EIA API key or to re-download any market data.

**What `--preset 5090` runs:**
- **18 Golden Events** (`10` pre-2025 Named + Anonymized + `8` strictly post-cutoff `2025–2026`)
- **3 local LLM families × 3 seeds** (`qwen2.5:7b`, `llama3.1:8b`, `gemma2:9b` with `max_workers=6`)
- **32B scale-test spot check** (`qwen2.5:32b` on all 8 post-cutoff `2025–2026` events)
- **All 3 v2 ablations** (`--no-dossiers`, `--no-constraints`, `--no-seasonality`)
- **All 5 model families** (`EMWM v2`, `Direct LLM`, `ARX/GARCH`, pretrained `Chronos TSFM`, `Compact RSSM`)
- **40-scenario two-sided Layer 3 GP-UCB** counterfactual fragility benchmark
- **Estimated total runtime on RTX 5090:** **~45–65 minutes** (or **~20–25 minutes** with `--preset 5090-fast` for 1 seed).
- **Disk space needed:** ~32 GB for the 4 Ollama models + ~200 MB for Chronos + ~50 MB for the SQLite cache.
- **Safe to pause & resume:** Every single LLM call is written immediately to `data/cache/llm_cache_v2.sqlite` and Chronos forecasts to `data/cache/chronos_cache.json`. If you hit `Ctrl+C`, simply re-run the exact same command and it will pick up where it left off with zero wasted compute.

### Step 1: Clone / Pull the Repo & Sync Python Dependencies (`uv` + Chronos TSFM)

1. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it yet:
   - **Linux / WSL:**
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
   - **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
2. Pull the latest code and install all dependencies **including PyTorch + Chronos (`--extra tsfm`)**:
   ```bash
   git pull origin main
   cd energy_market_world_model
   uv sync --extra tsfm
   ```
   > **Note on RTX 5090 (Blackwell `sm_120`) + PyTorch:** `chronos_baseline.py` automatically runs `amazon/chronos-bolt-base` on CUDA if supported and cleanly falls back to CPU if the installed PyTorch wheel predates CUDA 12.8 (`sm_120`). Even on CPU, forecasting all 18 events takes only ~20–30 seconds, so no custom PyTorch build is required.
3. Verify the offline test suite passes (should take ~8–15 seconds, **68/68 passed**):
   ```bash
   uv run pytest -v
   ```

### Step 2: Install & Start Ollama Configured for the RTX 5090

1. Install [Ollama](https://ollama.com/download) if not already installed.
2. **Stop any existing background Ollama process** so our 4-slot parallel settings take effect:
   - **Linux:** `sudo systemctl stop ollama 2>/dev/null || pkill ollama || true`
   - **Windows:** Quit the Ollama icon in the system tray (bottom-right taskbar).
3. Start Ollama in **Terminal 1** with **4 parallel request slots**, **4096 context length**, and quantized KV cache (leaves plenty of VRAM for 7B–9B at 4× parallel AND guarantees `qwen2.5:32b` stays **100% in 32 GB VRAM** with zero CPU offloading):
   - **Linux / WSL / macOS:**
     ```bash
     OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
     ```
   - **Windows (PowerShell):**
     ```powershell
     $env:OLLAMA_NUM_PARALLEL="4"
     $env:OLLAMA_CONTEXT_LENGTH="4096"
     $env:OLLAMA_FLASH_ATTENTION="1"
     $env:OLLAMA_KV_CACHE_TYPE="q8_0"
     ollama serve
     ```
   Leave **Terminal 1** running and open a **second terminal** (`Terminal 2`) in `energy_market_world_model/` for Steps 3–7.

### Step 3: Pull the 4 Required Ollama Models

In **Terminal 2**:
```bash
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull gemma2:9b
ollama pull qwen2.5:32b
```
Verify all 4 models are listed:
```bash
ollama list
```

### Step 4: Quick 2–3 Minute All-4-Models Smoke Test (Before the Full Sweep)

Before running the ~55–75 minute sweep, confirm parallel Ollama throughput, strict JSON compliance (especially `gemma2:9b`), **`100% GPU`** placement for `qwen2.5:32b`, and all **5 v2 Lucas-critique behavioral sanity checks** (including `positive_shock_symmetry` with all 6 champions + `traders_v2.yaml`) across **all 4 models**:
```bash
# 1. Parallel throughput & schema-compliance check (~15s on RTX 5090)
uv run python scripts/benchmark_throughput.py --v2-model qwen2.5-7b-5090 --horizon 4 --skip-baseline --save-to-v2-cache

# 2. All 5 v2 Lucas-critique sanity checks across ALL 4 models (~2-3 min on RTX 5090; expect 5/5 PASS & 0 repairs each)
uv run python -m src.eval.sanity_checks --models qwen2.5-7b-5090 llama3.1-8b-5090 gemma2-9b-5090 qwen2.5-32b-5090 --v2 --horizon 2 --stem sanity_checks_v2_5090

# 3. Immediately after the command above finishes (while qwen2.5:32b is still loaded), confirm 100% GPU VRAM (0% CPU):
ollama ps
```
Confirm every model shows `Overall: PASS (5/5)` with `0` (or near-zero) repairs and `ollama ps` lists `100% GPU` for `qwen2.5:32b`. If `qwen2.5:32b` shows any CPU split, lower `OLLAMA_NUM_PARALLEL=2` in Terminal 1 and restart Ollama.

### Step 5: Run the Full v2 Benchmark Sweep

Run the full paper preset (strictly batched model-outer so each model loads into VRAM once; Chronos runs first in the opening ~20s so any HuggingFace/PyTorch issue surfaces immediately):
```bash
uv run python scripts/run_v2.py --preset 5090
```
*(Optional faster fallback if short on time — single seed instead of 3 seeds, ~20–25 minutes:)*
```bash
uv run python scripts/run_v2.py --preset 5090-fast
```

Watch the logs — you will see:
1. `=== Step 1: Non-LLM baselines (ARX/GARCH, Compact RSSM, Chronos) ===` — verify it prints `Chronos resolved backend: chronos:amazon/chronos-bolt-base` (not `chronos_fallback`).
2. `=== Model batch 1/4: qwen2.5-7b-5090 ===` (events + memorization audit + 3 ablations + 40-scenario UCB)
3. `=== Model batch 2/4: llama3.1-8b-5090 ===` (events + 40-scenario UCB)
4. `=== Model batch 3/4: gemma2-9b-5090 ===` (events + 40-scenario UCB)
5. `=== Model batch 4/4 (Scale Spot-Check): qwen2.5-32b-5090 ===` (8 post-cutoff `2025–2026` events)
6. Generation of all paper figures & tables in `reports/v2/` + automatic SQLite WAL checkpoint on exit.

### Step 6: Verify the Reproducibility Gate (`--from-cache`, `<10s`, `0` API Calls)

Immediately after Step 5 finishes, run the strict cache-only replay check:
```bash
uv run python scripts/run_v2.py --from-cache
```
Verify all 4 checks in the printed summary:
1. `Total elapsed` is **`<10s`** (typically `~2–5s`).
2. Every model in `LLM Cache Stats` has **`api_calls: 0`** and **`cache_misses: 0`**.
3. `Chronos Backend` in `reports/v2/v2_report_v2.md` is **`chronos:amazon/chronos-bolt-base`**.
4. `uv run pytest -v` still passes **68/68**.

### Step 7: What to Commit & Push to the Repo (and How to Hand Off the SQLite Cache)

#### A. Files to Commit & Push via Git
Commit **all generated v2 reports/figures** and the **tiny Chronos forecast cache** (already whitelisted in `.gitignore`):
- `reports/v2/` — specifically:
  - `fig1_trajectories_v2.png`
  - `fig2_cot_flows_and_say_do_v2.png`
  - `fig3_uncertainty_and_ucb_v2.png`
  - `ucb_discovery_curve_v2.png`
  - `table1_benchmark_and_ablations_v2.md` & `table1_benchmark_and_ablations_v2.csv`
  - `table_say_do_v2.md`
  - `ucb_exploration_v2.md` & `ucb_exploration_v2.json`
  - `v2_summary_v2.json`
  - `rollouts_v2.json` (full raw weekly trajectories + champion reflections & trader rationales)
  - `v2_report_v2.md`
  - `last_run_manifest.json`
  - `sanity_checks_v2_5090_*.md` & `sanity_checks_v2_5090_*.json`
- `data/cache/chronos_cache.json` (~15 KB — lets laptops without PyTorch replay the exact real Chronos forecasts via `--from-cache`)

Run:
```bash
git status
git add reports/v2/ data/cache/chronos_cache.json
git commit -m "Add RTX 5090 v2 benchmark results, paper figures, and Chronos cache"
git push origin main
```

#### B. Files NOT to Commit (Already Gitignored)
- `data/cache/llm_cache_v2.sqlite` (and any `*-wal`, `*-shm`, or `*_mock*` files) — stays out of git because full 3-seed SQLite caches are ~35–55 MB.
- `.venv/`, `.env`, `data/raw/`.

#### C. Handing Off `data/cache/llm_cache_v2.sqlite` (So Any Laptop Can Run `--from-cache`)
Because `run_v2.py` automatically runs `PRAGMA wal_checkpoint(TRUNCATE)` on exit, `data/cache/llm_cache_v2.sqlite` is completely self-contained (you do **not** need to send `-wal` or `-shm` sidecar files). JSON inside SQLite compresses ~5–8× (~45 MB → ~7–10 MB):
- **Linux / macOS:**
  ```bash
  ls -lh data/cache/llm_cache_v2.sqlite
  gzip -k data/cache/llm_cache_v2.sqlite
  # Share: data/cache/llm_cache_v2.sqlite.gz (Google Drive / Discord / AirDrop / SCP)
  ```
- **Windows (PowerShell):**
  ```powershell
  Compress-Archive -Path data/cache/llm_cache_v2.sqlite -DestinationPath llm_cache_v2.sqlite.zip
  # Share: llm_cache_v2.sqlite.zip
  ```

**On the receiving Mac/laptop afterward:**
```bash
git pull origin main
gunzip -c llm_cache_v2.sqlite.gz > data/cache/llm_cache_v2.sqlite   # or unzip into data/cache/
uv run python scripts/run_v2.py --from-cache                       # regenerates all v2 figures & tables in <5s, 0 API calls!
```

---

## Repository Layout

```text
energy_market_world_model/
├── pyproject.toml                  # uv project & dependencies (+ optional [tsfm] extra)
├── configs/
│   ├── models.yaml                 # Local Ollama (v1, v2, 5090, 32B) + API + mock profiles
│   ├── engine.yaml                 # Frozen v1 Layer 1 parameters
│   ├── engine_v2.yaml              # Calibrated v2 Layer 1 parameters (2010–2021)
│   ├── seasonal_norms.yaml         # 52-week smoothed seasonal reference profiles (2010–2021)
│   ├── traders.yaml                # Frozen v1 6-persona COT trader specs
│   └── traders_v2.yaml             # v2 anti-saturation COT trader specs
├── data/
│   ├── raw/                        # Untouched EIA / CFTC downloads (gitignored)
│   ├── cache/
│   │   ├── chronos_cache.json      # Committed zero-shot Chronos forecast cache (~15 KB)
│   │   ├── llm_cache.sqlite        # Frozen v1 SQLite LLM cache (gitignored)
│   │   └── llm_cache_v2.sqlite     # v2 SQLite LLM cache (gitignored; hand off compressed)
│   ├── processed/
│   │   ├── weekly_panel.parquet    # 2010–2026 zero-lookahead weekly market panel (860 rows)
│   │   └── champion_realized_deltas.yaml # Post-event JODI/IEA ground truth (evaluation-only)
│   ├── events/
│   │   └── golden_events.yaml      # 18 curated events (10 pre-2025 + 8 post-cutoff 2025–2026)
│   └── dossiers/                   # Time-stamped pre-event dossiers for 6 National Champions
├── scripts/
│   ├── download_eia.py             # EIA weekly petroleum API v2 / XLS downloader
│   ├── download_cftc.py            # CFTC Disaggregated COT annual ZIP downloader
│   ├── download_jodi.py            # JODI-Oil / audited realized Say-Do delta builder
│   ├── build_panel.py              # Zero-lookahead panel builder & schema verifier
│   ├── benchmark_throughput.py     # Within-week parallel Ollama throughput verifier
│   ├── run_v1.py                   # Frozen v1 end-to-end benchmark & figure generator
│   └── run_v2.py                   # Full v2 5-family benchmark, presets & paper-figure generator
├── src/
│   ├── schemas.py                  # FROZEN Pydantic contracts
│   ├── llm/                        # client.py + thread-safe WAL cache.py
│   ├── engine/                     # market_engine.py + calibrate.py
│   ├── agents/                     # champions.py + traders.py
│   ├── simulation/                 # rollout.py
│   ├── baselines/                  # arx_garch.py + direct_llm.py + chronos_baseline.py + rssm_baseline.py
│   ├── exploration/                # ucb_search.py (24-grid v1 & 40-grid two-sided v2)
│   └── eval/                       # metrics.py + sanity_checks.py + uncertainty.py
├── tests/                          # 68 pytest tests (schemas, data, llm, engine, leakage, v1/v2 e2e)
└── reports/
    ├── v1/                         # Frozen v1 figures, tables & v1_summary_v1.json
    └── v2/                         # v2 paper figures, tables, reports & last_run_manifest.json
```

---

## Local Dev Quickstart (Data Rebuild, Calibration & Spot Checks)

Most contributors do **not** need to rebuild the market panel since `data/processed/weekly_panel.parquet` is committed. If you want to refresh raw EIA/CFTC data or run targeted local spot checks:

### 1. Rebuild the weekly market panel (optional — requires free EIA API key)
Get a free instant API key from [eia.gov/opendata/register.php](https://www.eia.gov/opendata/register.php) and put it in `.env` (gitignored):
```bash
echo 'EIA_API_KEY="your_key_here"' > .env
uv run python scripts/download_eia.py
uv run python scripts/download_cftc.py
uv run python scripts/build_panel.py
```
This enforces strict publication-lag alignment (EIA Weekly Petroleum Status Report lagged 5 days to Wednesday release; CFTC Tuesday positions lagged 3 days to Friday afternoon release).

### 2. Run Calibration, Single-Event Rollouts & Mock v2 Sweep
```bash
# Re-calibrate Layer 1 v2 strictly on 2010–2021
uv run python -m src.engine.calibrate --v2

# Fast deterministic 3-family mock v2 sweep across all 18 events (<15s, no Ollama needed)
uv run python scripts/run_v2.py --backend mock

# Single-event 5-family comparison (EMWM v2, Direct LLM, ARX/GARCH, Chronos, RSSM)
uv run python -m src.eval.metrics --event-id 2025_06_israel_iran_hormuz_risk --backend mock --v2
uv run python -m src.eval.metrics --event-id 2025_06_israel_iran_hormuz_risk --model qwen2.5-7b-v2 --v2

# Local Apple M4 16GB Ollama server (3 parallel slots)
OLLAMA_NUM_PARALLEL=3 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
uv run python scripts/run_v2.py --preset local
```

---

## Engineering & Scientific Ground Rules

1. **Do not modify `src/schemas.py` without coordinating** — all layers and tests depend on these frozen Pydantic contracts.
2. **Strict anti-leakage:** Never tune prompts, dossiers, or Layer 1 parameters by looking at **2025–2026** test outcomes. All calibration and prompt tuning happens strictly on `2010–2021` (Layer 1) and balanced pre-2025 `dev_pre2025` events.
3. **Keep large/local files out of git:** `data/raw/`, `data/cache/*.sqlite`, and `.env` are gitignored; `data/cache/chronos_cache.json` and `reports/v2/` are committed.
4. **Always run `uv run pytest -v` before opening a PR or pushing.**

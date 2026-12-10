# Energy Market World Model — v2 Benchmark Report (`mock`)

- **Generated (UTC):** `2026-12-10T07:27:18.503245+00:00` | **Elapsed:** `1.73s`
- **Core Models:** `mock, mock-alt, mock-third` | **Scale Model:** `mock-alt`
- **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks | **Chronos:** `chronos_fallback:local_damped`
- **LLM Cache Stats:** `{"mock": {"cache_hits": 9646, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "mock-alt": {"cache_hits": 6388, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "mock-third": {"cache_hits": 6382, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}}`

## Generated v2 Paper Artifacts

1. **Fig 1 (v2) — 5-Family Trajectory Comparison:** `fig1_trajectories_mock.png`
2. **Fig 2 (v2) — CFTC COT Flows & Quantitative JODI Say–Do:** `fig2_cot_flows_and_say_do_mock.png` + `table_say_do_mock.md`
3. **Table 1 (v2) — Full Benchmark, Ablations, v1→v2 & Scaling:** `table1_benchmark_and_ablations_mock.md` (`table1_benchmark_and_ablations_mock.csv`)
4. **Fig 3 (v2) — 3-Model Epistemic Calibration & Two-Sided UCB Landscape:** `fig3_uncertainty_and_ucb_mock.png`

## Day 14 Quantitative Target Scorecard

| Target Dimension | Measured v2 Value | Reference / Baseline | Status |
| :--- | :--- | :--- | :---: |
| **COT Flow Realism** | MM `-0.019`, Prod `-0.267` | ARX MM `-0.036`, Prod `-0.033` | CHECK |
| **Quantitative Say–Do (JODI)** | Full MAE `0.290` | `--no-dossiers` MAE `0.307` | PASS |
| **Post-Cutoff 2025–26 RMSE** | WTI `$12.60`, Crack `$12.86` (beats `0/4` WTI, `1/4` Crack) | Direct `$9.79`/`$10.75`, ARX `$9.88`, Chronos `$9.13`, Neural Latent `$10.97` | CHECK |
| **3-Model Epistemic Calibration** | `r=+0.080`, `ρ=+0.230`, CRPS `8.523`, Cov `±1σ=9.0%` / `±2σ=17.4%` | Target `r > 0` or `ρ > 0` (v1 was `-0.44`) | PASS |
| **Two-Sided 40-Grid UCB** | AUC `0.484`, Upside `2/2`, Downside `2/2` | Naive `0.549`, Random `0.188` | CHECK |

## 3-Model Uncertainty Calibration Summary

- **Events paired with ground truth:** `18`
- **EMWM v2 Mean Epistemic / Stat Std (WTI):** `0.7657` / `1.1252` $/bbl
- **EMWM v2 WTI Epistemic vs. RMSE:** Pearson `r = 0.0801` | Spearman `ρ = 0.2301`
- **EMWM v2 WTI Total Unc. vs. RMSE:** Pearson `r = 0.0004` | Spearman `ρ = 0.1455`
- **EMWM v2 WTI Probabilistic Calibration:** CRPS = `8.5229` $/bbl | NLL = `82.5756` | Empirical Coverage `±1σ` = `9.0%`, `±2σ` = `17.4%`
- **EMWM v2 Crack Spread Calibration:** Epist `r = 0.2391`, `ρ = 0.6367` | CRPS = `9.8891` $/bbl | NLL = `44.6103` | Coverage `±1σ` = `13.9%`, `±2σ` = `29.2%`
- **Direct LLM Mean Epistemic / Stat Std (WTI):** `0.0` / `0.6491` $/bbl | `r(epist)=None` | `ρ(epist)=None` | CRPS = `7.2101`

## Layer 3 Two-Sided 40-Scenario UCB Exploration Summary

- **UCB Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `0.0%` / `50.0%` / `75.0%` / `100.0%` / `0.484`
- **Naive Largest-Shock Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `27.5%` / `50.0%` / `78.0%` / `100.0%` / `0.549`
- **Random Selection Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `7.0%` / `14.0%` / `27.0%` / `40.0%` / `0.188`
- **Downside Top-2 Recall @ 8:** UCB = `100.0%` vs. Naive = `0.0%` vs. Random = `16.0%`
- **Two-Sided Discovery (@ Budget):** Upside Top-2 Found = `2/2` | Downside Top-2 Found = `2/2` | Both Sides = `True`

# Table 1 (v2): 5-Family Benchmark, Memorization Audit, Ablations & v1→v2 Progression (`mock`)

- **Generated (UTC):** `2026-12-10T07:27:18.503245+00:00`
- **Core Models:** `mock, mock-alt, mock-third` | **Scale Model:** `mock-alt` | **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks
- **Golden Events:** `18` total (`10` pre-2025 dev + `8` strictly post-cutoff 2025–2026)
- **Chronos Backend:** `chronos_fallback:local_damped`

## 1A. Main 5-Family Model Benchmark (All Events vs. Pre-2025 vs. Post-Cutoff 2025–2026)

| Model / Variant | Split | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Gap | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (3-Model Ensemble)** | All Events | 18 | $10.04 | $12.18 | 51.4% | 44.4% | -0.019 | -0.034 | 0.086 | 0.208 |
| **Full EMWM v2 (3-Model Ensemble)** | Pre-2025 Dev | 10 | $7.99 | $11.64 | 57.5% | 70.0% | -0.019 | -0.026 | 0.084 | 0.224 |
| **Full EMWM v2 (3-Model Ensemble)** | Post-Cutoff 2025–26 | 8 | $12.60 | $12.86 | 43.8% | 12.5% | -0.018 | -0.043 | 0.088 | 0.187 |
| Full EMWM v2 (`mock`) | All Events | 18 | $10.11 | $11.96 | 50.0% | 38.9% | -0.073 | -0.038 | 0.072 | 0.235 |
| Full EMWM v2 (`mock`) | Pre-2025 Dev | 10 | $8.16 | $11.69 | 55.0% | 60.0% | -0.077 | -0.079 | 0.070 | 0.268 |
| Full EMWM v2 (`mock`) | Post-Cutoff 2025–26 | 8 | $12.54 | $12.30 | 43.8% | 12.5% | -0.069 | +0.012 | 0.074 | 0.194 |
| Full EMWM v2 (`mock-alt`) | All Events | 18 | $9.96 | $12.22 | 48.6% | 38.9% | +0.019 | +0.033 | 0.097 | 0.229 |
| Full EMWM v2 (`mock-alt`) | Pre-2025 Dev | 10 | $7.88 | $11.51 | 55.0% | 60.0% | +0.044 | +0.057 | 0.097 | 0.232 |
| Full EMWM v2 (`mock-alt`) | Post-Cutoff 2025–26 | 8 | $12.54 | $13.10 | 40.6% | 12.5% | -0.012 | +0.003 | 0.097 | 0.224 |
| Full EMWM v2 (`mock-third`) | All Events | 18 | $10.11 | $12.48 | 54.9% | 44.4% | -0.015 | -0.066 | 0.089 | 0.256 |
| Full EMWM v2 (`mock-third`) | Pre-2025 Dev | 10 | $8.02 | $11.79 | 61.3% | 70.0% | +0.008 | -0.055 | 0.086 | 0.273 |
| Full EMWM v2 (`mock-third`) | Post-Cutoff 2025–26 | 8 | $12.72 | $13.33 | 46.9% | 12.5% | -0.043 | -0.081 | 0.092 | 0.234 |
| Direct LLM (Ensemble) | All Events | 18 | $8.30 | $11.12 | 50.7% | 50.0% | n/a | n/a | n/a | n/a |
| Direct LLM (Ensemble) | Pre-2025 Dev | 10 | $7.11 | $11.41 | 51.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (Ensemble) | Post-Cutoff 2025–26 | 8 | $9.79 | $10.75 | 50.0% | 25.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock`) | All Events | 18 | $8.30 | $11.12 | 50.7% | 50.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock`) | Pre-2025 Dev | 10 | $7.11 | $11.41 | 51.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock`) | Post-Cutoff 2025–26 | 8 | $9.79 | $10.75 | 50.0% | 25.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-alt`) | All Events | 18 | $8.30 | $11.12 | 50.7% | 50.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-alt`) | Pre-2025 Dev | 10 | $7.11 | $11.41 | 51.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-alt`) | Post-Cutoff 2025–26 | 8 | $9.79 | $10.75 | 50.0% | 25.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-third`) | All Events | 18 | $8.30 | $11.12 | 50.7% | 50.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-third`) | Pre-2025 Dev | 10 | $7.11 | $11.41 | 51.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-third`) | Post-Cutoff 2025–26 | 8 | $9.79 | $10.75 | 50.0% | 25.0% | n/a | n/a | n/a | n/a |
| Classical ARX/GARCH (Expanding) | All Events | 18 | $8.20 | $11.12 | 51.4% | 61.1% | -0.036 | +0.043 | n/a | n/a |
| Classical ARX/GARCH (Expanding) | Pre-2025 Dev | 10 | $6.85 | $11.08 | 52.5% | 80.0% | -0.068 | +0.006 | n/a | n/a |
| Classical ARX/GARCH (Expanding) | Post-Cutoff 2025–26 | 8 | $9.88 | $11.17 | 50.0% | 37.5% | +0.003 | +0.090 | n/a | n/a |
| Classical ARX/GARCH (Frozen 2010–2021) | All Events | 18 | $8.44 | $10.75 | 47.9% | 50.0% | -0.048 | +0.036 | n/a | n/a |
| Classical ARX/GARCH (Frozen 2010–2021) | Pre-2025 Dev | 10 | $7.03 | $10.81 | 45.0% | 60.0% | -0.069 | +0.007 | n/a | n/a |
| Classical ARX/GARCH (Frozen 2010–2021) | Post-Cutoff 2025–26 | 8 | $10.19 | $10.67 | 51.6% | 37.5% | -0.021 | +0.073 | n/a | n/a |
| Chronos TSFM (`chronos_fallback:local_damped`) | All Events | 18 | $8.15 | $11.58 | 48.6% | 50.0% | n/a | n/a | n/a | n/a |
| Chronos TSFM (`chronos_fallback:local_damped`) | Pre-2025 Dev | 10 | $7.37 | $11.75 | 50.0% | 40.0% | n/a | n/a | n/a | n/a |
| Chronos TSFM (`chronos_fallback:local_damped`) | Post-Cutoff 2025–26 | 8 | $9.13 | $11.37 | 46.9% | 62.5% | n/a | n/a | n/a | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | All Events | 18 | $9.28 | $12.91 | 50.7% | 27.8% | -0.036 | -0.003 | n/a | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | Pre-2025 Dev | 10 | $7.94 | $11.48 | 51.2% | 30.0% | -0.041 | -0.020 | n/a | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | Post-Cutoff 2025–26 | 8 | $10.97 | $14.70 | 50.0% | 25.0% | -0.030 | +0.018 | n/a | n/a |
| Ablation: `--no-dossiers` (`mock`, seed=0) | All Events | 18 | $10.39 | $13.04 | 53.5% | 33.3% | -0.080 | -0.060 | 0.076 | 0.307 |
| Ablation: `--no-dossiers` (`mock`, seed=0) | Pre-2025 Dev | 10 | $8.18 | $11.51 | 57.5% | 50.0% | +0.009 | -0.048 | 0.079 | 0.331 |
| Ablation: `--no-dossiers` (`mock`, seed=0) | Post-Cutoff 2025–26 | 8 | $13.15 | $14.96 | 48.4% | 12.5% | -0.192 | -0.075 | 0.073 | 0.278 |
| Ablation: `--no-constraints` (`mock`, seed=0) | All Events | 18 | $11.33 | $11.88 | 48.6% | 27.8% | +0.113 | +0.035 | 0.075 | 0.300 |
| Ablation: `--no-constraints` (`mock`, seed=0) | Pre-2025 Dev | 10 | $10.54 | $11.69 | 55.0% | 40.0% | -0.030 | -0.010 | 0.076 | 0.330 |
| Ablation: `--no-constraints` (`mock`, seed=0) | Post-Cutoff 2025–26 | 8 | $12.31 | $12.11 | 40.6% | 12.5% | +0.290 | +0.091 | 0.075 | 0.262 |
| Ablation: `--no-seasonality` (`mock`, seed=0) | All Events | 18 | $10.20 | $11.55 | 51.4% | 33.3% | +0.063 | -0.029 | 0.073 | 0.272 |
| Ablation: `--no-seasonality` (`mock`, seed=0) | Pre-2025 Dev | 10 | $8.29 | $11.78 | 56.2% | 50.0% | +0.062 | +0.034 | 0.071 | 0.268 |
| Ablation: `--no-seasonality` (`mock`, seed=0) | Post-Cutoff 2025–26 | 8 | $12.57 | $11.27 | 45.3% | 12.5% | +0.064 | -0.108 | 0.075 | 0.277 |

## 1B. Named vs. Anonymized Memorization Audit (Pre-2025 Events, All Models, `seed=0` Parity)

| Architecture / Model | Named WTI RMSE | Anon WTI RMSE | Δ WTI (Anon − Named) | Named Crack RMSE | Anon Crack RMSE | Δ Crack | Named 8w Dir | Anon 8w Dir |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (Ensemble)** | $7.93 | $8.05 | +0.12 | $11.80 | $11.89 | +0.10 | 70.0% | 60.0% |
| Full EMWM v2 (`mock`) | $8.16 | $8.38 | +0.21 | $11.75 | $11.96 | +0.21 | 40.0% | 50.0% |
| Full EMWM v2 (`mock-alt`) | $7.77 | $8.02 | +0.25 | $11.55 | $11.98 | +0.43 | 60.0% | 50.0% |
| Full EMWM v2 (`mock-third`) | $8.29 | $7.91 | -0.38 | $12.36 | $11.88 | -0.48 | 60.0% | 60.0% |
| Direct LLM Baseline (Ensemble) | $7.18 | $7.18 | +0.00 | $11.40 | $10.99 | -0.41 | 70.0% | 70.0% |
| Direct LLM (`mock`) | $7.18 | $7.18 | +0.00 | $11.40 | $10.99 | -0.41 | 70.0% | 70.0% |
| Direct LLM (`mock-alt`) | $7.18 | $7.18 | +0.00 | $11.40 | $10.99 | -0.41 | 70.0% | 70.0% |
| Direct LLM (`mock-third`) | $7.18 | $7.18 | +0.00 | $11.40 | $10.99 | -0.41 | 70.0% | 70.0% |

## 1C. v2 Grounding, Constraint & Seasonality Ablation Progression (`mock`, `seed=0` Parity)

| Variant | Split | WTI RMSE | Δ WTI vs. Full | Crack RMSE | Δ Crack vs. Full | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (Grounded + Constrained + Seasonal, seed=0)** | All 18 Events | $10.08 | +0.00 | $12.03 | +0.00 | -0.055 | 0.290 |
| Ablation: `--no-dossiers` | All 18 Events | $10.39 | +0.30 | $13.04 | +1.02 | -0.060 | 0.307 |
| Ablation: `--no-constraints` | All 18 Events | $11.33 | +1.24 | $11.88 | -0.15 | +0.035 | 0.300 |
| Ablation: `--no-seasonality` | All 18 Events | $10.20 | +0.11 | $11.55 | -0.47 | -0.029 | 0.272 |
| **Full EMWM v2 (Grounded + Constrained + Seasonal, seed=0)** | Post-Cutoff 2025–26 (N=8) | $12.48 | +0.00 | $12.37 | +0.00 | -0.097 | 0.296 |
| Ablation: `--no-dossiers` | Post-Cutoff 2025–26 (N=8) | $13.15 | +0.67 | $14.96 | +2.59 | -0.075 | 0.278 |
| Ablation: `--no-constraints` | Post-Cutoff 2025–26 (N=8) | $12.31 | -0.16 | $12.11 | -0.26 | +0.091 | 0.262 |
| Ablation: `--no-seasonality` | Post-Cutoff 2025–26 (N=8) | $12.57 | +0.09 | $11.27 | -1.10 | -0.108 | 0.277 |

## 1D. v1 → v2 Upgrade Progression (Shared 9-Event Core vs. Full 18-Event v2)

| Benchmark Split | System | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared Core (All) | v1 Frozen Checkpoint (2-Model) | 9 | $9.35 | $14.80 | 66.7% | 33.3% | +0.265 | +0.130 | n/a |
| Shared Core (All) | **v2 Full Stack (Ensemble)** | 9 | $10.90 | $17.20 | 48.6% | 22.2% | +0.118 | +0.057 | 0.183 |
| Shared Core (Pre-2025) | v1 Frozen Checkpoint (2-Model) | 4 | $5.57 | $21.46 | 68.8% | 75.0% | +0.330 | +0.204 | n/a |
| Shared Core (Pre-2025) | **v2 Full Stack (Ensemble)** | 4 | $7.72 | $23.05 | 53.1% | 25.0% | +0.197 | +0.188 | 0.183 |
| Shared Core (Post-Cutoff) | v1 Frozen Checkpoint (2-Model) | 5 | $12.37 | $9.48 | 65.0% | 0.0% | +0.212 | +0.070 | n/a |
| Shared Core (Post-Cutoff) | **v2 Full Stack (Ensemble)** | 5 | $13.45 | $12.52 | 45.0% | 20.0% | +0.054 | -0.047 | 0.183 |
| Full v2 Catalog (All 18) | **v2 Full Stack (Ensemble)** | 18 | $10.04 | $12.18 | 51.4% | 44.4% | -0.019 | -0.034 | 0.208 |
| Full v2 Catalog (Post-Cutoff 8) | **v2 Full Stack (Ensemble)** | 8 | $12.60 | $12.86 | 43.8% | 12.5% | -0.018 | -0.043 | 0.187 |

## 1E. Model-Scale Comparison: 7B/8B/9B vs. `mock-alt` (Post-Cutoff N=8)

| Model / Scale Tier | Architecture | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3-Model Ensemble (7B–9B)** | Full EMWM v2 | 8 | $12.60 | $12.86 | 43.8% | 12.5% | -0.043 | 0.187 |
| `mock` | Full EMWM v2 | 8 | $12.54 | $12.30 | 43.8% | 12.5% | +0.012 | 0.194 |
| `mock-alt` | Full EMWM v2 | 8 | $12.54 | $13.10 | 40.6% | 12.5% | +0.003 | 0.224 |
| `mock-third` | Full EMWM v2 | 8 | $12.72 | $13.33 | 46.9% | 12.5% | -0.081 | 0.234 |
| **`mock-alt` (Large Scale)** | Full EMWM v2 | 8 | $12.54 | $13.10 | 40.6% | 12.5% | +0.003 | 0.224 |
| `mock` | Direct LLM | 8 | $9.79 | $10.75 | 50.0% | 25.0% | n/a | n/a |
| `mock-alt` (Large Scale) | Direct LLM | 8 | $9.79 | $10.75 | 50.0% | 25.0% | n/a | n/a |

## 1F. Per-Event WTI & ULSD Crack-Spread 8-Week RMSE Breakdown (All 5 Model Families)

| Event ID | Split | Shock | EMWM v2 WTI | Chronos WTI | RSSM WTI | Direct WTI | ARX WTI | EMWM v2 Crack | Chronos Crack | ARX Crack | Epist Std | Stat Std |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2018_05_us_iran_jcpoa_withdrawal` | Pre-2025 | -1.00 | $3.72 | $3.16 | $3.56 | $3.77 | $3.15 | $2.52 | $3.16 | $3.01 | $0.26 | $0.87 |
| `2019_09_abqaiq_khurais_attack` | Pre-2025 | -2.00 | $5.93 | $2.04 | $2.06 | $4.93 | $3.88 | $1.25 | $3.97 | $2.10 | $0.37 | $0.58 |
| `2020_03_opec_price_war` | Pre-2025 | +2.50 | $25.57 | $28.24 | $28.62 | $23.09 | $22.07 | $8.33 | $5.82 | $8.88 | $0.32 | $0.57 |
| `2021_07_opec_400kbd_unwind` | Pre-2025 | +0.40 | $3.50 | $5.68 | $3.89 | $3.67 | $3.41 | $1.01 | $3.22 | $2.74 | $0.24 | $0.62 |
| `2021_11_us_spr_50mbbl_release` | Pre-2025 | +0.50 | $6.74 | $8.78 | $5.55 | $6.41 | $5.30 | $3.67 | $2.54 | $3.69 | $0.60 | $0.82 |
| `2022_03_us_spr_release` | Pre-2025 | +1.00 | $7.85 | $6.81 | $16.82 | $7.24 | $9.37 | $40.28 | $32.74 | $31.17 | $1.17 | $1.41 |
| `2022_10_opec_2mbd_cut` | Pre-2025 | -1.10 | $4.85 | $5.51 | $6.16 | $5.32 | $7.94 | $35.58 | $35.66 | $30.97 | $1.58 | $1.82 |
| `2023_02_eu_ru_diesel_ban` | Pre-2025 | -1.10 | $8.89 | $4.54 | $6.07 | $5.92 | $3.23 | $9.49 | $13.50 | $10.79 | $1.11 | $1.30 |
| `2023_06_saudi_1mbd_voluntary_cut` | Pre-2025 | -1.00 | $3.54 | $4.12 | $2.66 | $3.22 | $3.99 | $7.44 | $8.51 | $4.93 | $1.07 | $1.35 |
| `2023_09_ru_diesel_ban` | Pre-2025 | -0.90 | $9.29 | $4.84 | $3.98 | $7.49 | $6.17 | $6.83 | $8.41 | $12.54 | $0.40 | $1.32 |
| `2025_01_us_ru_shadow_sanctions` | Post-2025 | -0.80 | $7.80 | $3.58 | $2.26 | $6.15 | $5.42 | $2.99 | $6.76 | $3.80 | $0.48 | $0.94 |
| `2025_04_opec_accelerated_unwind` | Post-2025 | +0.41 | $10.11 | $5.62 | $11.68 | $6.41 | $6.38 | $1.95 | $0.92 | $0.78 | $0.97 | $1.03 |
| `2025_06_israel_iran_hormuz_risk` | Post-2025 | -1.00 | $6.27 | $4.29 | $3.67 | $3.89 | $3.88 | $7.39 | $8.90 | $6.19 | $0.99 | $1.01 |
| `2025_08_opec_547kbd_final_unwind` | Post-2025 | +0.55 | $7.61 | $4.66 | $8.59 | $3.67 | $4.22 | $3.20 | $1.78 | $3.27 | $0.33 | $1.74 |
| `2025_10_us_rosneft_lukoil_sanctions` | Post-2025 | -1.20 | $4.60 | $1.15 | $1.46 | $1.39 | $1.02 | $8.27 | $8.18 | $6.07 | $0.46 | $0.70 |
| `2026_03_opec_resume_unwind` | Post-2025 | +0.21 | $27.47 | $30.50 | $24.31 | $30.62 | $31.32 | $34.76 | $29.23 | $23.90 | $0.72 | $0.71 |
| `2026_06_eu_shadow_fleet_package` | Post-2025 | -0.70 | $19.64 | $18.07 | $18.86 | $15.50 | $14.60 | $29.71 | $22.80 | $23.68 | $0.77 | $1.33 |
| `2026_09_us_sanctioning_ru_iran_act` | Post-2025 | -1.50 | $17.25 | $5.18 | $16.92 | $10.64 | $12.24 | $14.61 | $12.35 | $21.68 | $1.94 | $2.13 |

## 1G. Robustness, Ex-Outlier Sensitivity & Paired Statistical Significance (`EMWM v2` vs. Baselines)

- **Ex-Outlier Split:** `16/18` events (excluding `2020_03_opec_price_war, 2026_03_opec_resume_unwind`).
- **Paired Δ RMSE:** `EMWM v2 − Baseline` (negative favors EMWM v2); 95% CI from 2,000-draw paired bootstrap; two-sided sign-flip permutation p-value (4,000 draws).

| Comparison (`EMWM v2` vs. Baseline) | Base WTI Mean / Med / Ex-Out | WTI Win % | WTI Paired Δ [95% CI] | WTI p | Base Crack Mean / Med / Ex-Out | Crack Win % | Crack Paired Δ [95% CI] | Crack p |
| :--- | :--- | ---: | :--- | ---: | :--- | ---: | :--- | ---: |
| **`EMWM v2` Reference** | `$10.04` / `$7.71` / `$7.97` | — | — | — | `$12.18` / `$7.42` / `$11.01` | — | — | — |
| vs. Direct LLM (Ensemble) | `$8.30` / `$6.04` / `$5.98` | 22.2% | `+1.74 [+0.80, +2.75]` | `0.0042` | `$11.12` / `$6.57` / `$10.27` | 50.0% | `+1.07 [-0.78, +3.10]` | `0.3287` |
| vs. Classical ARX/GARCH (Expanding) | `$8.20` / `$5.36` / `$5.89` | 22.2% | `+1.84 [+0.58, +3.01]` | `0.0125` | `$11.12` / `$6.13` / `$10.46` | 55.6% | `+1.06 [-0.88, +3.10]` | `0.3452` |
| vs. Classical ARX/GARCH (Frozen 2010–2021) | `$8.44` / `$5.33` / `$6.24` | 22.2% | `+1.60 [+0.68, +2.48]` | `0.0047` | `$10.75` / `$6.43` / `$9.88` | 50.0% | `+1.43 [-0.00, +3.01]` | `0.0960` |
| vs. Chronos TSFM (`chronos_fallback:local_damped`) | `$8.15` / `$5.01` / `$5.50` | 33.3% | `+1.88 [+0.39, +3.56]` | `0.0362` | `$11.58` / `$8.29` / `$10.84` | 50.0% | `+0.60 [-0.84, +2.20]` | `0.4704` |
| vs. Neural Latent State (ESN-MLP 2010–2021) | `$9.28` / `$5.81` / `$7.14` | 33.3% | `+0.75 [-0.97, +2.19]` | `0.3892` | `$12.91` / `$6.06` / `$12.02` | 72.2% | `-0.73 [-1.88, +0.48]` | `0.2712` |

## 1H. Shock-Direction Symmetry Breakdown (Supply Cuts `shock < 0`, N=11 vs. Supply Expansions `shock > 0`, N=7)

| Model Family | Shock Direction | N | WTI RMSE | WTI Median RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Mean Corr |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (Ensemble)** | Supply Cut / Embargo (`< 0`) | 11 | $8.35 | $6.27 | $11.46 | 47.7% | 27.3% | +0.002 |
| **Full EMWM v2 (Ensemble)** | Supply Expansion / Unwind (`> 0`) | 7 | $12.69 | $7.85 | $13.32 | 57.1% | 71.4% | -0.090 |
| Direct LLM (Ensemble) | Supply Cut / Embargo (`< 0`) | 11 | $6.20 | $5.32 | $11.18 | 46.6% | 27.3% | n/a |
| Direct LLM (Ensemble) | Supply Expansion / Unwind (`> 0`) | 7 | $11.59 | $6.41 | $11.02 | 57.1% | 85.7% | n/a |
| Classical ARX/GARCH (Expanding) | Supply Cut / Embargo (`< 0`) | 11 | $5.96 | $3.99 | $11.43 | 51.1% | 54.5% | +0.115 |
| Classical ARX/GARCH (Expanding) | Supply Expansion / Unwind (`> 0`) | 7 | $11.72 | $6.38 | $10.63 | 51.8% | 71.4% | -0.070 |
| Chronos TSFM (`chronos_fallback:local_damped`) | Supply Cut / Embargo (`< 0`) | 11 | $5.13 | $4.29 | $12.02 | 45.5% | 45.5% | n/a |
| Chronos TSFM (`chronos_fallback:local_damped`) | Supply Expansion / Unwind (`> 0`) | 7 | $12.90 | $6.81 | $10.89 | 53.6% | 57.1% | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | Supply Cut / Embargo (`< 0`) | 11 | $6.15 | $3.67 | $12.95 | 55.7% | 27.3% | +0.034 |
| Neural Latent State (ESN-MLP 2010–2021) | Supply Expansion / Unwind (`> 0`) | 7 | $14.21 | $11.68 | $12.85 | 42.9% | 28.6% | -0.061 |

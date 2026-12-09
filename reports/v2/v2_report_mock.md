# Energy Market World Model — v2 Benchmark Report (`mock`)

- **Generated (UTC):** `2026-12-09T08:20:57.586505+00:00` | **Elapsed:** `2.23s`
- **Core Models:** `mock, mock-alt, mock-third` | **Scale Model:** `mock-alt`
- **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks | **Chronos:** `chronos_fallback:local_damped`
- **LLM Cache Stats:** `{"mock": {"cache_hits": 9574, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "mock-alt": {"cache_hits": 5712, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "mock-third": {"cache_hits": 5712, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}}`

## Generated v2 Paper Artifacts

1. **Fig 1 (v2) — 5-Family Trajectory Comparison:** `fig1_trajectories_mock.png`
2. **Fig 2 (v2) — CFTC COT Flows & Quantitative JODI Say–Do:** `fig2_cot_flows_and_say_do_mock.png` + `table_say_do_mock.md`
3. **Table 1 (v2) — Full Benchmark, Ablations, v1→v2 & Scaling:** `table1_benchmark_and_ablations_mock.md` (`table1_benchmark_and_ablations_mock.csv`)
4. **Fig 3 (v2) — 3-Model Epistemic Calibration & Two-Sided UCB Landscape:** `fig3_uncertainty_and_ucb_mock.png`

## Day 14 Quantitative Target Scorecard

| Target Dimension | Measured v2 Value | Reference / Baseline | Status |
| :--- | :--- | :--- | :---: |
| **COT Flow Realism** | MM `-0.060`, Prod `-0.150` | ARX MM `-0.036`, Prod `-0.033` | CHECK |
| **Quantitative Say–Do (JODI)** | Full MAE `0.186` | `--no-dossiers` MAE `0.283` | PASS |
| **Post-Cutoff 2025–26 RMSE** | WTI `$12.19`, Crack `$12.37` | Direct `$9.78`/`$10.73`, ARX `$9.88`, Chronos `$9.13`, RSSM `$13.06` | CHECK |
| **3-Model Epistemic Calibration** | `r = +0.121` (mean epist `$0.8331`, stat `$1.6237`) | Target `r > 0` (v1 was `-0.44`) | PASS |
| **Two-Sided 40-Grid UCB** | AUC `0.516`, Upside `1/2`, Downside `2/2` | Naive `0.411`, Random `0.200` | PASS |

## 3-Model Uncertainty Calibration Summary

- **Events paired with ground truth:** `18`
- **Mean Cross-Model Epistemic Std (WTI):** `0.8331` $/bbl
- **Mean Within-Model Statistical Std (WTI):** `1.6237` $/bbl
- **Pearson r (Epistemic Std vs. OOS WTI RMSE):** `0.121`
- **Pearson r (Total Unc. vs. OOS WTI RMSE):** `0.1924`

## Layer 3 Two-Sided 40-Scenario UCB Exploration Summary

- **UCB Recall @ 8 / @ Budget / AUC:** `50.0%` / `100.0%` / `0.516`
- **Naive Largest-Shock Recall @ 8 / @ Budget / AUC:** `25.0%` / `100.0%` / `0.411`
- **Random Selection Recall @ 8 / @ Budget / AUC:** `15.5%` / `42.0%` / `0.200`
- **Two-Sided Discovery:** Upside Top-2 Found = `1/2` | Downside Top-2 Found = `2/2` | Both Sides = `True`

# Table 1 (v2): 5-Family Benchmark, Memorization Audit, Ablations & v1→v2 Progression (`mock`)

- **Generated (UTC):** `2026-12-09T08:20:57.586505+00:00`
- **Core Models:** `mock, mock-alt, mock-third` | **Scale Model:** `mock-alt` | **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks
- **Golden Events:** `18` total (`10` pre-2025 dev + `8` strictly post-cutoff 2025–2026)
- **Chronos Backend:** `chronos_fallback:local_damped`

## 1A. Main 5-Family Model Benchmark (All Events vs. Pre-2025 vs. Post-Cutoff 2025–2026)

| Model / Variant | Split | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Gap | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (3-Model Ensemble)** | All Events | 18 | $9.85 | $12.04 | 52.8% | 44.4% | -0.060 | -0.040 | 0.085 | 0.158 |
| **Full EMWM v2 (3-Model Ensemble)** | Pre-2025 Dev | 10 | $7.98 | $11.77 | 60.0% | 70.0% | +0.013 | +0.006 | 0.084 | 0.187 |
| **Full EMWM v2 (3-Model Ensemble)** | Post-Cutoff 2025–26 | 8 | $12.19 | $12.37 | 43.8% | 12.5% | -0.152 | -0.097 | 0.086 | 0.123 |
| Full EMWM v2 (`mock`) | All Events | 18 | $9.93 | $12.07 | 51.4% | 44.4% | -0.044 | -0.016 | 0.071 | 0.186 |
| Full EMWM v2 (`mock`) | Pre-2025 Dev | 10 | $8.22 | $12.04 | 57.5% | 70.0% | +0.005 | +0.016 | 0.069 | 0.217 |
| Full EMWM v2 (`mock`) | Post-Cutoff 2025–26 | 8 | $12.06 | $12.10 | 43.8% | 12.5% | -0.105 | -0.056 | 0.074 | 0.147 |
| Full EMWM v2 (`mock-alt`) | All Events | 18 | $9.48 | $12.27 | 51.4% | 38.9% | -0.007 | -0.047 | 0.094 | 0.182 |
| Full EMWM v2 (`mock-alt`) | Pre-2025 Dev | 10 | $7.67 | $11.59 | 55.0% | 60.0% | +0.026 | +0.009 | 0.092 | 0.186 |
| Full EMWM v2 (`mock-alt`) | Post-Cutoff 2025–26 | 8 | $11.73 | $13.13 | 46.9% | 12.5% | -0.050 | -0.116 | 0.097 | 0.178 |
| Full EMWM v2 (`mock-third`) | All Events | 18 | $10.20 | $12.17 | 52.8% | 44.4% | -0.071 | -0.043 | 0.089 | 0.211 |
| Full EMWM v2 (`mock-third`) | Pre-2025 Dev | 10 | $8.11 | $11.81 | 61.3% | 70.0% | +0.068 | +0.016 | 0.090 | 0.224 |
| Full EMWM v2 (`mock-third`) | Post-Cutoff 2025–26 | 8 | $12.81 | $12.61 | 42.2% | 12.5% | -0.245 | -0.116 | 0.088 | 0.195 |
| Direct LLM (Ensemble) | All Events | 18 | $8.34 | $11.10 | 51.4% | 55.6% | n/a | n/a | n/a | n/a |
| Direct LLM (Ensemble) | Pre-2025 Dev | 10 | $7.18 | $11.40 | 56.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (Ensemble) | Post-Cutoff 2025–26 | 8 | $9.78 | $10.73 | 45.3% | 37.5% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock`) | All Events | 18 | $8.34 | $11.10 | 51.4% | 55.6% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock`) | Pre-2025 Dev | 10 | $7.18 | $11.40 | 56.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock`) | Post-Cutoff 2025–26 | 8 | $9.78 | $10.73 | 45.3% | 37.5% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-alt`) | All Events | 18 | $8.34 | $11.10 | 51.4% | 55.6% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-alt`) | Pre-2025 Dev | 10 | $7.18 | $11.40 | 56.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-alt`) | Post-Cutoff 2025–26 | 8 | $9.78 | $10.73 | 45.3% | 37.5% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-third`) | All Events | 18 | $8.34 | $11.10 | 51.4% | 55.6% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-third`) | Pre-2025 Dev | 10 | $7.18 | $11.40 | 56.2% | 70.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`mock-third`) | Post-Cutoff 2025–26 | 8 | $9.78 | $10.73 | 45.3% | 37.5% | n/a | n/a | n/a | n/a |
| Classical ARX/GARCH | All Events | 18 | $8.20 | $11.12 | 51.4% | 61.1% | -0.036 | +0.043 | n/a | n/a |
| Classical ARX/GARCH | Pre-2025 Dev | 10 | $6.85 | $11.08 | 52.5% | 80.0% | -0.068 | +0.006 | n/a | n/a |
| Classical ARX/GARCH | Post-Cutoff 2025–26 | 8 | $9.88 | $11.17 | 50.0% | 37.5% | +0.003 | +0.090 | n/a | n/a |
| Chronos TSFM (`chronos_fallback:local_damped`) | All Events | 18 | $8.15 | $11.58 | 48.6% | 50.0% | n/a | n/a | n/a | n/a |
| Chronos TSFM (`chronos_fallback:local_damped`) | Pre-2025 Dev | 10 | $7.37 | $11.75 | 50.0% | 40.0% | n/a | n/a | n/a | n/a |
| Chronos TSFM (`chronos_fallback:local_damped`) | Post-Cutoff 2025–26 | 8 | $9.13 | $11.37 | 46.9% | 62.5% | n/a | n/a | n/a | n/a |
| Compact RSSM (Neural 2010–2021) | All Events | 18 | $12.28 | $13.40 | 44.4% | 33.3% | +0.012 | +0.045 | n/a | n/a |
| Compact RSSM (Neural 2010–2021) | Pre-2025 Dev | 10 | $11.65 | $13.77 | 42.5% | 40.0% | -0.021 | +0.021 | n/a | n/a |
| Compact RSSM (Neural 2010–2021) | Post-Cutoff 2025–26 | 8 | $13.06 | $12.94 | 46.9% | 25.0% | +0.053 | +0.075 | n/a | n/a |
| Ablation: `--no-dossiers` (`mock`) | All Events | 18 | $10.27 | $12.33 | 54.9% | 33.3% | -0.130 | -0.065 | 0.074 | 0.283 |
| Ablation: `--no-dossiers` (`mock`) | Pre-2025 Dev | 10 | $8.28 | $11.05 | 63.7% | 50.0% | +0.034 | -0.034 | 0.075 | 0.301 |
| Ablation: `--no-dossiers` (`mock`) | Post-Cutoff 2025–26 | 8 | $12.76 | $13.93 | 43.8% | 12.5% | -0.335 | -0.104 | 0.073 | 0.262 |
| Ablation: `--no-constraints` (`mock`) | All Events | 18 | $11.43 | $12.09 | 50.7% | 27.8% | +0.030 | -0.038 | 0.071 | 0.249 |
| Ablation: `--no-constraints` (`mock`) | Pre-2025 Dev | 10 | $10.61 | $11.66 | 57.5% | 40.0% | +0.111 | -0.006 | 0.071 | 0.262 |
| Ablation: `--no-constraints` (`mock`) | Post-Cutoff 2025–26 | 8 | $12.46 | $12.63 | 42.2% | 12.5% | -0.070 | -0.078 | 0.072 | 0.234 |
| Ablation: `--no-seasonality` (`mock`) | All Events | 18 | $10.12 | $11.32 | 51.4% | 27.8% | -0.074 | -0.017 | 0.075 | 0.263 |
| Ablation: `--no-seasonality` (`mock`) | Pre-2025 Dev | 10 | $8.34 | $11.16 | 53.8% | 40.0% | -0.073 | -0.017 | 0.076 | 0.280 |
| Ablation: `--no-seasonality` (`mock`) | Post-Cutoff 2025–26 | 8 | $12.35 | $11.51 | 48.4% | 12.5% | -0.076 | -0.016 | 0.073 | 0.243 |

## 1B. Named vs. Anonymized Memorization Audit (Pre-2025 Events, `mock`)

| Architecture | Named WTI RMSE | Anon WTI RMSE | Δ WTI (Anon − Named) | Named Crack RMSE | Anon Crack RMSE | Δ Crack | Named 8w Dir | Anon 8w Dir |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2** | $8.22 | $8.40 | +0.18 | $12.04 | $11.79 | -0.26 | 70.0% | 60.0% |
| Direct LLM Baseline | $7.18 | $7.18 | +0.00 | $11.40 | $10.99 | -0.41 | 70.0% | 70.0% |

## 1C. v2 Grounding, Constraint & Seasonality Ablation Progression (`mock`)

| Variant | Split | WTI RMSE | Δ WTI vs. Full | Crack RMSE | Δ Crack vs. Full | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (Grounded + Constrained + Seasonal)** | All 18 Events | $9.93 | +0.00 | $12.07 | +0.00 | -0.016 | 0.186 |
| Ablation: `--no-dossiers` | All 18 Events | $10.27 | +0.34 | $12.33 | +0.26 | -0.065 | 0.283 |
| Ablation: `--no-constraints` | All 18 Events | $11.43 | +1.50 | $12.09 | +0.02 | -0.038 | 0.249 |
| Ablation: `--no-seasonality` | All 18 Events | $10.12 | +0.19 | $11.32 | -0.75 | -0.017 | 0.263 |
| **Full EMWM v2 (Grounded + Constrained + Seasonal)** | Post-Cutoff 2025–26 (N=8) | $12.06 | +0.00 | $12.10 | +0.00 | -0.056 | 0.147 |
| Ablation: `--no-dossiers` | Post-Cutoff 2025–26 (N=8) | $12.76 | +0.70 | $13.93 | +1.83 | -0.104 | 0.262 |
| Ablation: `--no-constraints` | Post-Cutoff 2025–26 (N=8) | $12.46 | +0.39 | $12.63 | +0.53 | -0.078 | 0.234 |
| Ablation: `--no-seasonality` | Post-Cutoff 2025–26 (N=8) | $12.35 | +0.29 | $11.51 | -0.59 | -0.016 | 0.243 |

## 1D. v1 → v2 Upgrade Progression (Shared 9-Event Core vs. Full 18-Event v2)

| Benchmark Split | System | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared Core (All) | v1 Frozen Checkpoint (2-Model) | 9 | $9.35 | $14.80 | 66.7% | 33.3% | +0.265 | +0.130 | n/a |
| Shared Core (All) | **v2 Full Stack (Ensemble)** | 9 | $10.71 | $16.71 | 48.6% | 22.2% | +0.031 | +0.054 | 0.162 |
| Shared Core (Pre-2025) | v1 Frozen Checkpoint (2-Model) | 4 | $5.57 | $21.46 | 68.8% | 75.0% | +0.330 | +0.204 | n/a |
| Shared Core (Pre-2025) | **v2 Full Stack (Ensemble)** | 4 | $7.81 | $23.33 | 56.2% | 25.0% | +0.248 | +0.309 | 0.208 |
| Shared Core (Post-Cutoff) | v1 Frozen Checkpoint (2-Model) | 5 | $12.37 | $9.48 | 65.0% | 0.0% | +0.212 | +0.070 | n/a |
| Shared Core (Post-Cutoff) | **v2 Full Stack (Ensemble)** | 5 | $13.02 | $11.43 | 42.5% | 20.0% | -0.143 | -0.151 | 0.125 |
| Full v2 Catalog (All 18) | **v2 Full Stack (Ensemble)** | 18 | $9.85 | $12.04 | 52.8% | 44.4% | -0.060 | -0.040 | 0.158 |
| Full v2 Catalog (Post-Cutoff 8) | **v2 Full Stack (Ensemble)** | 8 | $12.19 | $12.37 | 43.8% | 12.5% | -0.152 | -0.097 | 0.123 |

## 1E. Model-Scale Comparison: 7B/8B/9B vs. `mock-alt` (Post-Cutoff N=8)

| Model / Scale Tier | Architecture | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3-Model Ensemble (7B–9B)** | Full EMWM v2 | 8 | $12.19 | $12.37 | 43.8% | 12.5% | -0.097 | 0.123 |
| `mock` | Full EMWM v2 | 8 | $12.06 | $12.10 | 43.8% | 12.5% | -0.056 | 0.147 |
| `mock-alt` | Full EMWM v2 | 8 | $11.73 | $13.13 | 46.9% | 12.5% | -0.116 | 0.178 |
| `mock-third` | Full EMWM v2 | 8 | $12.81 | $12.61 | 42.2% | 12.5% | -0.116 | 0.195 |
| **`mock-alt` (Large Scale)** | Full EMWM v2 | 8 | $12.48 | $12.54 | 46.9% | 12.5% | -0.123 | 0.281 |
| `mock` | Direct LLM | 8 | $9.78 | $10.73 | 45.3% | 37.5% | n/a | n/a |
| `mock-alt` (Large Scale) | Direct LLM | 8 | $9.78 | $10.73 | 45.3% | 37.5% | n/a | n/a |

## 1F. Per-Event WTI & ULSD Crack-Spread 8-Week RMSE Breakdown (All 5 Model Families)

| Event ID | Split | Shock | EMWM v2 WTI | Chronos WTI | RSSM WTI | Direct WTI | ARX WTI | EMWM v2 Crack | Chronos Crack | ARX Crack | Epist Std | Stat Std |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2018_05_us_iran_jcpoa_withdrawal` | Pre-2025 | -1.00 | $3.90 | $3.16 | $3.90 | $3.68 | $3.15 | $2.50 | $3.16 | $3.01 | $0.31 | $1.02 |
| `2019_09_abqaiq_khurais_attack` | Pre-2025 | -2.00 | $5.24 | $2.04 | $11.44 | $5.16 | $3.88 | $1.03 | $3.97 | $2.10 | $0.61 | $0.69 |
| `2020_03_opec_price_war` | Pre-2025 | +2.50 | $25.48 | $28.24 | $32.63 | $22.84 | $22.07 | $8.45 | $5.82 | $8.88 | $0.26 | $0.85 |
| `2021_07_opec_400kbd_unwind` | Pre-2025 | +0.40 | $3.65 | $5.68 | $4.62 | $4.05 | $3.41 | $0.94 | $3.22 | $2.74 | $0.23 | $1.02 |
| `2021_11_us_spr_50mbbl_release` | Pre-2025 | +0.50 | $6.68 | $8.78 | $5.23 | $6.59 | $5.30 | $3.77 | $2.54 | $3.69 | $0.80 | $1.24 |
| `2022_03_us_spr_release` | Pre-2025 | +1.00 | $7.90 | $6.81 | $11.05 | $7.97 | $9.37 | $40.98 | $32.74 | $31.17 | $1.00 | $1.97 |
| `2022_10_opec_2mbd_cut` | Pre-2025 | -1.10 | $4.72 | $5.51 | $8.91 | $5.13 | $7.94 | $36.47 | $35.66 | $30.97 | $1.25 | $2.57 |
| `2023_02_eu_ru_diesel_ban` | Pre-2025 | -1.10 | $9.12 | $4.54 | $18.41 | $5.64 | $3.23 | $9.03 | $13.50 | $10.79 | $1.48 | $1.87 |
| `2023_06_saudi_1mbd_voluntary_cut` | Pre-2025 | -1.00 | $3.60 | $4.12 | $12.65 | $3.02 | $3.99 | $7.70 | $8.51 | $4.93 | $0.58 | $1.13 |
| `2023_09_ru_diesel_ban` | Pre-2025 | -0.90 | $9.49 | $4.84 | $7.65 | $7.79 | $6.17 | $6.83 | $8.41 | $12.54 | $0.68 | $1.50 |
| `2025_01_us_ru_shadow_sanctions` | Post-2025 | -0.80 | $7.63 | $3.58 | $5.00 | $6.08 | $5.42 | $3.34 | $6.76 | $3.80 | $0.88 | $1.04 |
| `2025_04_opec_accelerated_unwind` | Post-2025 | +0.41 | $10.72 | $5.62 | $12.24 | $5.97 | $6.38 | $1.65 | $0.92 | $0.78 | $0.61 | $1.52 |
| `2025_06_israel_iran_hormuz_risk` | Post-2025 | -1.00 | $6.04 | $4.29 | $13.95 | $4.60 | $3.88 | $7.72 | $8.90 | $6.19 | $0.97 | $1.93 |
| `2025_08_opec_547kbd_final_unwind` | Post-2025 | +0.55 | $7.46 | $4.66 | $3.21 | $3.55 | $4.22 | $3.67 | $1.78 | $3.27 | $0.90 | $1.74 |
| `2025_10_us_rosneft_lukoil_sanctions` | Post-2025 | -1.20 | $4.04 | $1.15 | $8.37 | $1.18 | $1.02 | $8.86 | $8.18 | $6.07 | $0.33 | $1.15 |
| `2026_03_opec_resume_unwind` | Post-2025 | +0.21 | $27.79 | $30.50 | $28.36 | $31.05 | $31.32 | $34.89 | $29.23 | $23.90 | $0.93 | $1.71 |
| `2026_06_eu_shadow_fleet_package` | Post-2025 | -0.70 | $18.89 | $18.07 | $24.86 | $14.67 | $14.60 | $30.47 | $22.80 | $23.68 | $0.63 | $2.30 |
| `2026_09_us_sanctioning_ru_iran_act` | Post-2025 | -1.50 | $14.94 | $5.18 | $8.53 | $11.15 | $12.24 | $8.38 | $12.35 | $21.68 | $2.55 | $3.97 |

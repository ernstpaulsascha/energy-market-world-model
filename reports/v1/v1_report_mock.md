# Energy Market World Model — v1 Benchmark Report (`mock`)

- **Generated (UTC):** `2026-12-08T06:11:40.459937+00:00`
- **Models:** `mock, mock-alt` | **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks
- **LLM Cache Stats:** `{"mock": {"cache_hits": 4117, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "mock-alt": {"cache_hits": 2889, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}}`

## Generated Core Artifacts

1. **Fig 1 — Trajectory Comparison:** `fig1_trajectories_mock.png`
2. **Fig 2 — CFTC COT Flows & National Champion Say–Do:** `fig2_cot_flows_and_say_do_mock.png` + `table_say_do_mock.md`
3. **Table 1 — Benchmark, Memorization Audit & Ablations:** `table1_benchmark_and_ablations_mock.md` (`table1_benchmark_and_ablations_mock.csv`)
4. **Fig 3 — Epistemic Uncertainty Calibration & Layer 3 UCB Discovery:** `fig3_uncertainty_and_ucb_mock.png`

## Uncertainty Calibration Summary

- **Events paired with ground truth:** `9`
- **Mean Cross-Model Epistemic Std (WTI):** `0.8648` $/bbl
- **Mean Within-Model Statistical Std (WTI):** `1.5431` $/bbl
- **Pearson r (Epistemic Std vs. OOS WTI RMSE):** `0.4624`
- **Pearson r (Total Unc. vs. OOS WTI RMSE):** `0.204`

## Layer 3 UCB Counterfactual Exploration Summary

- **UCB Recall @ 8 / @ Budget / AUC:** `100.0%` / `100.0%` / `0.719`
- **Naive Largest-Shock Recall @ 8 / @ Budget / AUC:** `100.0%` / `100.0%` / `0.787`
- **Random Selection Recall @ 8 / @ Budget / AUC:** `29.5%` / `65.0%` / `0.341`

# Table 1: v1 Benchmark, Memorization Audit & Ablation Results (`mock`)

- **Generated (UTC):** `2026-12-08T06:11:40.459937+00:00`
- **Models:** `mock, mock-alt` | **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks
- **Golden Events:** `9` total (`4` pre-2025 dev + `5` strictly post-cutoff 2025–2026)

## 1A. Main Model Benchmark (All Events vs. Strictly Post-Cutoff 2025–2026)

| Model / Variant | Split | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Flow Corr | Say–Do Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Simile WM (Ensemble)** | All Events | 9 | $10.30 | $14.72 | 44.4% | 11.1% | -0.013 | 0.086 |
| **Full Simile WM (Ensemble)** | Pre-2025 Dev | 4 | $8.32 | $21.17 | 50.0% | 0.0% | +0.004 | 0.088 |
| **Full Simile WM (Ensemble)** | Post-Cutoff 2025–26 | 5 | $11.88 | $9.56 | 40.0% | 20.0% | -0.026 | 0.085 |
| Full Simile WM (`mock`) | All Events | 9 | $10.39 | $14.64 | 43.1% | 11.1% | +0.003 | 0.072 |
| Full Simile WM (`mock`) | Pre-2025 Dev | 4 | $8.74 | $21.51 | 46.9% | 0.0% | -0.073 | 0.072 |
| Full Simile WM (`mock`) | Post-Cutoff 2025–26 | 5 | $11.70 | $9.15 | 40.0% | 20.0% | +0.064 | 0.072 |
| Full Simile WM (`mock-alt`) | All Events | 9 | $10.25 | $14.85 | 52.8% | 11.1% | -0.050 | 0.101 |
| Full Simile WM (`mock-alt`) | Pre-2025 Dev | 4 | $7.97 | $20.85 | 62.5% | 0.0% | +0.035 | 0.104 |
| Full Simile WM (`mock-alt`) | Post-Cutoff 2025–26 | 5 | $12.07 | $10.04 | 45.0% | 20.0% | -0.118 | 0.098 |
| Direct LLM (`mock`) | All Events | 9 | $9.11 | $15.66 | 51.4% | 22.2% | n/a | n/a |
| Direct LLM (`mock`) | Pre-2025 Dev | 4 | $6.63 | $21.45 | 56.2% | 25.0% | n/a | n/a |
| Direct LLM (`mock`) | Post-Cutoff 2025–26 | 5 | $11.09 | $11.03 | 47.5% | 20.0% | n/a | n/a |
| Direct LLM (`mock-alt`) | All Events | 9 | $9.11 | $15.66 | 51.4% | 22.2% | n/a | n/a |
| Direct LLM (`mock-alt`) | Pre-2025 Dev | 4 | $6.63 | $21.45 | 56.2% | 25.0% | n/a | n/a |
| Direct LLM (`mock-alt`) | Post-Cutoff 2025–26 | 5 | $11.09 | $11.03 | 47.5% | 20.0% | n/a | n/a |
| Classical ARX/GARCH | All Events | 9 | $9.23 | $15.74 | 56.9% | 44.4% | +0.127 | n/a |
| Classical ARX/GARCH | Pre-2025 Dev | 4 | $6.67 | $21.36 | 65.6% | 75.0% | +0.117 | n/a |
| Classical ARX/GARCH | Post-Cutoff 2025–26 | 5 | $11.28 | $11.25 | 50.0% | 20.0% | +0.136 | n/a |
| Ablation: `--no-dossiers` (`mock`) | All Events | 9 | $11.13 | $14.59 | 51.4% | 11.1% | +0.029 | 0.080 |
| Ablation: `--no-dossiers` (`mock`) | Pre-2025 Dev | 4 | $8.88 | $20.44 | 56.2% | 0.0% | +0.065 | 0.086 |
| Ablation: `--no-dossiers` (`mock`) | Post-Cutoff 2025–26 | 5 | $12.93 | $9.90 | 47.5% | 20.0% | -0.000 | 0.076 |
| Ablation: `--no-constraints` (`mock`) | All Events | 9 | $12.22 | $14.87 | 47.2% | 11.1% | -0.021 | 0.070 |
| Ablation: `--no-constraints` (`mock`) | Pre-2025 Dev | 4 | $10.67 | $21.37 | 53.1% | 0.0% | +0.042 | 0.066 |
| Ablation: `--no-constraints` (`mock`) | Post-Cutoff 2025–26 | 5 | $13.46 | $9.66 | 42.5% | 20.0% | -0.072 | 0.074 |

## 1B. Named vs. Anonymized Memorization Audit (Pre-2025 Events, `mock`)

| Architecture | Named WTI RMSE | Anon WTI RMSE | Δ WTI (Anon − Named) | Named Crack RMSE | Anon Crack RMSE | Δ Crack | Named 8w Dir | Anon 8w Dir |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Simile WM** | $8.74 | $9.91 | +1.17 | $21.51 | $21.10 | -0.41 | 0.0% | 0.0% |
| Direct LLM Baseline | $6.63 | $6.63 | +0.00 | $21.45 | $21.41 | -0.05 | 25.0% | 25.0% |

## 1C. Grounding & Constraint Ablation Comparison (`mock`)

| Variant | Split | WTI RMSE | Δ WTI vs. Full | Crack RMSE | Δ Crack vs. Full | COT Flow Corr | Say–Do Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Simile WM (Grounded + Constrained)** | All 9 Events | $10.39 | +0.00 | $14.64 | +0.00 | +0.003 | 0.072 |
| Ablation: `--no-dossiers` | All 9 Events | $11.13 | +0.75 | $14.59 | -0.05 | +0.029 | 0.080 |
| Ablation: `--no-constraints` | All 9 Events | $12.22 | +1.84 | $14.87 | +0.22 | -0.021 | 0.070 |
| **Full Simile WM (Grounded + Constrained)** | Post-Cutoff 2025–26 | $11.70 | +0.00 | $9.15 | +0.00 | +0.064 | 0.072 |
| Ablation: `--no-dossiers` | Post-Cutoff 2025–26 | $12.93 | +1.23 | $9.90 | +0.76 | -0.000 | 0.076 |
| Ablation: `--no-constraints` | Post-Cutoff 2025–26 | $13.46 | +1.76 | $9.66 | +0.51 | -0.072 | 0.074 |

## 1D. Per-Event WTI & Crack-Spread 8-Week RMSE Breakdown

| Event ID | Split | Simile Ens WTI | Direct LLM WTI | ARX/GARCH WTI | Simile Ens Crack | Direct Crack | ARX Crack | Epistemic Std |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2022_03_us_spr_release` | Pre-2025 | $9.72 | $7.97 | $9.37 | $33.63 | $29.37 | $31.17 | $1.14 |
| `2022_10_opec_2mbd_cut` | Pre-2025 | $4.30 | $5.13 | $7.94 | $37.94 | $32.74 | $30.97 | $1.30 |
| `2023_02_eu_ru_diesel_ban` | Pre-2025 | $7.89 | $5.64 | $3.23 | $6.72 | $11.31 | $10.79 | $1.56 |
| `2023_09_ru_diesel_ban` | Pre-2025 | $11.36 | $7.79 | $6.17 | $6.37 | $12.39 | $12.54 | $0.53 |
| `2025_01_us_ru_shadow_sanctions` | Post-2025 | $8.07 | $6.08 | $5.42 | $6.05 | $4.45 | $3.80 | $0.33 |
| `2025_04_opec_accelerated_unwind` | Post-2025 | $10.20 | $5.97 | $6.38 | $1.13 | $0.89 | $0.78 | $0.70 |
| `2025_10_us_rosneft_lukoil_sanctions` | Post-2025 | $3.64 | $1.18 | $1.02 | $7.99 | $6.78 | $6.07 | $0.17 |
| `2026_03_opec_resume_unwind` | Post-2025 | $26.65 | $31.05 | $31.32 | $26.90 | $24.62 | $23.90 | $1.68 |
| `2026_09_us_sanctioning_ru_iran_act` | Post-2025 | $10.86 | $11.15 | $12.24 | $5.74 | $18.42 | $21.68 | $0.38 |

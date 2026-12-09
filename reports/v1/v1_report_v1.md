# Energy Market World Model — v1 Benchmark Report (`v1`)

- **Generated (UTC):** `2026-12-08T18:19:32.451954+00:00`
- **Models:** `qwen2.5-7b, llama3.1-8b` | **Seeds:** `[42]` | **Horizon:** `8` weeks
- **LLM Cache Stats:** `{"qwen2.5-7b": {"cache_hits": 2137, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "llama3.1-8b": {"cache_hits": 897, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}}`

## Generated Core Artifacts

1. **Fig 1 — Trajectory Comparison:** `fig1_trajectories_v1.png`
2. **Fig 2 — CFTC COT Flows & National Champion Say–Do:** `fig2_cot_flows_and_say_do_v1.png` + `table_say_do_v1.md`
3. **Table 1 — Benchmark, Memorization Audit & Ablations:** `table1_benchmark_and_ablations_v1.md` (`table1_benchmark_and_ablations_v1.csv`)
4. **Fig 3 — Epistemic Uncertainty Calibration & Layer 3 UCB Discovery:** `fig3_uncertainty_and_ucb_v1.png`

## Uncertainty Calibration Summary

- **Events paired with ground truth:** `9`
- **Mean Cross-Model Epistemic Std (WTI):** `0.8937` $/bbl
- **Mean Within-Model Statistical Std (WTI):** `0.0` $/bbl
- **Pearson r (Epistemic Std vs. OOS WTI RMSE):** `-0.4398`
- **Pearson r (Total Unc. vs. OOS WTI RMSE):** `-0.4398`

## Layer 3 UCB Counterfactual Exploration Summary

- **UCB Recall @ 8 / @ Budget / AUC:** `100.0%` / `100.0%` / `0.734`
- **Naive Largest-Shock Recall @ 8 / @ Budget / AUC:** `75.0%` / `100.0%` / `0.657`
- **Random Selection Recall @ 8 / @ Budget / AUC:** `30.0%` / `65.5%` / `0.337`

# Table 1: v1 Benchmark, Memorization Audit & Ablation Results (`v1`)

- **Generated (UTC):** `2026-12-08T18:19:32.451954+00:00`
- **Models:** `qwen2.5-7b, llama3.1-8b` | **Seeds:** `[42]` | **Horizon:** `8` weeks
- **Golden Events:** `9` total (`4` pre-2025 dev + `5` strictly post-cutoff 2025–2026)

## 1A. Main Model Benchmark (All Events vs. Strictly Post-Cutoff 2025–2026)

| Model / Variant | Split | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Flow Corr | Say–Do Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Simile WM (Ensemble)** | All Events | 9 | $9.35 | $14.80 | 66.7% | 33.3% | +0.130 | 0.142 |
| **Full Simile WM (Ensemble)** | Pre-2025 Dev | 4 | $5.57 | $21.46 | 68.8% | 75.0% | +0.204 | 0.120 |
| **Full Simile WM (Ensemble)** | Post-Cutoff 2025–26 | 5 | $12.37 | $9.48 | 65.0% | 0.0% | +0.070 | 0.159 |
| Full Simile WM (`qwen2.5-7b`) | All Events | 9 | $9.61 | $14.74 | 61.1% | 22.2% | +0.139 | 0.152 |
| Full Simile WM (`qwen2.5-7b`) | Pre-2025 Dev | 4 | $5.34 | $21.48 | 62.5% | 50.0% | +0.258 | 0.116 |
| Full Simile WM (`qwen2.5-7b`) | Post-Cutoff 2025–26 | 5 | $13.03 | $9.35 | 60.0% | 0.0% | +0.044 | 0.181 |
| Full Simile WM (`llama3.1-8b`) | All Events | 9 | $9.11 | $14.99 | 63.9% | 55.6% | +0.096 | 0.131 |
| Full Simile WM (`llama3.1-8b`) | Pre-2025 Dev | 4 | $5.84 | $21.46 | 71.9% | 75.0% | +0.127 | 0.125 |
| Full Simile WM (`llama3.1-8b`) | Post-Cutoff 2025–26 | 5 | $11.73 | $9.81 | 57.5% | 40.0% | +0.070 | 0.136 |
| Direct LLM (`qwen2.5-7b`) | All Events | 9 | $9.98 | $15.26 | 48.6% | 22.2% | n/a | n/a |
| Direct LLM (`qwen2.5-7b`) | Pre-2025 Dev | 4 | $6.33 | $20.95 | 53.1% | 25.0% | n/a | n/a |
| Direct LLM (`qwen2.5-7b`) | Post-Cutoff 2025–26 | 5 | $12.90 | $10.71 | 45.0% | 20.0% | n/a | n/a |
| Direct LLM (`llama3.1-8b`) | All Events | 9 | $10.72 | $21.23 | 51.4% | 22.2% | n/a | n/a |
| Direct LLM (`llama3.1-8b`) | Pre-2025 Dev | 4 | $7.98 | $29.25 | 46.9% | 25.0% | n/a | n/a |
| Direct LLM (`llama3.1-8b`) | Post-Cutoff 2025–26 | 5 | $12.91 | $14.82 | 55.0% | 20.0% | n/a | n/a |
| Classical ARX/GARCH | All Events | 9 | $9.23 | $15.74 | 56.9% | 44.4% | +0.127 | n/a |
| Classical ARX/GARCH | Pre-2025 Dev | 4 | $6.67 | $21.36 | 65.6% | 75.0% | +0.117 | n/a |
| Classical ARX/GARCH | Post-Cutoff 2025–26 | 5 | $11.28 | $11.25 | 50.0% | 20.0% | +0.136 | n/a |
| Ablation: `--no-dossiers` (`qwen2.5-7b`) | All Events | 9 | $9.35 | $14.27 | 65.3% | 33.3% | +0.066 | 0.140 |
| Ablation: `--no-dossiers` (`qwen2.5-7b`) | Pre-2025 Dev | 4 | $4.78 | $20.44 | 62.5% | 75.0% | +0.188 | 0.123 |
| Ablation: `--no-dossiers` (`qwen2.5-7b`) | Post-Cutoff 2025–26 | 5 | $13.01 | $9.32 | 67.5% | 0.0% | -0.032 | 0.152 |
| Ablation: `--no-constraints` (`qwen2.5-7b`) | All Events | 9 | $9.20 | $14.51 | 61.1% | 44.4% | -0.012 | 0.153 |
| Ablation: `--no-constraints` (`qwen2.5-7b`) | Pre-2025 Dev | 4 | $5.79 | $21.13 | 62.5% | 75.0% | +0.114 | 0.116 |
| Ablation: `--no-constraints` (`qwen2.5-7b`) | Post-Cutoff 2025–26 | 5 | $11.92 | $9.22 | 60.0% | 20.0% | -0.112 | 0.184 |

## 1B. Named vs. Anonymized Memorization Audit (Pre-2025 Events, `qwen2.5-7b`)

| Architecture | Named WTI RMSE | Anon WTI RMSE | Δ WTI (Anon − Named) | Named Crack RMSE | Anon Crack RMSE | Δ Crack | Named 8w Dir | Anon 8w Dir |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Simile WM** | $5.34 | $5.44 | +0.10 | $21.48 | $22.16 | +0.68 | 50.0% | 75.0% |
| Direct LLM Baseline | $6.33 | $6.05 | -0.27 | $20.95 | $34.34 | +13.39 | 25.0% | 25.0% |

## 1C. Grounding & Constraint Ablation Comparison (`qwen2.5-7b`)

| Variant | Split | WTI RMSE | Δ WTI vs. Full | Crack RMSE | Δ Crack vs. Full | COT Flow Corr | Say–Do Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Simile WM (Grounded + Constrained)** | All 9 Events | $9.61 | +0.00 | $14.74 | +0.00 | +0.139 | 0.152 |
| Ablation: `--no-dossiers` | All 9 Events | $9.35 | -0.26 | $14.27 | -0.48 | +0.066 | 0.140 |
| Ablation: `--no-constraints` | All 9 Events | $9.20 | -0.42 | $14.51 | -0.23 | -0.012 | 0.153 |
| **Full Simile WM (Grounded + Constrained)** | Post-Cutoff 2025–26 | $13.03 | +0.00 | $9.35 | +0.00 | +0.044 | 0.181 |
| Ablation: `--no-dossiers` | Post-Cutoff 2025–26 | $13.01 | -0.01 | $9.32 | -0.03 | -0.032 | 0.152 |
| Ablation: `--no-constraints` | Post-Cutoff 2025–26 | $11.92 | -1.10 | $9.22 | -0.14 | -0.112 | 0.184 |

## 1D. Per-Event WTI & Crack-Spread 8-Week RMSE Breakdown

| Event ID | Split | Simile Ens WTI | Direct LLM WTI | ARX/GARCH WTI | Simile Ens Crack | Direct Crack | ARX Crack | Epistemic Std |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2022_03_us_spr_release` | Pre-2025 | $5.73 | $6.03 | $9.37 | $33.73 | $16.39 | $31.17 | $0.22 |
| `2022_10_opec_2mbd_cut` | Pre-2025 | $4.17 | $5.67 | $7.94 | $37.65 | $30.51 | $30.97 | $1.54 |
| `2023_02_eu_ru_diesel_ban` | Pre-2025 | $6.40 | $7.44 | $3.23 | $7.74 | $27.43 | $10.79 | $0.75 |
| `2023_09_ru_diesel_ban` | Pre-2025 | $5.98 | $6.18 | $6.17 | $6.72 | $9.47 | $12.54 | $1.02 |
| `2025_01_us_ru_shadow_sanctions` | Post-2025 | $5.97 | $9.34 | $5.42 | $4.86 | $5.76 | $3.80 | $0.87 |
| `2025_04_opec_accelerated_unwind` | Post-2025 | $9.87 | $6.70 | $6.38 | $0.90 | $1.69 | $0.78 | $0.97 |
| `2025_10_us_rosneft_lukoil_sanctions` | Post-2025 | $3.96 | $1.12 | $1.02 | $6.50 | $2.77 | $6.07 | $1.64 |
| `2026_03_opec_resume_unwind` | Post-2025 | $29.59 | $33.76 | $31.32 | $26.76 | $16.85 | $23.90 | $0.53 |
| `2026_09_us_sanctioning_ru_iran_act` | Post-2025 | $12.46 | $13.60 | $12.24 | $8.39 | $26.46 | $21.68 | $0.51 |

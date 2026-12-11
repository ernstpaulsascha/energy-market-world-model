# Energy Market World Model — v2 Benchmark Report (`v2`)

> **本次本地运行验证说明**
>
> 最终单元测试：68 项通过；缓存复现：5.60 秒，全部模型 API 调用和缓存缺失均为 0。
> **qwen2.5-32b-5090 行为检查为 4/5，未通过：var_cascade。该失败结果已保留，模型参数和检查门槛保持原值。**
> 详细记录见 [本次执行验证](execution_validation.json)。
> 失败项的隔离对照和逐交易者数据见 [32B VaR 补充诊断](var_cascade_32b_diagnostic.md)。


- **Generated (UTC):** `2026-12-11T02:42:58.965988+00:00` | **Elapsed:** `5.6s`
- **Core Models:** `qwen2.5-7b-5090, llama3.1-8b-5090, gemma2-9b-5090` | **Scale Model:** `qwen2.5-32b-5090`
- **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks | **Chronos:** `chronos:amazon/chronos-bolt-base`
- **LLM Cache Stats:** `{"qwen2.5-7b-5090": {"cache_hits": 9802, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "llama3.1-8b-5090": {"cache_hits": 6508, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "gemma2-9b-5090": {"cache_hits": 6400, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}, "qwen2.5-32b-5090": {"cache_hits": 1494, "cache_misses": 0, "api_calls": 0, "repairs_attempted": 0, "repairs_succeeded": 0}}`

## Generated v2 Paper Artifacts

1. **Fig 1 (v2) — 5-Family Trajectory Comparison:** `fig1_trajectories_v2.png`
2. **Fig 2 (v2) — CFTC COT Flows & Quantitative JODI Say–Do:** `fig2_cot_flows_and_say_do_v2.png` + `table_say_do_v2.md`
3. **Table 1 (v2) — Full Benchmark, Ablations, v1→v2 & Scaling:** `table1_benchmark_and_ablations_v2.md` (`table1_benchmark_and_ablations_v2.csv`)
4. **Fig 3 (v2) — 3-Model Epistemic Calibration & Two-Sided UCB Landscape:** `fig3_uncertainty_and_ucb_v2.png`

## Day 14 Quantitative Target Scorecard

| Target Dimension | Measured v2 Value | Reference / Baseline | Status |
| :--- | :--- | :--- | :---: |
| **COT Flow Realism** | MM `+0.245`, Prod `+0.220` | ARX MM `-0.036`, Prod `-0.033` | PASS |
| **Quantitative Say–Do (JODI)** | Full MAE `0.329` | `--no-dossiers` MAE `0.295` | CHECK |
| **Post-Cutoff 2025–26 RMSE** | WTI `$11.27`, Crack `$14.10` (beats `0/4` WTI, `1/4` Crack) | Direct `$10.06`/`$11.93`, ARX `$9.88`, Chronos `$8.96`, Neural Latent `$11.03` | CHECK |
| **3-Model Epistemic Calibration** | `r=+0.252`, `ρ=+0.063`, CRPS `7.122`, Cov `±1σ=12.5%` / `±2σ=27.1%` | Target `r > 0` or `ρ > 0` (v1 was `-0.44`) | PASS |
| **Two-Sided 40-Grid UCB** | AUC `0.500`, Upside `1/2`, Downside `2/2` | Naive `0.405`, Random `0.182` | PASS |

## 3-Model Uncertainty Calibration Summary

- **Events paired with ground truth:** `18`
- **EMWM v2 Mean Epistemic / Stat Std (WTI):** `1.1057` / `0.7302` $/bbl
- **EMWM v2 WTI Epistemic vs. RMSE:** Pearson `r = 0.2517` | Spearman `ρ = 0.063`
- **EMWM v2 WTI Total Unc. vs. RMSE:** Pearson `r = 0.2053` | Spearman `ρ = -0.0423`
- **EMWM v2 WTI Probabilistic Calibration:** CRPS = `7.1216` $/bbl | NLL = `126.2818` | Empirical Coverage `±1σ` = `12.5%`, `±2σ` = `27.1%`
- **EMWM v2 Crack Spread Calibration:** Epist `r = 0.3366`, `ρ = 0.6367` | CRPS = `10.8001` $/bbl | NLL = `222.4102` | Coverage `±1σ` = `6.9%`, `±2σ` = `15.3%`
- **Direct LLM Mean Epistemic / Stat Std (WTI):** `1.4432` / `1.321` $/bbl | `r(epist)=0.0548` | `ρ(epist)=0.3891` | CRPS = `6.9791`

## Layer 3 Two-Sided 40-Scenario UCB Exploration Summary

- **UCB Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `0.0%` / `75.0%` / `75.0%` / `100.0%` / `0.500`
- **Naive Largest-Shock Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `11.0%` / `25.0%` / `64.5%` / `100.0%` / `0.405`
- **Random Selection Recall @ 4 / @ 8 / @ 12 / @ Budget / AUC:** `6.0%` / `17.5%` / `26.5%` / `36.5%` / `0.182`
- **Downside Top-2 Recall @ 8:** UCB = `100.0%` vs. Naive = `0.0%` vs. Random = `16.0%`
- **Two-Sided Discovery (@ Budget):** Upside Top-2 Found = `1/2` | Downside Top-2 Found = `2/2` | Both Sides = `True`

# Table 1 (v2): 5-Family Benchmark, Memorization Audit, Ablations & v1→v2 Progression (`v2`)

- **Generated (UTC):** `2026-12-11T02:42:58.965988+00:00`
- **Core Models:** `qwen2.5-7b-5090, llama3.1-8b-5090, gemma2-9b-5090` | **Scale Model:** `qwen2.5-32b-5090` | **Seeds:** `[0, 1, 2]` | **Horizon:** `8` weeks
- **Golden Events:** `18` total (`10` pre-2025 dev + `8` strictly post-cutoff 2025–2026)
- **Chronos Backend:** `chronos:amazon/chronos-bolt-base`

## 1A. Main 5-Family Model Benchmark (All Events vs. Pre-2025 vs. Post-Cutoff 2025–2026)

| Model / Variant | Split | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Gap | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (3-Model Ensemble)** | All Events | 18 | $8.51 | $12.94 | 53.5% | 50.0% | +0.245 | +0.122 | 0.096 | 0.192 |
| **Full EMWM v2 (3-Model Ensemble)** | Pre-2025 Dev | 10 | $6.30 | $12.01 | 53.8% | 70.0% | +0.261 | +0.087 | 0.111 | 0.214 |
| **Full EMWM v2 (3-Model Ensemble)** | Post-Cutoff 2025–26 | 8 | $11.27 | $14.10 | 53.1% | 25.0% | +0.224 | +0.165 | 0.077 | 0.164 |
| Full EMWM v2 (`qwen2.5-7b-5090`) | All Events | 18 | $8.75 | $13.52 | 59.7% | 50.0% | +0.278 | +0.132 | 0.140 | 0.291 |
| Full EMWM v2 (`qwen2.5-7b-5090`) | Pre-2025 Dev | 10 | $6.25 | $11.86 | 61.3% | 70.0% | +0.287 | +0.097 | 0.150 | 0.302 |
| Full EMWM v2 (`qwen2.5-7b-5090`) | Post-Cutoff 2025–26 | 8 | $11.88 | $15.60 | 57.8% | 25.0% | +0.267 | +0.177 | 0.128 | 0.277 |
| Full EMWM v2 (`llama3.1-8b-5090`) | All Events | 18 | $8.87 | $12.95 | 53.5% | 50.0% | +0.241 | +0.146 | 0.077 | 0.190 |
| Full EMWM v2 (`llama3.1-8b-5090`) | Pre-2025 Dev | 10 | $6.67 | $12.21 | 51.2% | 70.0% | +0.274 | +0.137 | 0.091 | 0.217 |
| Full EMWM v2 (`llama3.1-8b-5090`) | Post-Cutoff 2025–26 | 8 | $11.61 | $13.89 | 56.2% | 25.0% | +0.201 | +0.158 | 0.061 | 0.156 |
| Full EMWM v2 (`gemma2-9b-5090`) | All Events | 18 | $8.07 | $12.45 | 52.8% | 55.6% | +0.178 | +0.064 | 0.068 | 0.191 |
| Full EMWM v2 (`gemma2-9b-5090`) | Pre-2025 Dev | 10 | $6.19 | $11.98 | 56.2% | 70.0% | +0.203 | +0.035 | 0.090 | 0.230 |
| Full EMWM v2 (`gemma2-9b-5090`) | Post-Cutoff 2025–26 | 8 | $10.42 | $13.03 | 48.4% | 37.5% | +0.147 | +0.101 | 0.042 | 0.143 |
| Direct LLM (Ensemble) | All Events | 18 | $8.71 | $10.94 | 47.2% | 38.9% | n/a | n/a | n/a | n/a |
| Direct LLM (Ensemble) | Pre-2025 Dev | 10 | $7.63 | $10.15 | 47.5% | 40.0% | n/a | n/a | n/a | n/a |
| Direct LLM (Ensemble) | Post-Cutoff 2025–26 | 8 | $10.06 | $11.93 | 46.9% | 37.5% | n/a | n/a | n/a | n/a |
| Direct LLM (`qwen2.5-7b-5090`) | All Events | 18 | $8.71 | $11.72 | 54.2% | 61.1% | n/a | n/a | n/a | n/a |
| Direct LLM (`qwen2.5-7b-5090`) | Pre-2025 Dev | 10 | $7.53 | $10.88 | 56.2% | 60.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`qwen2.5-7b-5090`) | Post-Cutoff 2025–26 | 8 | $10.19 | $12.76 | 51.6% | 62.5% | n/a | n/a | n/a | n/a |
| Direct LLM (`llama3.1-8b-5090`) | All Events | 18 | $9.28 | $12.03 | 50.0% | 44.4% | n/a | n/a | n/a | n/a |
| Direct LLM (`llama3.1-8b-5090`) | Pre-2025 Dev | 10 | $8.12 | $9.66 | 51.2% | 60.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`llama3.1-8b-5090`) | Post-Cutoff 2025–26 | 8 | $10.72 | $15.00 | 48.4% | 25.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`gemma2-9b-5090`) | All Events | 18 | $8.38 | $12.26 | 52.8% | 22.2% | n/a | n/a | n/a | n/a |
| Direct LLM (`gemma2-9b-5090`) | Pre-2025 Dev | 10 | $7.47 | $13.49 | 51.2% | 40.0% | n/a | n/a | n/a | n/a |
| Direct LLM (`gemma2-9b-5090`) | Post-Cutoff 2025–26 | 8 | $9.52 | $10.71 | 54.7% | 0.0% | n/a | n/a | n/a | n/a |
| Classical ARX/GARCH (Expanding) | All Events | 18 | $8.20 | $11.12 | 51.4% | 61.1% | -0.036 | +0.043 | n/a | n/a |
| Classical ARX/GARCH (Expanding) | Pre-2025 Dev | 10 | $6.85 | $11.08 | 52.5% | 80.0% | -0.068 | +0.006 | n/a | n/a |
| Classical ARX/GARCH (Expanding) | Post-Cutoff 2025–26 | 8 | $9.88 | $11.17 | 50.0% | 37.5% | +0.003 | +0.090 | n/a | n/a |
| Classical ARX/GARCH (Frozen 2010–2021) | All Events | 18 | $8.44 | $10.75 | 47.9% | 50.0% | -0.048 | +0.036 | n/a | n/a |
| Classical ARX/GARCH (Frozen 2010–2021) | Pre-2025 Dev | 10 | $7.03 | $10.81 | 45.0% | 60.0% | -0.069 | +0.007 | n/a | n/a |
| Classical ARX/GARCH (Frozen 2010–2021) | Post-Cutoff 2025–26 | 8 | $10.19 | $10.67 | 51.6% | 37.5% | -0.021 | +0.073 | n/a | n/a |
| Chronos TSFM (`chronos:amazon/chronos-bolt-base`) | All Events | 18 | $8.77 | $11.59 | 48.6% | 44.4% | n/a | n/a | n/a | n/a |
| Chronos TSFM (`chronos:amazon/chronos-bolt-base`) | Pre-2025 Dev | 10 | $8.61 | $11.38 | 52.5% | 40.0% | n/a | n/a | n/a | n/a |
| Chronos TSFM (`chronos:amazon/chronos-bolt-base`) | Post-Cutoff 2025–26 | 8 | $8.96 | $11.85 | 43.8% | 50.0% | n/a | n/a | n/a | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | All Events | 18 | $9.34 | $12.98 | 52.1% | 33.3% | -0.066 | -0.025 | n/a | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | Pre-2025 Dev | 10 | $8.00 | $11.66 | 57.5% | 40.0% | -0.084 | -0.049 | n/a | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | Post-Cutoff 2025–26 | 8 | $11.03 | $14.63 | 45.3% | 25.0% | -0.043 | +0.006 | n/a | n/a |
| Ablation: `--no-dossiers` (`qwen2.5-7b-5090`, seed=0) | All Events | 18 | $8.39 | $11.79 | 54.9% | 50.0% | +0.286 | +0.147 | 0.125 | 0.295 |
| Ablation: `--no-dossiers` (`qwen2.5-7b-5090`, seed=0) | Pre-2025 Dev | 10 | $6.58 | $11.08 | 55.0% | 70.0% | +0.292 | +0.108 | 0.140 | 0.305 |
| Ablation: `--no-dossiers` (`qwen2.5-7b-5090`, seed=0) | Post-Cutoff 2025–26 | 8 | $10.66 | $12.69 | 54.7% | 25.0% | +0.278 | +0.196 | 0.106 | 0.282 |
| Ablation: `--no-constraints` (`qwen2.5-7b-5090`, seed=0) | All Events | 18 | $9.03 | $11.94 | 54.2% | 50.0% | +0.173 | +0.113 | 0.147 | 0.321 |
| Ablation: `--no-constraints` (`qwen2.5-7b-5090`, seed=0) | Pre-2025 Dev | 10 | $6.98 | $11.70 | 58.8% | 70.0% | +0.252 | +0.160 | 0.150 | 0.337 |
| Ablation: `--no-constraints` (`qwen2.5-7b-5090`, seed=0) | Post-Cutoff 2025–26 | 8 | $11.59 | $12.24 | 48.4% | 25.0% | +0.073 | +0.054 | 0.144 | 0.301 |
| Ablation: `--no-seasonality` (`qwen2.5-7b-5090`, seed=0) | All Events | 18 | $8.77 | $11.67 | 51.4% | 44.4% | +0.182 | +0.113 | 0.147 | 0.328 |
| Ablation: `--no-seasonality` (`qwen2.5-7b-5090`, seed=0) | Pre-2025 Dev | 10 | $6.25 | $11.69 | 52.5% | 60.0% | +0.200 | +0.085 | 0.158 | 0.343 |
| Ablation: `--no-seasonality` (`qwen2.5-7b-5090`, seed=0) | Post-Cutoff 2025–26 | 8 | $11.94 | $11.65 | 50.0% | 25.0% | +0.161 | +0.149 | 0.134 | 0.309 |

## 1B. Named vs. Anonymized Memorization Audit (Pre-2025 Events, All Models, `seed=0` Parity)

| Architecture / Model | Named WTI RMSE | Anon WTI RMSE | Δ WTI (Anon − Named) | Named Crack RMSE | Anon Crack RMSE | Δ Crack | Named 8w Dir | Anon 8w Dir |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (Ensemble)** | $6.38 | $6.57 | +0.19 | $12.03 | $12.15 | +0.12 | 70.0% | 70.0% |
| Full EMWM v2 (`qwen2.5-7b-5090`) | $6.46 | $7.05 | +0.59 | $12.09 | $12.89 | +0.80 | 70.0% | 70.0% |
| Full EMWM v2 (`llama3.1-8b-5090`) | $6.79 | $6.56 | -0.23 | $12.09 | $11.55 | -0.53 | 60.0% | 70.0% |
| Full EMWM v2 (`gemma2-9b-5090`) | $6.07 | $6.30 | +0.23 | $11.95 | $12.06 | +0.11 | 70.0% | 70.0% |
| Direct LLM Baseline (Ensemble) | $7.77 | $7.38 | -0.39 | $11.36 | $9.91 | -1.45 | 60.0% | 30.0% |
| Direct LLM (`qwen2.5-7b-5090`) | $7.30 | $7.57 | +0.27 | $11.88 | $15.33 | +3.45 | 60.0% | 70.0% |
| Direct LLM (`llama3.1-8b-5090`) | $8.75 | $8.33 | -0.42 | $12.19 | $11.65 | -0.54 | 50.0% | 20.0% |
| Direct LLM (`gemma2-9b-5090`) | $7.44 | $7.46 | +0.02 | $12.16 | $12.04 | -0.12 | 50.0% | 50.0% |

## 1C. v2 Grounding, Constraint & Seasonality Ablation Progression (`qwen2.5-7b-5090`, `seed=0` Parity)

| Variant | Split | WTI RMSE | Δ WTI vs. Full | Crack RMSE | Δ Crack vs. Full | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (Grounded + Constrained + Seasonal, seed=0)** | All 18 Events | $9.05 | +0.00 | $13.64 | +0.00 | +0.135 | 0.329 |
| Ablation: `--no-dossiers` | All 18 Events | $8.39 | -0.66 | $11.79 | -1.85 | +0.147 | 0.295 |
| Ablation: `--no-constraints` | All 18 Events | $9.03 | -0.02 | $11.94 | -1.70 | +0.113 | 0.321 |
| Ablation: `--no-seasonality` | All 18 Events | $8.77 | -0.28 | $11.67 | -1.97 | +0.113 | 0.328 |
| **Full EMWM v2 (Grounded + Constrained + Seasonal, seed=0)** | Post-Cutoff 2025–26 (N=8) | $12.28 | +0.00 | $15.57 | +0.00 | +0.129 | 0.317 |
| Ablation: `--no-dossiers` | Post-Cutoff 2025–26 (N=8) | $10.66 | -1.62 | $12.69 | -2.89 | +0.196 | 0.282 |
| Ablation: `--no-constraints` | Post-Cutoff 2025–26 (N=8) | $11.59 | -0.69 | $12.24 | -3.33 | +0.054 | 0.301 |
| Ablation: `--no-seasonality` | Post-Cutoff 2025–26 (N=8) | $11.94 | -0.35 | $11.65 | -3.93 | +0.149 | 0.309 |

## 1D. v1 → v2 Upgrade Progression (Shared 9-Event Core vs. Full 18-Event v2)

| Benchmark Split | System | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT MM Corr | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared Core (All) | v1 Frozen Checkpoint (2-Model) | 9 | $9.35 | $14.80 | 66.7% | 33.3% | +0.265 | +0.130 | n/a |
| Shared Core (All) | **v2 Full Stack (Ensemble)** | 9 | $9.73 | $18.51 | 62.5% | 33.3% | +0.254 | +0.236 | 0.163 |
| Shared Core (Pre-2025) | v1 Frozen Checkpoint (2-Model) | 4 | $5.57 | $21.46 | 68.8% | 75.0% | +0.330 | +0.204 | n/a |
| Shared Core (Pre-2025) | **v2 Full Stack (Ensemble)** | 4 | $5.65 | $23.35 | 71.9% | 50.0% | +0.472 | +0.322 | 0.168 |
| Shared Core (Post-Cutoff) | v1 Frozen Checkpoint (2-Model) | 5 | $12.37 | $9.48 | 65.0% | 0.0% | +0.212 | +0.070 | n/a |
| Shared Core (Post-Cutoff) | **v2 Full Stack (Ensemble)** | 5 | $12.99 | $14.65 | 55.0% | 20.0% | +0.079 | +0.169 | 0.159 |
| Full v2 Catalog (All 18) | **v2 Full Stack (Ensemble)** | 18 | $8.51 | $12.94 | 53.5% | 50.0% | +0.245 | +0.122 | 0.192 |
| Full v2 Catalog (Post-Cutoff 8) | **v2 Full Stack (Ensemble)** | 8 | $11.27 | $14.10 | 53.1% | 25.0% | +0.224 | +0.165 | 0.164 |

## 1E. Model-Scale Comparison: 7B/8B/9B vs. `qwen2.5-32b-5090` (Post-Cutoff N=8)

| Model / Scale Tier | Architecture | N | WTI RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Mean Corr | Say–Do Realized Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3-Model Ensemble (7B–9B)** | Full EMWM v2 | 8 | $11.27 | $14.10 | 53.1% | 25.0% | +0.165 | 0.164 |
| `qwen2.5-7b-5090` | Full EMWM v2 | 8 | $11.88 | $15.60 | 57.8% | 25.0% | +0.177 | 0.277 |
| `llama3.1-8b-5090` | Full EMWM v2 | 8 | $11.61 | $13.89 | 56.2% | 25.0% | +0.158 | 0.156 |
| `gemma2-9b-5090` | Full EMWM v2 | 8 | $10.42 | $13.03 | 48.4% | 37.5% | +0.101 | 0.143 |
| **`qwen2.5-32b-5090` (Large Scale)** | Full EMWM v2 | 8 | $11.00 | $13.21 | 51.6% | 25.0% | +0.184 | 0.231 |
| `qwen2.5-7b-5090` | Direct LLM | 8 | $10.19 | $12.76 | 51.6% | 62.5% | n/a | n/a |
| `qwen2.5-32b-5090` (Large Scale) | Direct LLM | 8 | $11.15 | $10.31 | 50.0% | 12.5% | n/a | n/a |

## 1F. Per-Event WTI & ULSD Crack-Spread 8-Week RMSE Breakdown (All 5 Model Families)

| Event ID | Split | Shock | EMWM v2 WTI | Chronos WTI | RSSM WTI | Direct WTI | ARX WTI | EMWM v2 Crack | Chronos Crack | ARX Crack | Epist Std | Stat Std |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2018_05_us_iran_jcpoa_withdrawal` | Pre-2025 | -1.00 | $3.73 | $2.70 | $3.29 | $3.33 | $3.15 | $2.44 | $3.06 | $3.01 | $0.59 | $0.41 |
| `2019_09_abqaiq_khurais_attack` | Pre-2025 | -2.00 | $4.56 | $1.94 | $2.18 | $3.20 | $3.88 | $1.46 | $2.19 | $2.10 | $0.65 | $0.57 |
| `2020_03_opec_price_war` | Pre-2025 | +2.50 | $21.55 | $25.09 | $28.37 | $25.92 | $22.07 | $8.94 | $5.49 | $8.88 | $0.62 | $0.20 |
| `2021_07_opec_400kbd_unwind` | Pre-2025 | +0.40 | $1.82 | $7.03 | $3.04 | $4.76 | $3.41 | $1.38 | $2.18 | $2.74 | $0.88 | $0.31 |
| `2021_11_us_spr_50mbbl_release` | Pre-2025 | +0.50 | $5.17 | $6.04 | $5.75 | $6.99 | $5.30 | $4.62 | $2.67 | $3.69 | $1.00 | $0.45 |
| `2022_03_us_spr_release` | Pre-2025 | +1.00 | $6.09 | $16.90 | $18.13 | $9.71 | $9.37 | $42.45 | $33.70 | $31.17 | $1.17 | $0.55 |
| `2022_10_opec_2mbd_cut` | Pre-2025 | -1.10 | $3.25 | $9.83 | $6.66 | $6.40 | $7.94 | $35.14 | $35.73 | $30.97 | $1.66 | $0.72 |
| `2023_02_eu_ru_diesel_ban` | Pre-2025 | -1.10 | $8.21 | $4.54 | $6.17 | $5.18 | $3.23 | $9.52 | $13.34 | $10.79 | $1.01 | $0.97 |
| `2023_06_saudi_1mbd_voluntary_cut` | Pre-2025 | -1.00 | $3.54 | $4.55 | $2.56 | $3.99 | $3.99 | $7.82 | $7.38 | $4.93 | $1.02 | $1.09 |
| `2023_09_ru_diesel_ban` | Pre-2025 | -0.90 | $5.07 | $7.52 | $3.80 | $6.79 | $6.17 | $6.29 | $8.11 | $12.54 | $0.93 | $1.22 |
| `2025_01_us_ru_shadow_sanctions` | Post-2025 | -0.80 | $7.07 | $3.92 | $2.88 | $5.23 | $5.42 | $2.48 | $7.72 | $3.80 | $0.73 | $0.70 |
| `2025_04_opec_accelerated_unwind` | Post-2025 | +0.41 | $3.50 | $6.91 | $12.43 | $7.89 | $6.38 | $2.25 | $2.14 | $0.78 | $1.03 | $0.43 |
| `2025_06_israel_iran_hormuz_risk` | Post-2025 | -1.00 | $5.11 | $3.32 | $3.92 | $3.13 | $3.88 | $7.07 | $8.47 | $6.19 | $0.42 | $0.69 |
| `2025_08_opec_547kbd_final_unwind` | Post-2025 | +0.55 | $1.19 | $4.71 | $9.44 | $5.73 | $4.22 | $4.42 | $3.24 | $3.27 | $0.64 | $0.63 |
| `2025_10_us_rosneft_lukoil_sanctions` | Post-2025 | -1.20 | $3.66 | $3.33 | $1.40 | $2.45 | $1.02 | $8.26 | $8.54 | $6.07 | $0.58 | $1.05 |
| `2026_03_opec_resume_unwind` | Post-2025 | +0.21 | $33.26 | $31.06 | $23.22 | $29.41 | $31.32 | $34.79 | $25.34 | $23.90 | $0.62 | $0.33 |
| `2026_06_eu_shadow_fleet_package` | Post-2025 | -0.70 | $18.88 | $12.59 | $20.19 | $14.85 | $14.60 | $28.04 | $25.87 | $23.68 | $1.95 | $1.40 |
| `2026_09_us_sanctioning_ru_iran_act` | Post-2025 | -1.50 | $17.49 | $5.87 | $14.75 | $11.78 | $12.24 | $25.45 | $13.47 | $21.68 | $4.38 | $1.43 |

## 1G. Robustness, Ex-Outlier Sensitivity & Paired Statistical Significance (`EMWM v2` vs. Baselines)

- **Ex-Outlier Split:** `16/18` events (excluding `2020_03_opec_price_war, 2026_03_opec_resume_unwind`).
- **Paired Δ RMSE:** `EMWM v2 − Baseline` (negative favors EMWM v2); 95% CI from 2,000-draw paired bootstrap; two-sided sign-flip permutation p-value (4,000 draws).

| Comparison (`EMWM v2` vs. Baseline) | Base WTI Mean / Med / Ex-Out | WTI Win % | WTI Paired Δ [95% CI] | WTI p | Base Crack Mean / Med / Ex-Out | Crack Win % | Crack Paired Δ [95% CI] | Crack p |
| :--- | :--- | ---: | :--- | ---: | :--- | ---: | :--- | ---: |
| **`EMWM v2` Reference** | `$8.51` / `$5.09` / `$6.15` | — | — | — | `$12.94` / `$7.45` / `$11.82` | — | — | — |
| vs. Direct LLM (Ensemble) | `$8.71` / `$6.06` / `$6.34` | 50.0% | `-0.20 [-1.62, +1.20]` | `0.7813` | `$10.94` / `$5.19` / `$10.71` | 38.9% | `+1.99 [-1.12, +5.12]` | `0.2504` |
| vs. Classical ARX/GARCH (Expanding) | `$8.20` / `$5.36` / `$5.89` | 50.0% | `+0.31 [-0.96, +1.54]` | `0.6573` | `$11.12` / `$6.13` / `$10.46` | 33.3% | `+1.81 [-0.08, +3.80]` | `0.0947` |
| vs. Classical ARX/GARCH (Frozen 2010–2021) | `$8.44` / `$5.33` / `$6.24` | 50.0% | `+0.07 [-1.06, +1.16]` | `0.9063` | `$10.75` / `$6.43` / `$9.88` | 38.9% | `+2.19 [+0.16, +4.70]` | `0.0872` |
| vs. Chronos TSFM (`chronos:amazon/chronos-bolt-base`) | `$8.77` / `$5.96` / `$6.36` | 50.0% | `-0.26 [-2.57, +1.92]` | `0.8245` | `$11.59` / `$7.91` / `$11.11` | 50.0% | `+1.34 [-0.53, +3.50]` | `0.2242` |
| vs. Neural Latent State (ESN-MLP 2010–2021) | `$9.34` / `$5.96` / `$7.29` | 44.4% | `-0.84 [-3.30, +1.38]` | `0.4959` | `$12.98` / `$6.75` / `$12.11` | 55.6% | `-0.05 [-1.75, +1.91]` | `0.9630` |

## 1H. Shock-Direction Symmetry Breakdown (Supply Cuts `shock < 0`, N=11 vs. Supply Expansions `shock > 0`, N=7)

| Model Family | Shock Direction | N | WTI RMSE | WTI Median RMSE | Crack RMSE | WTI 1w Dir | WTI 8w Dir | COT Mean Corr |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full EMWM v2 (Ensemble)** | Supply Cut / Embargo (`< 0`) | 11 | $7.32 | $5.07 | $12.18 | 54.5% | 36.4% | +0.021 |
| **Full EMWM v2 (Ensemble)** | Supply Expansion / Unwind (`> 0`) | 7 | $10.37 | $5.17 | $14.12 | 51.8% | 71.4% | +0.280 |
| Direct LLM (Ensemble) | Supply Cut / Embargo (`< 0`) | 11 | $6.03 | $5.18 | $12.26 | 43.2% | 45.5% | n/a |
| Direct LLM (Ensemble) | Supply Expansion / Unwind (`> 0`) | 7 | $12.91 | $7.89 | $8.88 | 53.6% | 28.6% | n/a |
| Classical ARX/GARCH (Expanding) | Supply Cut / Embargo (`< 0`) | 11 | $5.96 | $3.99 | $11.43 | 51.1% | 54.5% | +0.115 |
| Classical ARX/GARCH (Expanding) | Supply Expansion / Unwind (`> 0`) | 7 | $11.72 | $6.38 | $10.63 | 51.8% | 71.4% | -0.070 |
| Chronos TSFM (`chronos:amazon/chronos-bolt-base`) | Supply Cut / Embargo (`< 0`) | 11 | $5.46 | $4.54 | $12.17 | 48.9% | 54.5% | n/a |
| Chronos TSFM (`chronos:amazon/chronos-bolt-base`) | Supply Expansion / Unwind (`> 0`) | 7 | $13.96 | $7.03 | $10.68 | 48.2% | 28.6% | n/a |
| Neural Latent State (ESN-MLP 2010–2021) | Supply Cut / Embargo (`< 0`) | 11 | $6.17 | $3.80 | $13.16 | 54.5% | 36.4% | +0.023 |
| Neural Latent State (ESN-MLP 2010–2021) | Supply Expansion / Unwind (`> 0`) | 7 | $14.34 | $12.43 | $12.69 | 48.2% | 28.6% | -0.100 |

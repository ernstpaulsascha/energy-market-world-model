# Lucas-Critique Behavioral Sanity Checks Report

- **Generated (UTC):** `2026-12-10T23:55:24.184955+00:00`
- **Model:** `ollama:llama3.1:8b` (`backend=openai`)
- **Horizon:** `2` weeks | **Seed:** `42`
- **Overall Status:** `PASS` (5/5 passed)

| Check | Status | Quantitative Summary |
| :--- | :---: | :--- |
| `monotonicity` | **PASS** | Peak WTI: 5%=$82.63 < 15%=$85.43 < 30%=$87.85; Peak Crack: 5%=$29.70 < 15%=$32.20 < 30%=$35.54. |
| `inventory_tightness` | **PASS** | Peak WTI jump: tight(-1.5σ)=+$8.74 vs ample(+1.5σ)=+$4.13 (2.11x); Peak Crack jump: tight=+$5.62 vs ample=+$0.66 (8.55x). |
| `policy_framing` | **PASS** | Champions differing at t=0: 6/6; Fundamental avg signed flow: temp=+0.157 vs perm=+0.247; Macro avg signed flow: temp=+0.120 vs perm=+0.240; End WTI: temp=$85.01 vs perm=$86.16. |
| `var_cascade` | **PASS** | MM VaR-clipped=True (['mm_trend_cta_1', 'mm_fundamental_1', 'mm_macro_1']), forced MM liquidation=-38,177 contracts; Week-1 WTI: crowded+VaR=$80.78 < crowded(no-VaR)=$82.67 and < flat+VaR=$82.76. |
| `positive_shock_symmetry` | **PASS** | +1.5 mb/d unwind WTI: w1=$75.96 (vs cut $83.20), trough=$73.33, end=$73.33 < -1.5 mb/d cut end=$85.67; Crack end: expand=$24.74 < cut=$31.39 (champions=6, mean Do=+0.21). |

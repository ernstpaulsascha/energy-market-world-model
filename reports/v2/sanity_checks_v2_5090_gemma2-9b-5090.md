# Lucas-Critique Behavioral Sanity Checks Report

- **Generated (UTC):** `2026-12-10T23:55:24.283625+00:00`
- **Model:** `ollama:gemma2:9b` (`backend=openai`)
- **Horizon:** `2` weeks | **Seed:** `42`
- **Overall Status:** `PASS` (5/5 passed)

| Check | Status | Quantitative Summary |
| :--- | :---: | :--- |
| `monotonicity` | **PASS** | Peak WTI: 5%=$82.93 < 15%=$85.13 < 30%=$86.80; Peak Crack: 5%=$29.71 < 15%=$31.25 < 30%=$33.46. |
| `inventory_tightness` | **PASS** | Peak WTI jump: tight(-1.5σ)=+$5.80 vs ample(+1.5σ)=+$2.29 (2.53x); Peak Crack jump: tight=+$2.83 vs ample=+$0.13 (21.31x). |
| `policy_framing` | **PASS** | Champions differing at t=0: 1/6; Fundamental avg signed flow: temp=+0.129 vs perm=+0.265; Macro avg signed flow: temp=+0.084 vs perm=+0.190; End WTI: temp=$84.12 vs perm=$84.87. |
| `var_cascade` | **PASS** | MM VaR-clipped=True (['mm_fundamental_1', 'mm_macro_1']), forced MM liquidation=-13,343 contracts; Week-1 WTI: crowded+VaR=$80.56 < crowded(no-VaR)=$81.16 and < flat+VaR=$83.53. |
| `positive_shock_symmetry` | **PASS** | +1.5 mb/d unwind WTI: w1=$76.63 (vs cut $83.05), trough=$74.58, end=$74.58 < -1.5 mb/d cut end=$84.71; Crack end: expand=$25.26 < cut=$31.11 (champions=6, mean Do=+0.04). |

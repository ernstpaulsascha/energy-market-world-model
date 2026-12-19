# Lucas-Critique Behavioral Sanity Checks Report

- **Generated (UTC):** `2026-12-11T00:09:39.695831+00:00`
- **Model:** `ollama:qwen2.5:32b` (`backend=openai`)
- **Horizon:** `2` weeks | **Seed:** `42`
- **Overall Status:** `FAIL` (4/5 passed)

| Check | Status | Quantitative Summary |
| :--- | :---: | :--- |
| `monotonicity` | **PASS** | Peak WTI: 5%=$82.84 < 15%=$84.39 < 30%=$87.46; Peak Crack: 5%=$29.84 < 15%=$30.30 < 30%=$33.20. |
| `inventory_tightness` | **PASS** | Peak WTI jump: tight(-1.5σ)=+$6.86 vs ample(+1.5σ)=+$2.43 (2.82x); Peak Crack jump: tight=+$3.09 vs ample=+$0.01 (332.31x). |
| `policy_framing` | **PASS** | Champions differing at t=0: 4/6; Fundamental avg signed flow: temp=+0.120 vs perm=+0.218; Macro avg signed flow: temp=+0.098 vs perm=+0.360; End WTI: temp=$83.36 vs perm=$85.52. |
| `var_cascade` | **FAIL** | MM VaR-clipped=True (['mm_macro_1']), forced MM liquidation=-2,095 contracts; Week-1 WTI: crowded+VaR=$80.29 < crowded(no-VaR)=$80.25 and < flat+VaR=$82.88. |
| `positive_shock_symmetry` | **PASS** | +1.5 mb/d unwind WTI: w1=$76.32 (vs cut $83.47), trough=$74.08, end=$74.08 < -1.5 mb/d cut end=$85.69; Crack end: expand=$25.30 < cut=$31.59 (champions=6, mean Do=+0.03). |

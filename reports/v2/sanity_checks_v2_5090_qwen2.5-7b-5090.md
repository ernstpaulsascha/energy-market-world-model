# Lucas-Critique Behavioral Sanity Checks Report

- **Generated (UTC):** `2026-12-10T23:55:24.067156+00:00`
- **Model:** `ollama:qwen2.5:7b` (`backend=openai`)
- **Horizon:** `2` weeks | **Seed:** `42`
- **Overall Status:** `PASS` (5/5 passed)

| Check | Status | Quantitative Summary |
| :--- | :---: | :--- |
| `monotonicity` | **PASS** | Peak WTI: 5%=$83.93 < 15%=$85.67 < 30%=$87.22; Peak Crack: 5%=$30.43 < 15%=$32.75 < 30%=$33.60. |
| `inventory_tightness` | **PASS** | Peak WTI jump: tight(-1.5σ)=+$5.89 vs ample(+1.5σ)=+$1.60 (3.68x); Peak Crack jump: tight=+$2.56 vs ample=+$0.10 (26.46x). |
| `policy_framing` | **PASS** | Champions differing at t=0: 5/6; Fundamental avg signed flow: temp=+0.191 vs perm=+0.451; Macro avg signed flow: temp=+0.106 vs perm=+0.374; End WTI: temp=$84.79 vs perm=$87.97. |
| `var_cascade` | **PASS** | MM VaR-clipped=True (['swap_dealer_1', 'mm_fundamental_1', 'mm_macro_1']), forced MM liquidation=-9,523 contracts; Week-1 WTI: crowded+VaR=$80.00 < crowded(no-VaR)=$80.30 and < flat+VaR=$82.86. |
| `positive_shock_symmetry` | **PASS** | +1.5 mb/d unwind WTI: w1=$76.46 (vs cut $83.69), trough=$74.21, end=$74.21 < -1.5 mb/d cut end=$85.31; Crack end: expand=$24.97 < cut=$31.51 (champions=6, mean Do=+0.17). |

# Day 4 Lucas-Critique Sanity Checks Report

- **Generated (UTC):** `2026-12-07T09:22:40.741788+00:00`
- **Model:** `mock:mock-deterministic` (`backend=mock`)
- **Horizon:** `4` weeks | **Seed:** `42`
- **Overall Status:** `PASS` (4/4 passed)

| Check | Status | Quantitative Summary |
| :--- | :---: | :--- |
| `monotonicity` | **PASS** | Peak WTI: 5%=$84.14 < 15%=$86.10 < 30%=$90.60; Peak Crack: 5%=$30.59 < 15%=$31.73 < 30%=$34.52. |
| `inventory_tightness` | **PASS** | Peak WTI jump: tight(-1.5σ)=+$8.65 vs ample(+1.5σ)=+$4.06 (2.13x); Peak Crack jump: tight=+$2.95 vs ample=+$0.20 (15.12x). |
| `policy_framing` | **PASS** | Champions differing at t=0: 4/4; Fundamental avg signed flow: temp=+0.120 vs perm=+0.253; Macro avg signed flow: temp=+0.271 vs perm=+0.184; End WTI: temp=$85.54 vs perm=$85.30. |
| `var_cascade` | **PASS** | CTA VaR-clipped=True, forced MM liquidation=-58,898 contracts; Week-1 WTI: crowded+VaR=$81.42 < crowded(no-VaR)=$84.61 and < flat+VaR=$84.76. |

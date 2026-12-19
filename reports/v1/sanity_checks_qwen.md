# Lucas-Critique Behavioral Sanity Checks Report

- **Generated (UTC):** `2026-12-07T09:58:47.642238+00:00`
- **Model:** `ollama:qwen2.5:7b` (`backend=openai`)
- **Horizon:** `2` weeks | **Seed:** `42`
- **Overall Status:** `PASS` (4/4 passed)

| Check | Status | Quantitative Summary |
| :--- | :---: | :--- |
| `monotonicity` | **PASS** | Peak WTI: 5%=$83.31 < 15%=$84.39 < 30%=$85.61; Peak Crack: 5%=$31.15 < 15%=$32.33 < 30%=$33.66. |
| `inventory_tightness` | **PASS** | Peak WTI jump: tight(-1.5σ)=+$7.44 vs ample(+1.5σ)=+$2.58 (2.89x); Peak Crack jump: tight=+$3.42 vs ample=+$1.44 (2.38x). |
| `policy_framing` | **PASS** | Champions differing at t=0: 4/4; Fundamental avg signed flow: temp=+0.170 vs perm=+0.500; Macro avg signed flow: temp=+0.106 vs perm=+0.522; End WTI: temp=$83.18 vs perm=$87.90. |
| `var_cascade` | **PASS** | CTA VaR-clipped=True, forced MM liquidation=-25,127 contracts; Week-1 WTI: crowded+VaR=$81.25 < crowded(no-VaR)=$82.52 and < flat+VaR=$84.19. |

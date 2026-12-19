# Lucas-Critique Behavioral Sanity Checks Report

- **Generated (UTC):** `2026-12-09T03:20:34.938648+00:00`
- **Model:** `ollama:qwen2.5:7b` (`backend=openai`)
- **Horizon:** `2` weeks | **Seed:** `42`
- **Overall Status:** `PASS` (4/4 passed)

| Check | Status | Quantitative Summary |
| :--- | :---: | :--- |
| `monotonicity` | **PASS** | Peak WTI: 5%=$82.26 < 15%=$85.43 < 30%=$86.57; Peak Crack: 5%=$29.74 < 15%=$30.86 < 30%=$33.01. |
| `inventory_tightness` | **PASS** | Peak WTI jump: tight(-1.5σ)=+$5.99 vs ample(+1.5σ)=+$1.53 (3.92x); Peak Crack jump: tight=+$2.36 vs ample=+$0.16 (14.77x). |
| `policy_framing` | **PASS** | Champions differing at t=0: 3/4; Fundamental avg signed flow: temp=+0.191 vs perm=+0.370; Macro avg signed flow: temp=+0.106 vs perm=+0.522; End WTI: temp=$83.81 vs perm=$88.03. |
| `var_cascade` | **PASS** | MM VaR-clipped=True (['mm_fundamental_1', 'mm_macro_1']), forced MM liquidation=-10,971 contracts; Week-1 WTI: crowded+VaR=$79.91 < crowded(no-VaR)=$80.27 and < flat+VaR=$82.75. |

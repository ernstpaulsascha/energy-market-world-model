# Layer 3 UCB Counterfactual Exploration Report (`mock`)

- **Generated (UTC):** `2026-12-08T05:16:31.543948+00:00`
- **Models:** `mock, mock-alt` | **Seeds:** `[0, 1]` | **Horizon:** `4`w
- **Grid:** `24` scenarios | **Budget:** `16` rollouts | **UCB β:** `1.5`

## Discovery Efficiency (UCB vs. Random vs. Naive Largest-Shock)

| Strategy | Top-4 Recall @ 8 | Top-4 Recall @ 16 | Mean Recall AUC |
| :--- | ---: | ---: | ---: |
| **UCB (GP Surrogate)** | **50.0%** | **100.0%** | **0.484** |
| Naive Largest-Shock | 75.0% | 75.0% | 0.588 |
| Random Selection | 31.0% | 63.0% | 0.343 |

## Top-5 Discovered Fragility Regimes

| Rank | Scenario ID | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | Peak |ΔCrack| | VaR Cascade | Epistemic Std |
| :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `severe_permanent_tight_crowded` | -3.0 mb/d | permanent | tight | crowded | **16.39** | 4.5% | $5.34 | 2.31 | 0.51 |
| 2 | `severe_temporary_tight_crowded` | -3.0 mb/d | temporary | tight | crowded | **14.32** | 2.7% | $4.30 | 2.37 | 1.55 |
| 3 | `severe_temporary_tight_neutral` | -3.0 mb/d | temporary | tight | neutral | **14.18** | 12.0% | $4.45 | 0.00 | 3.73 |
| 4 | `mild_permanent_ample_crowded` | -0.5 mb/d | permanent | ample | crowded | **13.41** | 3.3% | $0.64 | 2.44 | 0.85 |
| 5 | `severe_permanent_tight_neutral` | -3.0 mb/d | permanent | tight | neutral | **12.98** | 11.0% | $3.89 | 0.00 | 0.79 |

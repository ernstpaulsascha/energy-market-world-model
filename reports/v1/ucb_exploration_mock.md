# Layer 3 UCB Counterfactual Exploration Report (`mock`)

- **Generated (UTC):** `2026-12-09T03:03:35.599209+00:00`
- **Models:** `mock, mock-alt` | **Seeds:** `[0, 1]` | **Horizon:** `4`w
- **Grid:** `24` scenarios | **Budget:** `16` rollouts | **UCB β:** `1.5`

## Discovery Efficiency (UCB vs. Random vs. Naive Largest-Shock)

| Strategy | Top-4 Recall @ 8 | Top-4 Recall @ 16 | Mean Recall AUC |
| :--- | ---: | ---: | ---: |
| **UCB (GP Surrogate)** | **100.0%** | **100.0%** | **0.719** |
| Naive Largest-Shock | 100.0% | 100.0% | 0.787 |
| Random Selection | 29.5% | 65.0% | 0.341 |

## Top-5 Discovered Fragility Regimes

| Rank | Scenario ID | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | Peak |ΔCrack| | VaR Cascade | Epistemic Std |
| :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `severe_permanent_tight_crowded` | -3.0 mb/d | permanent | tight | crowded | **19.83** | 4.5% | $5.34 | 5.00 | 0.59 |
| 2 | `severe_temporary_tight_neutral` | -3.0 mb/d | temporary | tight | neutral | **17.57** | 12.0% | $4.45 | 0.59 | 4.07 |
| 3 | `severe_temporary_tight_crowded` | -3.0 mb/d | temporary | tight | crowded | **16.94** | 2.7% | $4.30 | 4.97 | 3.33 |
| 4 | `severe_permanent_tight_neutral` | -3.0 mb/d | permanent | tight | neutral | **15.06** | 11.0% | $3.89 | 0.07 | 1.45 |
| 5 | `mild_permanent_ample_crowded` | -0.5 mb/d | permanent | ample | crowded | **14.32** | 3.3% | $0.64 | 5.17 | 0.67 |

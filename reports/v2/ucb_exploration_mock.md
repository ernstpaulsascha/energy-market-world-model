# Layer 3 UCB Counterfactual Exploration Report (`mock`)

- **Generated (UTC):** `2026-12-10T07:27:18.497930+00:00`
- **Models:** `mock, mock-alt, mock-third` | **Seeds:** `[0, 1]` | **Horizon:** `4`w
- **Grid:** `40` scenarios | **Budget:** `16` rollouts | **UCB β:** `1.5`

## Discovery Efficiency (UCB vs. Random vs. Naive Largest-Shock)

| Strategy | Top-4 Recall @ 4 | Top-4 Recall @ 8 | Top-4 Recall @ 12 | Top-4 Recall @ 16 | Downside Top-2 @ 8 | Mean Recall AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UCB (GP Surrogate)** | **0.0%** | **50.0%** | **75.0%** | **100.0%** | **100.0%** | **0.484** |
| Naive Largest-Shock | 27.5% | 50.0% | 78.0% | 100.0% | 0.0% | 0.549 |
| Random Selection | 7.0% | 14.0% | 27.0% | 40.0% | 16.0% | 0.188 |

## Top-5 Discovered Fragility Regimes

| Rank | Scenario ID | Direction | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | Peak |ΔCrack| | VaR Cascade | Epistemic Std |
| :---: | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `severe_unwind_temporary_tight_crowded` | downside | +2.0 mb/d | temporary | tight | crowded | **27.87** | 11.0% | $7.66 | 4.61 | 1.48 |
| 2 | `severe_unwind_permanent_tight_crowded` | downside | +2.0 mb/d | permanent | tight | crowded | **27.43** | 11.4% | $8.01 | 3.99 | 3.87 |
| 3 | `severe_permanent_tight_crowded` | upside | -3.0 mb/d | permanent | tight | crowded | **27.21** | 7.8% | $9.96 | 4.71 | 4.24 |
| 4 | `severe_temporary_tight_neutral` | upside | -3.0 mb/d | temporary | tight | neutral | **25.37** | 15.5% | $8.97 | 0.46 | 0.98 |
| 5 | `severe_permanent_tight_neutral` | upside | -3.0 mb/d | permanent | tight | neutral | **23.81** | 15.0% | $8.36 | 0.24 | 2.99 |

## Top-3 Downside VaR-Cascade Regimes (Positive Supply Shocks)

| Rank | Scenario ID | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | VaR Cascade | Discovered by UCB? |
| :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| 1 | `severe_unwind_temporary_tight_crowded` | +2.0 mb/d | temporary | tight | crowded | **27.87** | 11.0% | 4.61 | Yes |
| 2 | `severe_unwind_permanent_tight_crowded` | +2.0 mb/d | permanent | tight | crowded | **27.43** | 11.4% | 3.99 | Yes |
| 3 | `severe_unwind_permanent_ample_crowded` | +2.0 mb/d | permanent | ample | crowded | **21.87** | 6.8% | 4.49 | Yes |

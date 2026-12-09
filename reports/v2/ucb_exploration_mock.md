# Layer 3 UCB Counterfactual Exploration Report (`mock`)

- **Generated (UTC):** `2026-12-09T08:20:57.580860+00:00`
- **Models:** `mock, mock-alt, mock-third` | **Seeds:** `[0, 1]` | **Horizon:** `4`w
- **Grid:** `40` scenarios | **Budget:** `16` rollouts | **UCB β:** `1.5`

## Discovery Efficiency (UCB vs. Random vs. Naive Largest-Shock)

| Strategy | Top-4 Recall @ 8 | Top-4 Recall @ 16 | Mean Recall AUC |
| :--- | ---: | ---: | ---: |
| **UCB (GP Surrogate)** | **50.0%** | **100.0%** | **0.516** |
| Naive Largest-Shock | 25.0% | 100.0% | 0.411 |
| Random Selection | 15.5% | 42.0% | 0.200 |

## Top-5 Discovered Fragility Regimes

| Rank | Scenario ID | Direction | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | Peak |ΔCrack| | VaR Cascade | Epistemic Std |
| :---: | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `severe_unwind_permanent_tight_crowded` | downside | +2.0 mb/d | permanent | tight | crowded | **29.15** | 11.7% | $8.21 | 4.61 | 4.07 |
| 2 | `severe_unwind_temporary_tight_crowded` | downside | +2.0 mb/d | temporary | tight | crowded | **28.93** | 11.4% | $7.88 | 4.85 | 1.81 |
| 3 | `severe_permanent_tight_crowded` | upside | -3.0 mb/d | permanent | tight | crowded | **23.37** | 6.3% | $7.90 | 4.60 | 2.31 |
| 4 | `severe_unwind_permanent_ample_crowded` | downside | +2.0 mb/d | permanent | ample | crowded | **21.38** | 7.1% | $6.24 | 4.02 | 0.43 |
| 5 | `severe_temporary_tight_neutral` | upside | -3.0 mb/d | temporary | tight | neutral | **21.24** | 13.5% | $7.17 | 0.29 | 1.76 |

## Top-3 Downside VaR-Cascade Regimes (Positive Supply Shocks)

| Rank | Scenario ID | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | VaR Cascade | Discovered by UCB? |
| :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| 1 | `severe_unwind_permanent_tight_crowded` | +2.0 mb/d | permanent | tight | crowded | **29.15** | 11.7% | 4.61 | Yes |
| 2 | `severe_unwind_temporary_tight_crowded` | +2.0 mb/d | temporary | tight | crowded | **28.93** | 11.4% | 4.85 | Yes |
| 3 | `severe_unwind_permanent_ample_crowded` | +2.0 mb/d | permanent | ample | crowded | **21.38** | 7.1% | 4.02 | Yes |

# Layer 3 UCB Counterfactual Exploration Report (`v2`)

- **Generated (UTC):** `2026-12-11T02:42:58.958592+00:00`
- **Models:** `qwen2.5-7b-5090, llama3.1-8b-5090, gemma2-9b-5090` | **Seeds:** `[0, 1]` | **Horizon:** `4`w
- **Grid:** `40` scenarios | **Budget:** `16` rollouts | **UCB β:** `1.5`

## Discovery Efficiency (UCB vs. Random vs. Naive Largest-Shock)

| Strategy | Top-4 Recall @ 4 | Top-4 Recall @ 8 | Top-4 Recall @ 12 | Top-4 Recall @ 16 | Downside Top-2 @ 8 | Mean Recall AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UCB (GP Surrogate)** | **0.0%** | **75.0%** | **75.0%** | **100.0%** | **100.0%** | **0.500** |
| Naive Largest-Shock | 11.0% | 25.0% | 64.5% | 100.0% | 0.0% | 0.405 |
| Random Selection | 6.0% | 17.5% | 26.5% | 36.5% | 16.0% | 0.182 |

## Top-5 Discovered Fragility Regimes

| Rank | Scenario ID | Direction | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | Peak |ΔCrack| | VaR Cascade | Epistemic Std |
| :---: | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `severe_permanent_tight_neutral` | upside | -3.0 mb/d | permanent | tight | neutral | **27.03** | 17.5% | $9.32 | 0.13 | 3.96 |
| 2 | `severe_unwind_permanent_tight_crowded` | downside | +2.0 mb/d | permanent | tight | crowded | **26.49** | 16.0% | $8.42 | 1.04 | 3.55 |
| 3 | `severe_unwind_temporary_tight_crowded` | downside | +2.0 mb/d | temporary | tight | crowded | **24.09** | 15.0% | $8.25 | 0.42 | 3.32 |
| 4 | `severe_unwind_permanent_tight_neutral` | downside | +2.0 mb/d | permanent | tight | neutral | **23.37** | 14.0% | $8.49 | 0.42 | 2.55 |
| 5 | `severe_unwind_temporary_tight_neutral` | downside | +2.0 mb/d | temporary | tight | neutral | **22.78** | 13.7% | $8.37 | 0.37 | 2.03 |

## Top-3 Downside VaR-Cascade Regimes (Positive Supply Shocks)

| Rank | Scenario ID | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | VaR Cascade | Discovered by UCB? |
| :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| 1 | `severe_unwind_permanent_tight_crowded` | +2.0 mb/d | permanent | tight | crowded | **26.49** | 16.0% | 1.04 | Yes |
| 2 | `severe_unwind_temporary_tight_crowded` | +2.0 mb/d | temporary | tight | crowded | **24.09** | 15.0% | 0.42 | Yes |
| 3 | `severe_unwind_permanent_tight_neutral` | +2.0 mb/d | permanent | tight | neutral | **23.37** | 14.0% | 0.42 | Yes |

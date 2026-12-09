# Layer 3 UCB Counterfactual Exploration Report (`v1`)

- **Generated (UTC):** `2026-12-08T18:19:32.451423+00:00`
- **Models:** `qwen2.5-7b, llama3.1-8b` | **Seeds:** `[42]` | **Horizon:** `2`w
- **Grid:** `24` scenarios | **Budget:** `16` rollouts | **UCB β:** `1.5`

## Discovery Efficiency (UCB vs. Random vs. Naive Largest-Shock)

| Strategy | Top-4 Recall @ 8 | Top-4 Recall @ 16 | Mean Recall AUC |
| :--- | ---: | ---: | ---: |
| **UCB (GP Surrogate)** | **100.0%** | **100.0%** | **0.734** |
| Naive Largest-Shock | 75.0% | 100.0% | 0.657 |
| Random Selection | 30.0% | 65.5% | 0.337 |

## Top-5 Discovered Fragility Regimes

| Rank | Scenario ID | Shock | Framing | Inventory | COT Crowding | Tail Impact | Peak |ΔWTI| | Peak |ΔCrack| | VaR Cascade | Epistemic Std |
| :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `severe_permanent_tight_neutral` | -3.0 mb/d | permanent | tight | neutral | **15.41** | 11.1% | $4.28 | 0.00 | 2.37 |
| 2 | `severe_temporary_tight_neutral` | -3.0 mb/d | temporary | tight | neutral | **13.19** | 8.8% | $4.36 | 0.00 | 0.96 |
| 3 | `severe_permanent_tight_crowded` | -3.0 mb/d | permanent | tight | crowded | **10.14** | 1.8% | $4.95 | 1.68 | 2.49 |
| 4 | `moderate_permanent_tight_neutral` | -1.5 mb/d | permanent | tight | neutral | **9.61** | 7.3% | $2.29 | 0.00 | 3.72 |
| 5 | `severe_temporary_tight_crowded` | -3.0 mb/d | temporary | tight | crowded | **9.40** | 1.6% | $4.33 | 1.75 | 0.09 |

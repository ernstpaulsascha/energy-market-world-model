# 32B VaR Cascade Sanity Check — Supplemental Isolation Diagnostic

- **Fixed Scenario:** Controlled state on `2023-06-16`, `seed=42`, 2-week horizon; strictly reuses cached LLM responses (`54` cache hits, `0` new API calls).
- **Exact Reproduction:** Reproduces `outcome.passed = False` from the original `4/5` behavioral check (`sanity_checks_v2_5090_qwen2.5-32b-5090.md`). The original check result is preserved unchanged; this report provides an engine-level isolation analysis.

## Original Three-Way Comparison

| Scenario | Week 1 WTI ($/bbl) | Week 2 WTI ($/bbl) | Week 1 MM Forced Liquidation (Contracts) | Tightness Multiplier |
| :--- | ---: | ---: | ---: | ---: |
| `crowded_var` | 80.2936 | 78.6204 | -2094.570 | 0.860708 |
| `crowded_no_constraints` | 80.2504 | 78.5092 | 0.000 | 1.000000 |
| `flat_var` | 82.8809 | 82.0049 | 0.000 | 0.860708 |

Actual comparison: `$80.2936 > $80.2504` (`+$0.0432/bbl`), causing the strict price-ordering assertion (`amplified_vs_novar`) to evaluate to `False`.

## Controlled Isolation (Identical Orders, Supply & Initial Positions)

- Week 1 trader orders identical across both crowded runs: `True`; net physical supply identical: `True`.
- The table below toggles only the **VaR position cap** and the **inventory tightness multiplier** inside Layer 1 (keeping all other physical constraints enabled and making zero new LLM calls):

| VaR Cap Enabled | Tightness Multiplier Enabled | Week 1 WTI ($/bbl) | MM Forced Liquidation (Contracts) |
| :---: | :---: | ---: | ---: |
| `True` | `True` | 80.2936 | -2094.570 |
| `False` | `True` | 80.4055 | 0.000 |
| `True` | `False` | 80.1387 | -2094.570 |
| `False` | `False` | 80.2504 | 0.000 |

- **Isolated VaR liquidation price impact** (holding tightness fixed): **`-$0.1119/bbl`**.
- **Isolated tightness-multiplier price impact** (holding VaR fixed): **`+$0.1549/bbl`**.

## Log-Return Decomposition (Constrained minus Unconstrained)

| Component (`crowded_var − crowded_no_constraints`) | Log-Return Delta |
| :--- | ---: |
| `intercept` | +0.0000000000 |
| `inventory` | +0.0000000000 |
| `physical_supply` | +0.0019315402 |
| `producer_flow` | +0.0000000000 |
| `swap_flow` | +0.0000000000 |
| `managed_money_flow` | -0.0013927623 |
| `return_cap` | +0.0000000000 |

## Conclusion

Holding orders and all other constraints fixed, the VaR volatility-stop mechanism **did fire** (`-2,094.57` Managed Money contracts liquidated) and **did push WTI lower (`-$0.1119/bbl`)**. However, because the original sanity check used `enforce_constraints=False` as its "no-VaR" baseline, it simultaneously reset the inventory tightness multiplier from `0.8607` to `1.0000` at the `+0.5σ` initial inventory state — adding `+$0.1549/bbl` of supply-impact offset that masked the `-$0.1119/bbl` VaR selloff. The original `4/5` check record is preserved for full transparency.

## Related Artifacts

- [Full trajectory & engine decomposition (`var_cascade_32b_diagnostic.json`)](var_cascade_32b_diagnostic.json)
- [Per-trader orders & forced liquidation ledger (`var_cascade_32b_trader_ledger.csv`)](var_cascade_32b_trader_ledger.csv)
- [Original 32B behavioral check (`sanity_checks_v2_5090_qwen2.5-32b-5090.md`)](sanity_checks_v2_5090_qwen2.5-32b-5090.md)

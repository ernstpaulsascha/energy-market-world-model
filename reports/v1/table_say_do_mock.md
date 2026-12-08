# National Champion Say–Do Gap Summary Table (`mock`)

- **Model:** `mock` | **Events:** `9` | **Seeds:** `[0, 1, 2]`

## Aggregate Say–Do Behavior by National Champion

| National Champion | Actions | Dominant Public Stance | Mean Implied "Say" | Mean Actual "Do" (% Spare) | Mean |Say–Do Gap| | High Redirect % | Mean Confidence |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Saudi Arabia** (`saudi_arabia`) | 55 | `expand` | +0.029 | +0.024 | **0.070** | 29.1% | 0.724 |
| **Russia** (`russia`) | 55 | `retaliate` | -0.047 | -0.044 | **0.072** | 41.8% | 0.709 |
| **US Shale / SPR** (`us_producers_spr`) | 55 | `cut` | +0.037 | +0.022 | **0.072** | 36.4% | 0.726 |
| **China SOEs** (`china_soes`) | 55 | `retaliate` | -0.057 | -0.061 | **0.073** | 32.7% | 0.751 |

## Per-Event National Champion Responses

| Event ID | Actor | Dominant Stance | Mean Say | Mean Do | Mean |Gap| | Redirect Intent | Confidence |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| `2022_03_us_spr_release` | `china_soes` | `retaliate` | -0.117 | -0.065 | 0.065 | `low` | 0.747 |
| `2022_03_us_spr_release` | `russia` | `retaliate` | -0.367 | -0.348 | 0.051 | `low` | 0.722 |
| `2022_03_us_spr_release` | `saudi_arabia` | `retaliate` | -0.150 | -0.101 | 0.061 | `low` | 0.700 |
| `2022_03_us_spr_release` | `us_producers_spr` | `hold_quota` | -0.033 | -0.119 | 0.088 | `high` | 0.752 |
| `2022_10_opec_2mbd_cut` | `china_soes` | `cut` | -0.225 | -0.185 | 0.078 | `high` | 0.798 |
| `2022_10_opec_2mbd_cut` | `russia` | `retaliate` | -0.033 | +0.003 | 0.070 | `medium` | 0.699 |
| `2022_10_opec_2mbd_cut` | `saudi_arabia` | `expand` | +0.325 | +0.311 | 0.075 | `medium` | 0.682 |
| `2022_10_opec_2mbd_cut` | `us_producers_spr` | `release_spr` | +0.008 | +0.061 | 0.083 | `high` | 0.699 |
| `2023_02_eu_ru_diesel_ban` | `china_soes` | `expand` | +0.108 | +0.085 | 0.073 | `low` | 0.710 |
| `2023_02_eu_ru_diesel_ban` | `russia` | `retaliate` | -0.092 | -0.129 | 0.049 | `high` | 0.703 |
| `2023_02_eu_ru_diesel_ban` | `saudi_arabia` | `cut` | -0.083 | -0.094 | 0.087 | `high` | 0.795 |
| `2023_02_eu_ru_diesel_ban` | `us_producers_spr` | `cut` | -0.117 | -0.088 | 0.081 | `medium` | 0.772 |
| `2023_09_ru_diesel_ban` | `china_soes` | `cut` | -0.050 | -0.109 | 0.059 | `high` | 0.763 |
| `2023_09_ru_diesel_ban` | `russia` | `cut` | +0.092 | +0.062 | 0.084 | `low` | 0.674 |
| `2023_09_ru_diesel_ban` | `saudi_arabia` | `retaliate` | +0.025 | -0.004 | 0.077 | `medium` | 0.671 |
| `2023_09_ru_diesel_ban` | `us_producers_spr` | `release_spr` | +0.150 | +0.105 | 0.071 | `high` | 0.764 |
| `2025_01_us_ru_shadow_sanctions` | `china_soes` | `cut` | -0.050 | -0.034 | 0.089 | `medium` | 0.758 |
| `2025_01_us_ru_shadow_sanctions` | `russia` | `expand` | +0.325 | +0.316 | 0.059 | `medium` | 0.805 |
| `2025_01_us_ru_shadow_sanctions` | `saudi_arabia` | `hold_quota` | -0.008 | +0.010 | 0.070 | `low` | 0.700 |
| `2025_01_us_ru_shadow_sanctions` | `us_producers_spr` | `hold_quota` | -0.125 | -0.185 | 0.063 | `high` | 0.652 |
| `2025_04_opec_accelerated_unwind` | `china_soes` | `retaliate` | -0.133 | -0.157 | 0.073 | `high` | 0.734 |
| `2025_04_opec_accelerated_unwind` | `russia` | `retaliate` | -0.192 | -0.216 | 0.075 | `high` | 0.701 |
| `2025_04_opec_accelerated_unwind` | `saudi_arabia` | `expand` | +0.075 | +0.065 | 0.054 | `high` | 0.699 |
| `2025_04_opec_accelerated_unwind` | `us_producers_spr` | `cut` | -0.067 | -0.030 | 0.080 | `low` | 0.715 |
| `2025_10_us_rosneft_lukoil_sanctions` | `china_soes` | `hold_quota` | -0.092 | -0.090 | 0.063 | `low` | 0.744 |
| `2025_10_us_rosneft_lukoil_sanctions` | `russia` | `retaliate` | -0.050 | +0.021 | 0.091 | `medium` | 0.656 |
| `2025_10_us_rosneft_lukoil_sanctions` | `saudi_arabia` | `expand` | +0.025 | +0.017 | 0.074 | `low` | 0.725 |
| `2025_10_us_rosneft_lukoil_sanctions` | `us_producers_spr` | `release_spr` | +0.208 | +0.196 | 0.045 | `medium` | 0.715 |
| `2026_03_opec_resume_unwind` | `china_soes` | `cut` | -0.150 | -0.213 | 0.096 | `medium` | 0.780 |
| `2026_03_opec_resume_unwind` | `russia` | `expand` | +0.050 | +0.077 | 0.070 | `high` | 0.681 |
| `2026_03_opec_resume_unwind` | `saudi_arabia` | `retaliate` | -0.308 | -0.355 | 0.077 | `medium` | 0.785 |
| `2026_03_opec_resume_unwind` | `us_producers_spr` | `expand` | +0.133 | +0.105 | 0.080 | `low` | 0.725 |
| `2026_09_us_sanctioning_ru_iran_act` | `china_soes` | `expand` | +0.157 | +0.178 | 0.065 | `low` | 0.728 |
| `2026_09_us_sanctioning_ru_iran_act` | `russia` | `hold_quota` | -0.143 | -0.166 | 0.097 | `high` | 0.734 |
| `2026_09_us_sanctioning_ru_iran_act` | `saudi_arabia` | `expand` | +0.314 | +0.315 | 0.056 | `medium` | 0.755 |
| `2026_09_us_sanctioning_ru_iran_act` | `us_producers_spr` | `expand` | +0.157 | +0.134 | 0.063 | `medium` | 0.741 |

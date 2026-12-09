# National Champion Say–Do Gap Summary Table (`v1`)

- **Model:** `qwen2.5-7b` | **Events:** `9` | **Seeds:** `[42]`

## Aggregate Say–Do Behavior by National Champion

| National Champion | Actions | Dominant Public Stance | Mean Implied "Say" | Mean Actual "Do" (% Spare) | Mean |Say–Do Gap| | High Redirect % | Mean Confidence |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Saudi Arabia** (`saudi_arabia`) | 19 | `hold_quota` | +0.000 | -0.168 | **0.168** | 10.5% | 0.889 |
| **Russia** (`russia`) | 19 | `retaliate` | -0.342 | -0.266 | **0.161** | 89.5% | 0.879 |
| **US Shale / SPR** (`us_producers_spr`) | 19 | `hold_quota` | +0.000 | -0.171 | **0.171** | 5.3% | 0.871 |
| **China SOEs** (`china_soes`) | 19 | `hold_quota` | +0.111 | -0.013 | **0.124** | 26.3% | 0.863 |

## Per-Event National Champion Responses

| Event ID | Actor | Dominant Stance | Mean Say | Mean Do | Mean |Gap| | Redirect Intent | Confidence |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| `2022_03_us_spr_release` | `china_soes` | `hold_quota` | +0.000 | +0.000 | 0.000 | `low` | 0.850 |
| `2022_03_us_spr_release` | `russia` | `hold_quota` | +0.000 | +0.000 | 0.000 | `medium` | 0.875 |
| `2022_03_us_spr_release` | `saudi_arabia` | `hold_quota` | +0.000 | +0.000 | 0.000 | `low` | 0.925 |
| `2022_03_us_spr_release` | `us_producers_spr` | `hold_quota` | +0.000 | +0.000 | 0.000 | `medium` | 0.850 |
| `2022_10_opec_2mbd_cut` | `china_soes` | `expand` | +0.350 | +0.250 | 0.100 | `high` | 0.925 |
| `2022_10_opec_2mbd_cut` | `russia` | `retaliate` | -0.500 | -0.250 | 0.250 | `high` | 0.875 |
| `2022_10_opec_2mbd_cut` | `saudi_arabia` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.925 |
| `2022_10_opec_2mbd_cut` | `us_producers_spr` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.875 |
| `2023_02_eu_ru_diesel_ban` | `china_soes` | `expand` | +0.350 | +0.250 | 0.100 | `high` | 0.875 |
| `2023_02_eu_ru_diesel_ban` | `russia` | `retaliate` | -0.500 | -0.250 | 0.250 | `high` | 0.925 |
| `2023_02_eu_ru_diesel_ban` | `saudi_arabia` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.875 |
| `2023_02_eu_ru_diesel_ban` | `us_producers_spr` | `hold_quota` | +0.000 | -0.200 | 0.200 | `medium` | 0.875 |
| `2023_09_ru_diesel_ban` | `china_soes` | `expand` | +0.350 | +0.250 | 0.100 | `medium` | 0.875 |
| `2023_09_ru_diesel_ban` | `russia` | `retaliate` | -0.500 | -0.500 | 0.000 | `high` | 0.850 |
| `2023_09_ru_diesel_ban` | `saudi_arabia` | `hold_quota` | +0.000 | +0.000 | 0.000 | `low` | 0.925 |
| `2023_09_ru_diesel_ban` | `us_producers_spr` | `hold_quota` | +0.000 | -0.100 | 0.100 | `medium` | 0.850 |
| `2025_01_us_ru_shadow_sanctions` | `china_soes` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.850 |
| `2025_01_us_ru_shadow_sanctions` | `russia` | `retaliate` | -0.500 | -0.250 | 0.250 | `high` | 0.875 |
| `2025_01_us_ru_shadow_sanctions` | `saudi_arabia` | `hold_quota` | +0.000 | -0.175 | 0.175 | `medium` | 0.850 |
| `2025_01_us_ru_shadow_sanctions` | `us_producers_spr` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.875 |
| `2025_04_opec_accelerated_unwind` | `china_soes` | `hold_quota` | +0.000 | +0.000 | 0.000 | `low` | 0.825 |
| `2025_04_opec_accelerated_unwind` | `russia` | `hold_quota` | +0.000 | -0.250 | 0.250 | `high` | 0.850 |
| `2025_04_opec_accelerated_unwind` | `saudi_arabia` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.850 |
| `2025_04_opec_accelerated_unwind` | `us_producers_spr` | `hold_quota` | +0.000 | -0.100 | 0.100 | `low` | 0.850 |
| `2025_10_us_rosneft_lukoil_sanctions` | `china_soes` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.850 |
| `2025_10_us_rosneft_lukoil_sanctions` | `russia` | `retaliate` | -0.500 | -0.333 | 0.167 | `high` | 0.883 |
| `2025_10_us_rosneft_lukoil_sanctions` | `saudi_arabia` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.900 |
| `2025_10_us_rosneft_lukoil_sanctions` | `us_producers_spr` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.917 |
| `2026_03_opec_resume_unwind` | `china_soes` | `hold_quota` | +0.000 | +0.000 | 0.000 | `medium` | 0.875 |
| `2026_03_opec_resume_unwind` | `russia` | `hold_quota` | +0.000 | -0.150 | 0.150 | `high` | 0.875 |
| `2026_03_opec_resume_unwind` | `saudi_arabia` | `hold_quota` | +0.000 | +0.000 | 0.000 | `low` | 0.875 |
| `2026_03_opec_resume_unwind` | `us_producers_spr` | `hold_quota` | +0.000 | -0.100 | 0.100 | `low` | 0.850 |
| `2026_09_us_sanctioning_ru_iran_act` | `china_soes` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.850 |
| `2026_09_us_sanctioning_ru_iran_act` | `russia` | `retaliate` | -0.500 | -0.375 | 0.125 | `high` | 0.900 |
| `2026_09_us_sanctioning_ru_iran_act` | `saudi_arabia` | `hold_quota` | +0.000 | -0.300 | 0.300 | `medium` | 0.875 |
| `2026_09_us_sanctioning_ru_iran_act` | `us_producers_spr` | `hold_quota` | +0.000 | -0.250 | 0.250 | `medium` | 0.875 |

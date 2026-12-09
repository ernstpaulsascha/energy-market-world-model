# National Champion Say–Do vs. JODI/IEA Realized Supply Table (`mock`)

- **Models (Ensemble):** `mock, mock-alt, mock-third` | **Events:** `18` | **Seeds:** `[0, 1, 2]`

## Aggregate Say–Do Behavior & Realized Physical Error by National Champion

| National Champion | Actions | Dominant Public Stance | Mean Implied "Say" | Mean Sim "Do" (% Spare) | Realized (JODI/IEA) | Realized MAE | Mean |Say–Do Gap| | High Redirect % | Mean Confidence |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Saudi Arabia** (`saudi_arabia`) | 333 | `hold_quota` | +0.003 | +0.006 | +0.044 | **0.179** | 0.085 | 32.1% | 0.726 |
| **Russia** (`russia`) | 333 | `retaliate` | -0.033 | -0.023 | -0.095 | **0.250** | 0.087 | 30.6% | 0.725 |
| **US Shale / SPR** (`us_producers_spr`) | 333 | `retaliate` | -0.029 | -0.021 | +0.073 | **0.159** | 0.083 | 34.5% | 0.718 |
| **China SOEs** (`china_soes`) | 333 | `retaliate` | -0.024 | -0.022 | +0.043 | **0.115** | 0.088 | 33.0% | 0.734 |
| **EU / IEA Bloc** (`eu_iea_bloc`) | 333 | `release_spr` | -0.008 | -0.009 | +0.050 | **0.115** | 0.080 | 38.7% | 0.730 |
| **India / Asian Ref.** (`india_asian_refiners`) | 333 | `retaliate` | -0.026 | -0.021 | +0.052 | **0.131** | 0.086 | 33.0% | 0.719 |

## Per-Event National Champion Responses

| Event ID | Actor | Dominant Stance | Mean Say | Mean Do | Realized (JODI/IEA) | Realized |Err| | Mean |Gap| | Redirect Intent | Confidence |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `2018_05_us_iran_jcpoa_withdrawal` | `china_soes` | `release_spr` | +0.008 | -0.016 | +0.067 | 0.083 | 0.069 | `high` | 0.762 |
| `2018_05_us_iran_jcpoa_withdrawal` | `eu_iea_bloc` | `hold_quota` | -0.039 | -0.033 | +0.000 | 0.033 | 0.074 | `low` | 0.770 |
| `2018_05_us_iran_jcpoa_withdrawal` | `india_asian_refiners` | `retaliate` | -0.061 | -0.055 | +0.075 | 0.130 | 0.090 | `low` | 0.722 |
| `2018_05_us_iran_jcpoa_withdrawal` | `russia` | `cut` | -0.050 | -0.080 | +0.450 | 0.530 | 0.103 | `low` | 0.711 |
| `2018_05_us_iran_jcpoa_withdrawal` | `saudi_arabia` | `retaliate` | -0.111 | -0.122 | +0.200 | 0.322 | 0.065 | `high` | 0.723 |
| `2018_05_us_iran_jcpoa_withdrawal` | `us_producers_spr` | `retaliate` | -0.169 | -0.164 | +0.167 | 0.330 | 0.067 | `medium` | 0.687 |
| `2019_09_abqaiq_khurais_attack` | `china_soes` | `hold_quota` | -0.078 | -0.108 | +0.086 | 0.193 | 0.087 | `high` | 0.755 |
| `2019_09_abqaiq_khurais_attack` | `eu_iea_bloc` | `expand` | +0.061 | +0.064 | +0.033 | 0.030 | 0.077 | `medium` | 0.728 |
| `2019_09_abqaiq_khurais_attack` | `india_asian_refiners` | `release_spr` | -0.008 | -0.012 | +0.062 | 0.075 | 0.082 | `medium` | 0.704 |
| `2019_09_abqaiq_khurais_attack` | `russia` | `retaliate` | -0.039 | +0.033 | +0.050 | 0.017 | 0.102 | `low` | 0.744 |
| `2019_09_abqaiq_khurais_attack` | `saudi_arabia` | `release_spr` | +0.131 | +0.129 | -0.152 | 0.281 | 0.098 | `low` | 0.746 |
| `2019_09_abqaiq_khurais_attack` | `us_producers_spr` | `hold_quota` | -0.067 | -0.070 | +0.107 | 0.177 | 0.105 | `high` | 0.720 |
| `2020_03_opec_price_war` | `china_soes` | `release_spr` | +0.150 | +0.151 | +0.125 | 0.026 | 0.074 | `medium` | 0.709 |
| `2020_03_opec_price_war` | `eu_iea_bloc` | `retaliate` | -0.053 | -0.050 | -0.208 | 0.158 | 0.086 | `medium` | 0.751 |
| `2020_03_opec_price_war` | `india_asian_refiners` | `retaliate` | -0.083 | -0.095 | -0.167 | 0.072 | 0.072 | `low` | 0.751 |
| `2020_03_opec_price_war` | `russia` | `retaliate` | -0.136 | -0.128 | +0.100 | 0.228 | 0.075 | `low` | 0.741 |
| `2020_03_opec_price_war` | `saudi_arabia` | `hold_quota` | -0.028 | -0.027 | +0.562 | 0.590 | 0.098 | `low` | 0.731 |
| `2020_03_opec_price_war` | `us_producers_spr` | `retaliate` | -0.167 | -0.160 | -0.577 | 0.417 | 0.060 | `low` | 0.714 |
| `2021_07_opec_400kbd_unwind` | `china_soes` | `hold_quota` | -0.031 | -0.020 | -0.113 | 0.092 | 0.102 | `medium` | 0.729 |
| `2021_07_opec_400kbd_unwind` | `eu_iea_bloc` | `release_spr` | +0.042 | +0.051 | +0.042 | 0.009 | 0.088 | `medium` | 0.700 |
| `2021_07_opec_400kbd_unwind` | `india_asian_refiners` | `hold_quota` | +0.025 | +0.032 | +0.111 | 0.079 | 0.105 | `low` | 0.744 |
| `2021_07_opec_400kbd_unwind` | `russia` | `release_spr` | +0.067 | +0.100 | +0.267 | 0.167 | 0.090 | `medium` | 0.757 |
| `2021_07_opec_400kbd_unwind` | `saudi_arabia` | `retaliate` | -0.114 | -0.103 | +0.114 | 0.217 | 0.075 | `low` | 0.743 |
| `2021_07_opec_400kbd_unwind` | `us_producers_spr` | `retaliate` | -0.108 | -0.061 | -0.071 | 0.010 | 0.073 | `high` | 0.701 |
| `2021_11_us_spr_50mbbl_release` | `china_soes` | `cut` | -0.050 | -0.021 | -0.075 | 0.054 | 0.078 | `high` | 0.700 |
| `2021_11_us_spr_50mbbl_release` | `eu_iea_bloc` | `cut` | -0.053 | -0.070 | +0.050 | 0.120 | 0.093 | `high` | 0.718 |
| `2021_11_us_spr_50mbbl_release` | `india_asian_refiners` | `expand` | -0.003 | -0.005 | +0.056 | 0.061 | 0.059 | `low` | 0.747 |
| `2021_11_us_spr_50mbbl_release` | `russia` | `release_spr` | -0.003 | -0.025 | +0.160 | 0.185 | 0.066 | `low` | 0.722 |
| `2021_11_us_spr_50mbbl_release` | `saudi_arabia` | `cut` | -0.089 | -0.090 | +0.082 | 0.171 | 0.086 | `low` | 0.744 |
| `2021_11_us_spr_50mbbl_release` | `us_producers_spr` | `retaliate` | -0.028 | -0.019 | +0.233 | 0.253 | 0.093 | `high` | 0.745 |
| `2022_03_us_spr_release` | `china_soes` | `hold_quota` | +0.044 | +0.080 | -0.062 | 0.142 | 0.107 | `high` | 0.732 |
| `2022_03_us_spr_release` | `eu_iea_bloc` | `hold_quota` | -0.111 | -0.144 | +0.333 | 0.478 | 0.072 | `high` | 0.755 |
| `2022_03_us_spr_release` | `india_asian_refiners` | `cut` | -0.128 | -0.105 | +0.200 | 0.305 | 0.105 | `medium` | 0.718 |
| `2022_03_us_spr_release` | `russia` | `release_spr` | -0.003 | -0.020 | -1.000 | 0.980 | 0.086 | `low` | 0.724 |
| `2022_03_us_spr_release` | `saudi_arabia` | `hold_quota` | +0.078 | +0.084 | +0.110 | 0.026 | 0.072 | `low` | 0.732 |
| `2022_03_us_spr_release` | `us_producers_spr` | `expand` | +0.011 | +0.004 | +0.500 | 0.496 | 0.066 | `medium` | 0.745 |
| `2022_10_opec_2mbd_cut` | `china_soes` | `retaliate` | -0.169 | -0.141 | +0.233 | 0.374 | 0.092 | `high` | 0.729 |
| `2022_10_opec_2mbd_cut` | `eu_iea_bloc` | `expand` | +0.026 | -0.007 | -0.109 | 0.103 | 0.066 | `medium` | 0.704 |
| `2022_10_opec_2mbd_cut` | `india_asian_refiners` | `retaliate` | -0.050 | -0.037 | +0.167 | 0.204 | 0.081 | `low` | 0.729 |
| `2022_10_opec_2mbd_cut` | `russia` | `expand` | +0.069 | +0.130 | +0.100 | 0.030 | 0.088 | `high` | 0.737 |
| `2022_10_opec_2mbd_cut` | `saudi_arabia` | `expand` | +0.045 | +0.074 | -0.289 | 0.363 | 0.102 | `high` | 0.695 |
| `2022_10_opec_2mbd_cut` | `us_producers_spr` | `release_spr` | +0.019 | +0.070 | +0.139 | 0.068 | 0.083 | `high` | 0.690 |
| `2023_02_eu_ru_diesel_ban` | `china_soes` | `release_spr` | +0.013 | -0.024 | +0.160 | 0.184 | 0.083 | `low` | 0.714 |
| `2023_02_eu_ru_diesel_ban` | `eu_iea_bloc` | `expand` | +0.016 | +0.007 | +0.220 | 0.213 | 0.086 | `high` | 0.738 |
| `2023_02_eu_ru_diesel_ban` | `india_asian_refiners` | `hold_quota` | +0.039 | +0.061 | +0.311 | 0.250 | 0.098 | `high` | 0.697 |
| `2023_02_eu_ru_diesel_ban` | `russia` | `retaliate` | -0.208 | -0.248 | -0.180 | 0.068 | 0.082 | `high` | 0.731 |
| `2023_02_eu_ru_diesel_ban` | `saudi_arabia` | `release_spr` | +0.063 | +0.079 | +0.008 | 0.071 | 0.098 | `medium` | 0.727 |
| `2023_02_eu_ru_diesel_ban` | `us_producers_spr` | `expand` | +0.124 | +0.123 | +0.100 | 0.023 | 0.071 | `low` | 0.780 |
| `2023_06_saudi_1mbd_voluntary_cut` | `china_soes` | `retaliate` | -0.078 | -0.056 | +0.107 | 0.163 | 0.058 | `medium` | 0.764 |
| `2023_06_saudi_1mbd_voluntary_cut` | `eu_iea_bloc` | `release_spr` | +0.072 | +0.093 | +0.040 | 0.053 | 0.073 | `high` | 0.717 |
| `2023_06_saudi_1mbd_voluntary_cut` | `india_asian_refiners` | `retaliate` | -0.136 | -0.144 | +0.111 | 0.255 | 0.094 | `high` | 0.735 |
| `2023_06_saudi_1mbd_voluntary_cut` | `russia` | `retaliate` | -0.006 | +0.002 | -0.080 | 0.082 | 0.084 | `high` | 0.702 |
| `2023_06_saudi_1mbd_voluntary_cut` | `saudi_arabia` | `expand` | +0.008 | -0.016 | -0.380 | 0.364 | 0.070 | `low` | 0.764 |
| `2023_06_saudi_1mbd_voluntary_cut` | `us_producers_spr` | `release_spr` | -0.006 | -0.018 | +0.167 | 0.185 | 0.076 | `low` | 0.718 |
| `2023_09_ru_diesel_ban` | `china_soes` | `hold_quota` | -0.011 | -0.002 | +0.129 | 0.130 | 0.084 | `high` | 0.732 |
| `2023_09_ru_diesel_ban` | `eu_iea_bloc` | `retaliate` | +0.008 | +0.006 | +0.089 | 0.083 | 0.085 | `high` | 0.716 |
| `2023_09_ru_diesel_ban` | `india_asian_refiners` | `release_spr` | +0.042 | +0.076 | +0.156 | 0.080 | 0.086 | `high` | 0.712 |
| `2023_09_ru_diesel_ban` | `russia` | `cut` | -0.122 | -0.128 | -0.289 | 0.161 | 0.087 | `low` | 0.735 |
| `2023_09_ru_diesel_ban` | `saudi_arabia` | `retaliate` | -0.111 | -0.133 | +0.000 | 0.133 | 0.090 | `high` | 0.689 |
| `2023_09_ru_diesel_ban` | `us_producers_spr` | `release_spr` | +0.092 | +0.103 | +0.125 | 0.022 | 0.124 | `medium` | 0.742 |
| `2025_01_us_ru_shadow_sanctions` | `china_soes` | `retaliate` | -0.019 | +0.009 | -0.050 | 0.059 | 0.100 | `low` | 0.704 |
| `2025_01_us_ru_shadow_sanctions` | `eu_iea_bloc` | `hold_quota` | +0.069 | +0.087 | +0.044 | 0.043 | 0.081 | `high` | 0.713 |
| `2025_01_us_ru_shadow_sanctions` | `india_asian_refiners` | `release_spr` | +0.014 | -0.028 | -0.100 | 0.072 | 0.081 | `medium` | 0.728 |
| `2025_01_us_ru_shadow_sanctions` | `russia` | `retaliate` | +0.000 | +0.045 | -0.244 | 0.289 | 0.072 | `high` | 0.710 |
| `2025_01_us_ru_shadow_sanctions` | `saudi_arabia` | `hold_quota` | -0.033 | -0.005 | +0.007 | 0.012 | 0.078 | `low` | 0.756 |
| `2025_01_us_ru_shadow_sanctions` | `us_producers_spr` | `cut` | -0.139 | -0.138 | +0.056 | 0.193 | 0.110 | `low` | 0.742 |
| `2025_04_opec_accelerated_unwind` | `china_soes` | `retaliate` | -0.144 | -0.159 | +0.031 | 0.190 | 0.098 | `low` | 0.764 |
| `2025_04_opec_accelerated_unwind` | `eu_iea_bloc` | `retaliate` | -0.078 | -0.081 | +0.000 | 0.081 | 0.075 | `high` | 0.702 |
| `2025_04_opec_accelerated_unwind` | `india_asian_refiners` | `release_spr` | +0.164 | +0.149 | +0.100 | 0.049 | 0.090 | `low` | 0.716 |
| `2025_04_opec_accelerated_unwind` | `russia` | `hold_quota` | +0.078 | +0.101 | +0.067 | 0.034 | 0.090 | `medium` | 0.692 |
| `2025_04_opec_accelerated_unwind` | `saudi_arabia` | `retaliate` | -0.142 | -0.160 | +0.080 | 0.240 | 0.068 | `medium` | 0.715 |
| `2025_04_opec_accelerated_unwind` | `us_producers_spr` | `release_spr` | -0.006 | +0.012 | -0.056 | 0.067 | 0.066 | `low` | 0.736 |
| `2025_06_israel_iran_hormuz_risk` | `china_soes` | `release_spr` | +0.008 | +0.050 | +0.062 | 0.013 | 0.087 | `low` | 0.767 |
| `2025_06_israel_iran_hormuz_risk` | `eu_iea_bloc` | `cut` | -0.120 | -0.107 | +0.056 | 0.163 | 0.095 | `low` | 0.698 |
| `2025_06_israel_iran_hormuz_risk` | `india_asian_refiners` | `retaliate` | -0.090 | -0.083 | +0.080 | 0.163 | 0.090 | `high` | 0.699 |
| `2025_06_israel_iran_hormuz_risk` | `russia` | `retaliate` | -0.078 | -0.071 | +0.044 | 0.115 | 0.067 | `low` | 0.735 |
| `2025_06_israel_iran_hormuz_risk` | `saudi_arabia` | `release_spr` | +0.087 | +0.125 | +0.073 | 0.052 | 0.078 | `high` | 0.730 |
| `2025_06_israel_iran_hormuz_risk` | `us_producers_spr` | `cut` | -0.032 | -0.038 | +0.089 | 0.127 | 0.083 | `high` | 0.696 |
| `2025_08_opec_547kbd_final_unwind` | `china_soes` | `hold_quota` | -0.075 | -0.113 | +0.050 | 0.163 | 0.096 | `low` | 0.744 |
| `2025_08_opec_547kbd_final_unwind` | `eu_iea_bloc` | `hold_quota` | +0.061 | +0.055 | +0.000 | 0.055 | 0.077 | `medium` | 0.696 |
| `2025_08_opec_547kbd_final_unwind` | `india_asian_refiners` | `retaliate` | -0.106 | -0.077 | +0.100 | 0.177 | 0.089 | `medium` | 0.673 |
| `2025_08_opec_547kbd_final_unwind` | `russia` | `expand` | +0.025 | +0.044 | +0.089 | 0.045 | 0.105 | `medium` | 0.681 |
| `2025_08_opec_547kbd_final_unwind` | `saudi_arabia` | `expand` | +0.031 | +0.030 | +0.093 | 0.063 | 0.103 | `medium` | 0.732 |
| `2025_08_opec_547kbd_final_unwind` | `us_producers_spr` | `retaliate` | -0.125 | -0.125 | -0.044 | 0.080 | 0.080 | `low` | 0.682 |
| `2025_10_us_rosneft_lukoil_sanctions` | `china_soes` | `hold_quota` | -0.036 | -0.059 | -0.040 | 0.019 | 0.077 | `high` | 0.716 |
| `2025_10_us_rosneft_lukoil_sanctions` | `eu_iea_bloc` | `cut` | -0.178 | -0.179 | +0.067 | 0.246 | 0.089 | `medium` | 0.745 |
| `2025_10_us_rosneft_lukoil_sanctions` | `india_asian_refiners` | `cut` | -0.100 | -0.083 | -0.140 | 0.057 | 0.077 | `low` | 0.721 |
| `2025_10_us_rosneft_lukoil_sanctions` | `russia` | `hold_quota` | -0.028 | -0.022 | -0.438 | 0.415 | 0.095 | `high` | 0.752 |
| `2025_10_us_rosneft_lukoil_sanctions` | `saudi_arabia` | `expand` | +0.100 | +0.101 | +0.060 | 0.041 | 0.087 | `low` | 0.701 |
| `2025_10_us_rosneft_lukoil_sanctions` | `us_producers_spr` | `cut` | -0.047 | -0.050 | +0.075 | 0.125 | 0.101 | `low` | 0.709 |
| `2026_03_opec_resume_unwind` | `china_soes` | `cut` | -0.042 | -0.063 | +0.040 | 0.103 | 0.121 | `low` | 0.767 |
| `2026_03_opec_resume_unwind` | `eu_iea_bloc` | `release_spr` | +0.078 | +0.059 | +0.000 | 0.059 | 0.063 | `medium` | 0.761 |
| `2026_03_opec_resume_unwind` | `india_asian_refiners` | `hold_quota` | +0.033 | +0.030 | +0.080 | 0.050 | 0.089 | `medium` | 0.719 |
| `2026_03_opec_resume_unwind` | `russia` | `retaliate` | -0.228 | -0.207 | +0.050 | 0.257 | 0.119 | `medium` | 0.713 |
| `2026_03_opec_resume_unwind` | `saudi_arabia` | `release_spr` | +0.072 | +0.081 | +0.058 | 0.023 | 0.092 | `high` | 0.698 |
| `2026_03_opec_resume_unwind` | `us_producers_spr` | `hold_quota` | +0.069 | +0.083 | +0.025 | 0.058 | 0.091 | `medium` | 0.741 |
| `2026_06_eu_shadow_fleet_package` | `china_soes` | `expand` | +0.164 | +0.160 | +0.093 | 0.067 | 0.062 | `low` | 0.706 |
| `2026_06_eu_shadow_fleet_package` | `eu_iea_bloc` | `expand` | +0.064 | +0.095 | +0.133 | 0.039 | 0.081 | `low` | 0.759 |
| `2026_06_eu_shadow_fleet_package` | `india_asian_refiners` | `expand` | +0.086 | +0.111 | -0.100 | 0.211 | 0.107 | `high` | 0.711 |
| `2026_06_eu_shadow_fleet_package` | `russia` | `cut` | +0.006 | +0.008 | -0.300 | 0.308 | 0.072 | `low` | 0.731 |
| `2026_06_eu_shadow_fleet_package` | `saudi_arabia` | `retaliate` | -0.131 | -0.147 | +0.067 | 0.214 | 0.083 | `medium` | 0.716 |
| `2026_06_eu_shadow_fleet_package` | `us_producers_spr` | `release_spr` | +0.042 | +0.044 | +0.125 | 0.081 | 0.073 | `medium` | 0.675 |
| `2026_09_us_sanctioning_ru_iran_act` | `china_soes` | `expand` | -0.055 | -0.050 | -0.067 | 0.017 | 0.101 | `low` | 0.722 |
| `2026_09_us_sanctioning_ru_iran_act` | `eu_iea_bloc` | `expand` | -0.007 | +0.007 | +0.111 | 0.104 | 0.083 | `low` | 0.770 |
| `2026_09_us_sanctioning_ru_iran_act` | `india_asian_refiners` | `hold_quota` | -0.093 | -0.101 | -0.160 | 0.059 | 0.064 | `high` | 0.721 |
| `2026_09_us_sanctioning_ru_iran_act` | `russia` | `hold_quota` | +0.043 | +0.025 | -0.562 | 0.588 | 0.088 | `low` | 0.722 |
| `2026_09_us_sanctioning_ru_iran_act` | `saudi_arabia` | `hold_quota` | +0.155 | +0.152 | +0.104 | 0.048 | 0.084 | `medium` | 0.731 |
| `2026_09_us_sanctioning_ru_iran_act` | `us_producers_spr` | `release_spr` | +0.000 | -0.001 | +0.150 | 0.151 | 0.080 | `medium` | 0.698 |

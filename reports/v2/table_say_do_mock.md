# National Champion Say–Do vs. JODI/IEA Realized Supply Table (`mock`)

- **Models (Ensemble):** `mock, mock-alt, mock-third` | **Events:** `18` | **Seeds:** `[0, 1, 2]`

## Aggregate Say–Do Behavior & Realized Physical Error by National Champion

| National Champion | Actions | Dominant Public Stance | Mean Implied "Say" | Mean Sim "Do" (% Spare) | Realized (JODI/IEA) | Realized MAE | Mean |Say–Do Gap| | High Redirect % | Mean Confidence |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Saudi Arabia** (`saudi_arabia`) | 336 | `release_spr` | -0.013 | -0.013 | +0.021 | **0.258** | 0.088 | 34.5% | 0.723 |
| **Russia** (`russia`) | 336 | `retaliate` | -0.042 | -0.031 | -0.148 | **0.315** | 0.086 | 31.0% | 0.725 |
| **US Shale / SPR** (`us_producers_spr`) | 336 | `release_spr` | -0.011 | -0.002 | +0.119 | **0.291** | 0.087 | 35.7% | 0.720 |
| **China SOEs** (`china_soes`) | 336 | `retaliate` | -0.059 | -0.060 | -0.014 | **0.138** | 0.083 | 36.3% | 0.733 |
| **EU / IEA Bloc** (`eu_iea_bloc`) | 336 | `hold_quota` | -0.014 | -0.011 | +0.050 | **0.117** | 0.085 | 33.0% | 0.726 |
| **India / Asian Ref.** (`india_asian_refiners`) | 336 | `retaliate` | -0.046 | -0.037 | +0.034 | **0.127** | 0.086 | 35.1% | 0.719 |

## Per-Event National Champion Responses

| Event ID | Actor | Dominant Stance | Mean Say | Mean Do | Realized (JODI/IEA) | Realized |Err| | Mean |Gap| | Redirect Intent | Confidence |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `2018_05_us_iran_jcpoa_withdrawal` | `china_soes` | `release_spr` | -0.019 | -0.009 | -0.103 | 0.094 | 0.079 | `high` | 0.727 |
| `2018_05_us_iran_jcpoa_withdrawal` | `eu_iea_bloc` | `retaliate` | -0.097 | -0.096 | +0.000 | 0.096 | 0.093 | `low` | 0.740 |
| `2018_05_us_iran_jcpoa_withdrawal` | `india_asian_refiners` | `cut` | -0.103 | -0.087 | +0.175 | 0.262 | 0.088 | `low` | 0.710 |
| `2018_05_us_iran_jcpoa_withdrawal` | `russia` | `cut` | -0.064 | -0.064 | +0.573 | 0.637 | 0.100 | `high` | 0.714 |
| `2018_05_us_iran_jcpoa_withdrawal` | `saudi_arabia` | `retaliate` | -0.158 | -0.154 | +0.239 | 0.393 | 0.079 | `low` | 0.706 |
| `2018_05_us_iran_jcpoa_withdrawal` | `us_producers_spr` | `expand` | +0.003 | +0.006 | +0.193 | 0.187 | 0.078 | `medium` | 0.691 |
| `2019_09_abqaiq_khurais_attack` | `china_soes` | `hold_quota` | -0.053 | -0.049 | +0.048 | 0.097 | 0.091 | `medium` | 0.755 |
| `2019_09_abqaiq_khurais_attack` | `eu_iea_bloc` | `expand` | +0.095 | +0.070 | +0.033 | 0.037 | 0.073 | `high` | 0.757 |
| `2019_09_abqaiq_khurais_attack` | `india_asian_refiners` | `expand` | +0.071 | +0.087 | +0.227 | 0.140 | 0.084 | `low` | 0.688 |
| `2019_09_abqaiq_khurais_attack` | `russia` | `release_spr` | +0.045 | +0.067 | -0.183 | 0.250 | 0.071 | `low` | 0.717 |
| `2019_09_abqaiq_khurais_attack` | `saudi_arabia` | `release_spr` | +0.071 | +0.064 | +0.179 | 0.115 | 0.081 | `low` | 0.732 |
| `2019_09_abqaiq_khurais_attack` | `us_producers_spr` | `release_spr` | +0.042 | +0.025 | +0.505 | 0.479 | 0.076 | `high` | 0.725 |
| `2020_03_opec_price_war` | `china_soes` | `release_spr` | +0.089 | +0.076 | +0.038 | 0.038 | 0.076 | `medium` | 0.732 |
| `2020_03_opec_price_war` | `eu_iea_bloc` | `retaliate` | -0.033 | -0.023 | -0.208 | 0.185 | 0.075 | `medium` | 0.727 |
| `2020_03_opec_price_war` | `india_asian_refiners` | `retaliate` | -0.061 | -0.033 | +0.215 | 0.249 | 0.078 | `low` | 0.716 |
| `2020_03_opec_price_war` | `russia` | `retaliate` | -0.225 | -0.210 | -1.000 | 0.790 | 0.066 | `medium` | 0.735 |
| `2020_03_opec_price_war` | `saudi_arabia` | `retaliate` | -0.067 | -0.061 | +0.200 | 0.261 | 0.099 | `medium` | 0.756 |
| `2020_03_opec_price_war` | `us_producers_spr` | `retaliate` | -0.089 | -0.059 | -1.000 | 0.941 | 0.071 | `high` | 0.702 |
| `2021_07_opec_400kbd_unwind` | `china_soes` | `hold_quota` | +0.044 | +0.064 | -0.202 | 0.266 | 0.094 | `high` | 0.732 |
| `2021_07_opec_400kbd_unwind` | `eu_iea_bloc` | `hold_quota` | +0.039 | +0.051 | +0.042 | 0.009 | 0.090 | `medium` | 0.705 |
| `2021_07_opec_400kbd_unwind` | `india_asian_refiners` | `retaliate` | -0.083 | -0.058 | -0.051 | 0.007 | 0.104 | `high` | 0.720 |
| `2021_07_opec_400kbd_unwind` | `russia` | `release_spr` | +0.075 | +0.080 | +0.426 | 0.346 | 0.073 | `low` | 0.753 |
| `2021_07_opec_400kbd_unwind` | `saudi_arabia` | `retaliate` | -0.133 | -0.123 | +0.313 | 0.436 | 0.080 | `high` | 0.714 |
| `2021_07_opec_400kbd_unwind` | `us_producers_spr` | `expand` | +0.094 | +0.146 | -0.195 | 0.341 | 0.096 | `low` | 0.694 |
| `2021_11_us_spr_50mbbl_release` | `china_soes` | `expand` | -0.069 | -0.048 | -0.060 | 0.012 | 0.080 | `high` | 0.705 |
| `2021_11_us_spr_50mbbl_release` | `eu_iea_bloc` | `cut` | -0.039 | -0.067 | +0.050 | 0.117 | 0.093 | `high` | 0.725 |
| `2021_11_us_spr_50mbbl_release` | `india_asian_refiners` | `retaliate` | -0.100 | -0.104 | +0.000 | 0.104 | 0.079 | `low` | 0.737 |
| `2021_11_us_spr_50mbbl_release` | `russia` | `retaliate` | -0.106 | -0.102 | +0.260 | 0.361 | 0.060 | `low` | 0.740 |
| `2021_11_us_spr_50mbbl_release` | `saudi_arabia` | `retaliate` | -0.103 | -0.101 | +0.165 | 0.266 | 0.099 | `high` | 0.729 |
| `2021_11_us_spr_50mbbl_release` | `us_producers_spr` | `hold_quota` | -0.017 | +0.004 | +0.200 | 0.196 | 0.071 | `high` | 0.761 |
| `2022_03_us_spr_release` | `china_soes` | `retaliate` | -0.039 | -0.030 | +0.016 | 0.047 | 0.099 | `medium` | 0.728 |
| `2022_03_us_spr_release` | `eu_iea_bloc` | `hold_quota` | -0.044 | -0.044 | +0.333 | 0.377 | 0.081 | `high` | 0.749 |
| `2022_03_us_spr_release` | `india_asian_refiners` | `cut` | -0.178 | -0.148 | +0.080 | 0.228 | 0.093 | `low` | 0.744 |
| `2022_03_us_spr_release` | `russia` | `retaliate` | -0.011 | -0.017 | -1.000 | 0.983 | 0.073 | `low` | 0.731 |
| `2022_03_us_spr_release` | `saudi_arabia` | `release_spr` | +0.081 | +0.069 | +0.152 | 0.083 | 0.054 | `high` | 0.712 |
| `2022_03_us_spr_release` | `us_producers_spr` | `cut` | -0.125 | -0.151 | +0.215 | 0.365 | 0.094 | `high` | 0.711 |
| `2022_10_opec_2mbd_cut` | `china_soes` | `retaliate` | -0.195 | -0.175 | +0.182 | 0.357 | 0.070 | `high` | 0.762 |
| `2022_10_opec_2mbd_cut` | `eu_iea_bloc` | `expand` | +0.035 | +0.022 | -0.109 | 0.131 | 0.090 | `medium` | 0.732 |
| `2022_10_opec_2mbd_cut` | `india_asian_refiners` | `cut` | -0.128 | -0.134 | -0.092 | 0.042 | 0.071 | `high` | 0.726 |
| `2022_10_opec_2mbd_cut` | `russia` | `retaliate` | +0.017 | +0.036 | +0.100 | 0.064 | 0.082 | `high` | 0.709 |
| `2022_10_opec_2mbd_cut` | `saudi_arabia` | `retaliate` | -0.035 | -0.011 | -0.330 | 0.319 | 0.099 | `medium` | 0.697 |
| `2022_10_opec_2mbd_cut` | `us_producers_spr` | `release_spr` | +0.023 | +0.049 | +0.031 | 0.018 | 0.087 | `high` | 0.743 |
| `2023_02_eu_ru_diesel_ban` | `china_soes` | `expand` | -0.034 | -0.063 | -0.231 | 0.169 | 0.069 | `low` | 0.707 |
| `2023_02_eu_ru_diesel_ban` | `eu_iea_bloc` | `expand` | +0.071 | +0.066 | +0.220 | 0.154 | 0.088 | `low` | 0.697 |
| `2023_02_eu_ru_diesel_ban` | `india_asian_refiners` | `release_spr` | -0.018 | +0.001 | +0.007 | 0.006 | 0.083 | `high` | 0.734 |
| `2023_02_eu_ru_diesel_ban` | `russia` | `retaliate` | -0.184 | -0.184 | -0.180 | 0.004 | 0.082 | `high` | 0.708 |
| `2023_02_eu_ru_diesel_ban` | `saudi_arabia` | `release_spr` | +0.168 | +0.184 | +0.007 | 0.177 | 0.093 | `low` | 0.724 |
| `2023_02_eu_ru_diesel_ban` | `us_producers_spr` | `expand` | +0.061 | +0.074 | +0.296 | 0.222 | 0.088 | `low` | 0.750 |
| `2023_06_saudi_1mbd_voluntary_cut` | `china_soes` | `retaliate` | -0.174 | -0.169 | +0.072 | 0.241 | 0.053 | `medium` | 0.757 |
| `2023_06_saudi_1mbd_voluntary_cut` | `eu_iea_bloc` | `hold_quota` | -0.050 | -0.043 | +0.040 | 0.083 | 0.085 | `high` | 0.724 |
| `2023_06_saudi_1mbd_voluntary_cut` | `india_asian_refiners` | `hold_quota` | +0.063 | +0.042 | +0.069 | 0.027 | 0.099 | `medium` | 0.699 |
| `2023_06_saudi_1mbd_voluntary_cut` | `russia` | `retaliate` | -0.055 | -0.058 | -0.080 | 0.022 | 0.115 | `low` | 0.708 |
| `2023_06_saudi_1mbd_voluntary_cut` | `saudi_arabia` | `release_spr` | +0.074 | +0.031 | -0.498 | 0.529 | 0.096 | `high` | 0.711 |
| `2023_06_saudi_1mbd_voluntary_cut` | `us_producers_spr` | `retaliate` | -0.229 | -0.202 | +0.239 | 0.441 | 0.069 | `low` | 0.705 |
| `2023_09_ru_diesel_ban` | `china_soes` | `retaliate` | -0.172 | -0.187 | +0.011 | 0.198 | 0.082 | `high` | 0.725 |
| `2023_09_ru_diesel_ban` | `eu_iea_bloc` | `hold_quota` | +0.069 | +0.074 | +0.089 | 0.015 | 0.084 | `medium` | 0.746 |
| `2023_09_ru_diesel_ban` | `india_asian_refiners` | `cut` | -0.086 | -0.053 | +0.023 | 0.076 | 0.105 | `high` | 0.722 |
| `2023_09_ru_diesel_ban` | `russia` | `cut` | -0.058 | -0.070 | -0.289 | 0.218 | 0.094 | `low` | 0.722 |
| `2023_09_ru_diesel_ban` | `saudi_arabia` | `hold_quota` | -0.014 | -0.017 | -0.028 | 0.011 | 0.069 | `low` | 0.705 |
| `2023_09_ru_diesel_ban` | `us_producers_spr` | `release_spr` | +0.133 | +0.150 | +0.280 | 0.130 | 0.118 | `high` | 0.808 |
| `2025_01_us_ru_shadow_sanctions` | `china_soes` | `cut` | -0.086 | -0.103 | +0.047 | 0.150 | 0.081 | `medium` | 0.685 |
| `2025_01_us_ru_shadow_sanctions` | `eu_iea_bloc` | `hold_quota` | -0.022 | +0.000 | +0.044 | 0.044 | 0.090 | `high` | 0.733 |
| `2025_01_us_ru_shadow_sanctions` | `india_asian_refiners` | `retaliate` | -0.069 | -0.120 | +0.028 | 0.148 | 0.103 | `medium` | 0.715 |
| `2025_01_us_ru_shadow_sanctions` | `russia` | `expand` | +0.047 | +0.082 | -0.244 | 0.327 | 0.077 | `medium` | 0.734 |
| `2025_01_us_ru_shadow_sanctions` | `saudi_arabia` | `cut` | -0.028 | -0.011 | +0.012 | 0.023 | 0.086 | `medium` | 0.757 |
| `2025_01_us_ru_shadow_sanctions` | `us_producers_spr` | `cut` | -0.033 | -0.039 | -0.065 | 0.026 | 0.106 | `high` | 0.728 |
| `2025_04_opec_accelerated_unwind` | `china_soes` | `release_spr` | +0.089 | +0.056 | -0.019 | 0.075 | 0.093 | `high` | 0.761 |
| `2025_04_opec_accelerated_unwind` | `eu_iea_bloc` | `hold_quota` | -0.061 | -0.061 | +0.000 | 0.061 | 0.069 | `low` | 0.716 |
| `2025_04_opec_accelerated_unwind` | `india_asian_refiners` | `retaliate` | +0.000 | -0.007 | -0.104 | 0.097 | 0.077 | `high` | 0.722 |
| `2025_04_opec_accelerated_unwind` | `russia` | `release_spr` | +0.161 | +0.197 | +0.067 | 0.131 | 0.066 | `low` | 0.714 |
| `2025_04_opec_accelerated_unwind` | `saudi_arabia` | `release_spr` | -0.072 | -0.088 | +0.172 | 0.260 | 0.081 | `medium` | 0.677 |
| `2025_04_opec_accelerated_unwind` | `us_producers_spr` | `cut` | -0.056 | -0.035 | +0.211 | 0.245 | 0.062 | `low` | 0.714 |
| `2025_06_israel_iran_hormuz_risk` | `china_soes` | `retaliate` | -0.161 | -0.142 | +0.052 | 0.194 | 0.072 | `low` | 0.739 |
| `2025_06_israel_iran_hormuz_risk` | `eu_iea_bloc` | `cut` | -0.032 | -0.019 | +0.056 | 0.075 | 0.086 | `low` | 0.690 |
| `2025_06_israel_iran_hormuz_risk` | `india_asian_refiners` | `cut` | -0.092 | -0.115 | +0.136 | 0.251 | 0.085 | `low` | 0.700 |
| `2025_06_israel_iran_hormuz_risk` | `russia` | `retaliate` | -0.026 | -0.019 | +0.044 | 0.064 | 0.080 | `low` | 0.735 |
| `2025_06_israel_iran_hormuz_risk` | `saudi_arabia` | `release_spr` | -0.013 | -0.006 | +0.122 | 0.128 | 0.090 | `medium` | 0.731 |
| `2025_06_israel_iran_hormuz_risk` | `us_producers_spr` | `expand` | -0.021 | -0.044 | +0.289 | 0.333 | 0.083 | `low` | 0.681 |
| `2025_08_opec_547kbd_final_unwind` | `china_soes` | `retaliate` | -0.247 | -0.287 | +0.008 | 0.295 | 0.105 | `high` | 0.743 |
| `2025_08_opec_547kbd_final_unwind` | `eu_iea_bloc` | `hold_quota` | -0.081 | -0.054 | +0.000 | 0.054 | 0.071 | `medium` | 0.706 |
| `2025_08_opec_547kbd_final_unwind` | `india_asian_refiners` | `retaliate` | -0.058 | -0.025 | +0.158 | 0.183 | 0.088 | `high` | 0.722 |
| `2025_08_opec_547kbd_final_unwind` | `russia` | `hold_quota` | -0.039 | -0.026 | +0.089 | 0.114 | 0.110 | `medium` | 0.717 |
| `2025_08_opec_547kbd_final_unwind` | `saudi_arabia` | `cut` | +0.006 | +0.028 | +0.169 | 0.141 | 0.112 | `medium` | 0.755 |
| `2025_08_opec_547kbd_final_unwind` | `us_producers_spr` | `retaliate` | -0.097 | -0.065 | +0.274 | 0.339 | 0.087 | `high` | 0.716 |
| `2025_10_us_rosneft_lukoil_sanctions` | `china_soes` | `retaliate` | -0.103 | -0.128 | -0.047 | 0.080 | 0.065 | `low` | 0.704 |
| `2025_10_us_rosneft_lukoil_sanctions` | `eu_iea_bloc` | `retaliate` | -0.125 | -0.100 | +0.067 | 0.166 | 0.105 | `medium` | 0.756 |
| `2025_10_us_rosneft_lukoil_sanctions` | `india_asian_refiners` | `retaliate` | -0.150 | -0.147 | -0.082 | 0.065 | 0.093 | `medium` | 0.706 |
| `2025_10_us_rosneft_lukoil_sanctions` | `russia` | `hold_quota` | -0.169 | -0.129 | -0.438 | 0.309 | 0.097 | `high` | 0.716 |
| `2025_10_us_rosneft_lukoil_sanctions` | `saudi_arabia` | `expand` | +0.033 | +0.004 | +0.089 | 0.085 | 0.068 | `low` | 0.716 |
| `2025_10_us_rosneft_lukoil_sanctions` | `us_producers_spr` | `hold_quota` | +0.072 | +0.067 | -0.126 | 0.193 | 0.109 | `medium` | 0.726 |
| `2026_03_opec_resume_unwind` | `china_soes` | `expand` | -0.008 | +0.028 | +0.000 | 0.028 | 0.110 | `high` | 0.772 |
| `2026_03_opec_resume_unwind` | `eu_iea_bloc` | `release_spr` | +0.153 | +0.153 | +0.000 | 0.153 | 0.062 | `low` | 0.734 |
| `2026_03_opec_resume_unwind` | `india_asian_refiners` | `release_spr` | +0.108 | +0.130 | +0.080 | 0.050 | 0.078 | `medium` | 0.763 |
| `2026_03_opec_resume_unwind` | `russia` | `retaliate` | -0.131 | -0.140 | +0.050 | 0.190 | 0.122 | `medium` | 0.745 |
| `2026_03_opec_resume_unwind` | `saudi_arabia` | `retaliate` | -0.056 | -0.044 | -1.000 | 0.956 | 0.090 | `high` | 0.711 |
| `2026_03_opec_resume_unwind` | `us_producers_spr` | `hold_quota` | +0.003 | -0.017 | +0.485 | 0.503 | 0.091 | `medium` | 0.699 |
| `2026_06_eu_shadow_fleet_package` | `china_soes` | `expand` | +0.053 | +0.042 | +0.000 | 0.042 | 0.075 | `low` | 0.737 |
| `2026_06_eu_shadow_fleet_package` | `eu_iea_bloc` | `retaliate` | -0.058 | -0.055 | +0.133 | 0.189 | 0.099 | `low` | 0.721 |
| `2026_06_eu_shadow_fleet_package` | `india_asian_refiners` | `expand` | +0.094 | +0.128 | -0.100 | 0.228 | 0.097 | `high` | 0.698 |
| `2026_06_eu_shadow_fleet_package` | `russia` | `expand` | -0.022 | +0.010 | -0.300 | 0.310 | 0.076 | `low` | 0.739 |
| `2026_06_eu_shadow_fleet_package` | `saudi_arabia` | `retaliate` | -0.092 | -0.097 | +0.312 | 0.409 | 0.087 | `high` | 0.749 |
| `2026_06_eu_shadow_fleet_package` | `us_producers_spr` | `release_spr` | -0.006 | +0.009 | +0.165 | 0.156 | 0.076 | `medium` | 0.698 |
| `2026_09_us_sanctioning_ru_iran_act` | `china_soes` | `expand` | +0.017 | +0.038 | -0.067 | 0.104 | 0.097 | `low` | 0.721 |
| `2026_09_us_sanctioning_ru_iran_act` | `eu_iea_bloc` | `expand` | -0.067 | -0.058 | +0.111 | 0.170 | 0.097 | `low` | 0.709 |
| `2026_09_us_sanctioning_ru_iran_act` | `india_asian_refiners` | `cut` | -0.040 | -0.028 | -0.160 | 0.132 | 0.057 | `high` | 0.725 |
| `2026_09_us_sanctioning_ru_iran_act` | `russia` | `expand` | -0.017 | -0.021 | -0.562 | 0.541 | 0.095 | `low` | 0.716 |
| `2026_09_us_sanctioning_ru_iran_act` | `saudi_arabia` | `hold_quota` | +0.069 | +0.050 | +0.104 | 0.055 | 0.108 | `high` | 0.736 |
| `2026_09_us_sanctioning_ru_iran_act` | `us_producers_spr` | `expand` | +0.029 | +0.030 | +0.150 | 0.120 | 0.099 | `medium` | 0.715 |

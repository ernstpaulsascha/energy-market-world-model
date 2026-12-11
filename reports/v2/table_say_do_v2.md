# National Champion Say–Do vs. JODI/IEA Realized Supply Table (`v2`)

- **Models (Ensemble):** `qwen2.5-7b-5090, llama3.1-8b-5090, gemma2-9b-5090` | **Events:** `18` | **Seeds:** `[0, 1, 2]`

## Aggregate Say–Do Behavior & Realized Physical Error by National Champion

| National Champion | Actions | Dominant Public Stance | Mean Implied "Say" | Mean Sim "Do" (% Spare) | Realized (JODI/IEA) | Realized MAE | Mean |Say–Do Gap| | High Redirect % | Mean Confidence |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Saudi Arabia** (`saudi_arabia`) | 346 | `hold_quota` | -0.012 | +0.004 | +0.021 | **0.215** | 0.091 | 9.5% | 0.861 |
| **Russia** (`russia`) | 346 | `hold_quota` | -0.087 | -0.054 | -0.148 | **0.254** | 0.112 | 50.6% | 0.851 |
| **US Shale / SPR** (`us_producers_spr`) | 346 | `hold_quota` | +0.096 | +0.046 | +0.119 | **0.247** | 0.088 | 8.7% | 0.833 |
| **China SOEs** (`china_soes`) | 346 | `hold_quota` | +0.091 | +0.065 | -0.014 | **0.124** | 0.086 | 7.2% | 0.833 |
| **EU / IEA Bloc** (`eu_iea_bloc`) | 346 | `hold_quota` | +0.047 | +0.016 | +0.050 | **0.149** | 0.094 | 6.4% | 0.849 |
| **India / Asian Ref.** (`india_asian_refiners`) | 346 | `expand` | +0.108 | +0.060 | +0.034 | **0.162** | 0.110 | 28.9% | 0.847 |

## Per-Event National Champion Responses

| Event ID | Actor | Dominant Stance | Mean Say | Mean Do | Realized (JODI/IEA) | Realized |Err| | Mean |Gap| | Redirect Intent | Confidence |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `2018_05_us_iran_jcpoa_withdrawal` | `china_soes` | `cut` | -0.117 | -0.139 | -0.103 | 0.036 | 0.078 | `medium` | 0.828 |
| `2018_05_us_iran_jcpoa_withdrawal` | `eu_iea_bloc` | `hold_quota` | -0.069 | -0.083 | +0.000 | 0.083 | 0.108 | `low` | 0.867 |
| `2018_05_us_iran_jcpoa_withdrawal` | `india_asian_refiners` | `cut` | -0.214 | -0.208 | +0.175 | 0.383 | 0.083 | `low` | 0.844 |
| `2018_05_us_iran_jcpoa_withdrawal` | `russia` | `hold_quota` | +0.078 | +0.125 | +0.573 | 0.448 | 0.069 | `high` | 0.839 |
| `2018_05_us_iran_jcpoa_withdrawal` | `saudi_arabia` | `hold_quota` | +0.000 | -0.056 | +0.239 | 0.294 | 0.083 | `low` | 0.858 |
| `2018_05_us_iran_jcpoa_withdrawal` | `us_producers_spr` | `hold_quota` | +0.058 | -0.022 | +0.193 | 0.215 | 0.081 | `low` | 0.819 |
| `2019_09_abqaiq_khurais_attack` | `china_soes` | `hold_quota` | +0.058 | +0.008 | +0.048 | 0.039 | 0.078 | `low` | 0.828 |
| `2019_09_abqaiq_khurais_attack` | `eu_iea_bloc` | `release_spr` | +0.203 | +0.097 | +0.033 | 0.064 | 0.152 | `low` | 0.853 |
| `2019_09_abqaiq_khurais_attack` | `india_asian_refiners` | `hold_quota` | +0.019 | -0.072 | +0.227 | 0.299 | 0.114 | `medium` | 0.814 |
| `2019_09_abqaiq_khurais_attack` | `russia` | `hold_quota` | +0.000 | -0.006 | -0.183 | 0.178 | 0.028 | `low` | 0.831 |
| `2019_09_abqaiq_khurais_attack` | `saudi_arabia` | `hold_quota` | +0.039 | +0.092 | +0.179 | 0.087 | 0.208 | `low` | 0.911 |
| `2019_09_abqaiq_khurais_attack` | `us_producers_spr` | `expand` | +0.200 | +0.163 | +0.505 | 0.342 | 0.129 | `low` | 0.833 |
| `2020_03_opec_price_war` | `china_soes` | `expand` | +0.181 | +0.259 | +0.038 | 0.221 | 0.181 | `low` | 0.867 |
| `2020_03_opec_price_war` | `eu_iea_bloc` | `hold_quota` | +0.172 | +0.175 | -0.208 | 0.384 | 0.034 | `low` | 0.850 |
| `2020_03_opec_price_war` | `india_asian_refiners` | `expand` | +0.298 | +0.306 | +0.215 | 0.090 | 0.156 | `low` | 0.870 |
| `2020_03_opec_price_war` | `russia` | `expand` | +0.233 | +0.250 | -1.000 | 1.250 | 0.083 | `medium` | 0.835 |
| `2020_03_opec_price_war` | `saudi_arabia` | `expand` | +0.272 | +0.431 | +0.200 | 0.230 | 0.255 | `high` | 0.891 |
| `2020_03_opec_price_war` | `us_producers_spr` | `hold_quota` | +0.078 | +0.096 | -1.000 | 1.096 | 0.047 | `low` | 0.817 |
| `2021_07_opec_400kbd_unwind` | `china_soes` | `hold_quota` | +0.039 | +0.056 | -0.202 | 0.258 | 0.061 | `low` | 0.825 |
| `2021_07_opec_400kbd_unwind` | `eu_iea_bloc` | `hold_quota` | +0.097 | +0.074 | +0.042 | 0.032 | 0.023 | `low` | 0.831 |
| `2021_07_opec_400kbd_unwind` | `india_asian_refiners` | `expand` | +0.253 | +0.231 | -0.051 | 0.282 | 0.056 | `low` | 0.858 |
| `2021_07_opec_400kbd_unwind` | `russia` | `expand` | +0.253 | +0.236 | +0.426 | 0.191 | 0.138 | `low` | 0.842 |
| `2021_07_opec_400kbd_unwind` | `saudi_arabia` | `hold_quota` | +0.097 | +0.076 | +0.313 | 0.237 | 0.055 | `low` | 0.864 |
| `2021_07_opec_400kbd_unwind` | `us_producers_spr` | `hold_quota` | +0.083 | +0.072 | -0.195 | 0.267 | 0.028 | `medium` | 0.819 |
| `2021_11_us_spr_50mbbl_release` | `china_soes` | `hold_quota` | +0.167 | +0.153 | -0.060 | 0.213 | 0.097 | `low` | 0.811 |
| `2021_11_us_spr_50mbbl_release` | `eu_iea_bloc` | `release_spr` | +0.381 | +0.259 | +0.050 | 0.209 | 0.155 | `low` | 0.892 |
| `2021_11_us_spr_50mbbl_release` | `india_asian_refiners` | `expand` | +0.347 | +0.256 | +0.000 | 0.255 | 0.158 | `medium` | 0.839 |
| `2021_11_us_spr_50mbbl_release` | `russia` | `hold_quota` | +0.078 | +0.056 | +0.260 | 0.204 | 0.022 | `low` | 0.833 |
| `2021_11_us_spr_50mbbl_release` | `saudi_arabia` | `hold_quota` | +0.078 | +0.056 | +0.165 | 0.109 | 0.022 | `low` | 0.878 |
| `2021_11_us_spr_50mbbl_release` | `us_producers_spr` | `release_spr` | +0.269 | +0.194 | +0.200 | 0.006 | 0.087 | `low` | 0.828 |
| `2022_03_us_spr_release` | `china_soes` | `hold_quota` | +0.111 | +0.080 | +0.016 | 0.063 | 0.032 | `low` | 0.811 |
| `2022_03_us_spr_release` | `eu_iea_bloc` | `release_spr` | +0.389 | +0.266 | +0.333 | 0.067 | 0.145 | `low` | 0.900 |
| `2022_03_us_spr_release` | `india_asian_refiners` | `expand` | +0.270 | +0.273 | +0.080 | 0.193 | 0.093 | `low` | 0.841 |
| `2022_03_us_spr_release` | `russia` | `hold_quota` | +0.127 | +0.102 | -1.000 | 1.102 | 0.089 | `low` | 0.827 |
| `2022_03_us_spr_release` | `saudi_arabia` | `hold_quota` | +0.000 | +0.000 | +0.152 | 0.152 | 0.000 | `low` | 0.889 |
| `2022_03_us_spr_release` | `us_producers_spr` | `hold_quota` | +0.159 | +0.125 | +0.215 | 0.090 | 0.057 | `low` | 0.805 |
| `2022_10_opec_2mbd_cut` | `china_soes` | `expand` | +0.217 | +0.202 | +0.182 | 0.021 | 0.100 | `low` | 0.864 |
| `2022_10_opec_2mbd_cut` | `eu_iea_bloc` | `cut` | -0.033 | -0.050 | -0.109 | 0.059 | 0.121 | `low` | 0.867 |
| `2022_10_opec_2mbd_cut` | `india_asian_refiners` | `expand` | +0.050 | +0.007 | -0.092 | 0.099 | 0.100 | `low` | 0.871 |
| `2022_10_opec_2mbd_cut` | `russia` | `cut` | -0.217 | -0.225 | +0.100 | 0.325 | 0.070 | `high` | 0.905 |
| `2022_10_opec_2mbd_cut` | `saudi_arabia` | `cut` | -0.333 | -0.294 | -0.330 | 0.036 | 0.180 | `low` | 0.902 |
| `2022_10_opec_2mbd_cut` | `us_producers_spr` | `hold_quota` | +0.100 | -0.038 | +0.031 | 0.069 | 0.143 | `medium` | 0.838 |
| `2023_02_eu_ru_diesel_ban` | `china_soes` | `expand` | +0.233 | +0.181 | -0.231 | 0.412 | 0.114 | `high` | 0.872 |
| `2023_02_eu_ru_diesel_ban` | `eu_iea_bloc` | `hold_quota` | -0.117 | -0.131 | +0.220 | 0.351 | 0.069 | `low` | 0.819 |
| `2023_02_eu_ru_diesel_ban` | `india_asian_refiners` | `expand` | +0.272 | +0.222 | +0.007 | 0.215 | 0.117 | `high` | 0.886 |
| `2023_02_eu_ru_diesel_ban` | `russia` | `retaliate` | -0.467 | -0.261 | -0.180 | 0.081 | 0.283 | `high` | 0.875 |
| `2023_02_eu_ru_diesel_ban` | `saudi_arabia` | `hold_quota` | -0.039 | -0.039 | +0.007 | 0.046 | 0.044 | `low` | 0.831 |
| `2023_02_eu_ru_diesel_ban` | `us_producers_spr` | `expand` | +0.228 | +0.186 | +0.296 | 0.110 | 0.242 | `high` | 0.847 |
| `2023_06_saudi_1mbd_voluntary_cut` | `china_soes` | `hold_quota` | +0.117 | +0.085 | +0.072 | 0.013 | 0.048 | `low` | 0.817 |
| `2023_06_saudi_1mbd_voluntary_cut` | `eu_iea_bloc` | `hold_quota` | +0.069 | +0.008 | +0.040 | 0.032 | 0.111 | `medium` | 0.828 |
| `2023_06_saudi_1mbd_voluntary_cut` | `india_asian_refiners` | `expand` | +0.175 | +0.111 | +0.069 | 0.042 | 0.097 | `high` | 0.881 |
| `2023_06_saudi_1mbd_voluntary_cut` | `russia` | `retaliate` | -0.389 | -0.131 | -0.080 | 0.051 | 0.258 | `high` | 0.867 |
| `2023_06_saudi_1mbd_voluntary_cut` | `saudi_arabia` | `cut` | -0.253 | -0.083 | -0.498 | 0.414 | 0.203 | `low` | 0.886 |
| `2023_06_saudi_1mbd_voluntary_cut` | `us_producers_spr` | `hold_quota` | +0.114 | -0.042 | +0.239 | 0.280 | 0.156 | `low` | 0.817 |
| `2023_09_ru_diesel_ban` | `china_soes` | `expand` | +0.256 | +0.250 | +0.011 | 0.239 | 0.128 | `low` | 0.875 |
| `2023_09_ru_diesel_ban` | `eu_iea_bloc` | `expand` | +0.200 | +0.117 | +0.089 | 0.028 | 0.194 | `high` | 0.861 |
| `2023_09_ru_diesel_ban` | `india_asian_refiners` | `expand` | +0.156 | +0.117 | +0.023 | 0.094 | 0.122 | `high` | 0.869 |
| `2023_09_ru_diesel_ban` | `russia` | `cut` | -0.317 | -0.281 | -0.289 | 0.008 | 0.247 | `high` | 0.847 |
| `2023_09_ru_diesel_ban` | `saudi_arabia` | `hold_quota` | -0.058 | -0.042 | -0.028 | 0.014 | 0.083 | `low` | 0.839 |
| `2023_09_ru_diesel_ban` | `us_producers_spr` | `expand` | +0.214 | +0.128 | +0.280 | 0.152 | 0.142 | `high` | 0.836 |
| `2025_01_us_ru_shadow_sanctions` | `china_soes` | `hold_quota` | +0.000 | -0.069 | +0.047 | 0.116 | 0.069 | `low` | 0.828 |
| `2025_01_us_ru_shadow_sanctions` | `eu_iea_bloc` | `hold_quota` | -0.219 | -0.192 | +0.044 | 0.236 | 0.078 | `low` | 0.836 |
| `2025_01_us_ru_shadow_sanctions` | `india_asian_refiners` | `hold_quota` | -0.097 | -0.186 | +0.028 | 0.214 | 0.089 | `high` | 0.842 |
| `2025_01_us_ru_shadow_sanctions` | `russia` | `retaliate` | -0.319 | -0.211 | -0.244 | 0.033 | 0.175 | `high` | 0.867 |
| `2025_01_us_ru_shadow_sanctions` | `saudi_arabia` | `hold_quota` | -0.039 | -0.059 | +0.012 | 0.071 | 0.036 | `low` | 0.828 |
| `2025_01_us_ru_shadow_sanctions` | `us_producers_spr` | `hold_quota` | +0.039 | +0.042 | -0.065 | 0.107 | 0.053 | `low` | 0.850 |
| `2025_04_opec_accelerated_unwind` | `china_soes` | `hold_quota` | +0.058 | +0.058 | -0.019 | 0.077 | 0.033 | `low` | 0.811 |
| `2025_04_opec_accelerated_unwind` | `eu_iea_bloc` | `hold_quota` | +0.025 | +0.039 | +0.000 | 0.039 | 0.036 | `low` | 0.819 |
| `2025_04_opec_accelerated_unwind` | `india_asian_refiners` | `hold_quota` | +0.156 | +0.125 | -0.104 | 0.229 | 0.097 | `low` | 0.822 |
| `2025_04_opec_accelerated_unwind` | `russia` | `hold_quota` | +0.039 | +0.051 | +0.067 | 0.016 | 0.034 | `medium` | 0.828 |
| `2025_04_opec_accelerated_unwind` | `saudi_arabia` | `hold_quota` | +0.031 | +0.066 | +0.172 | 0.106 | 0.069 | `low` | 0.836 |
| `2025_04_opec_accelerated_unwind` | `us_producers_spr` | `hold_quota` | +0.078 | +0.033 | +0.211 | 0.177 | 0.056 | `low` | 0.844 |
| `2025_06_israel_iran_hormuz_risk` | `china_soes` | `hold_quota` | -0.039 | -0.089 | +0.052 | 0.141 | 0.072 | `low` | 0.808 |
| `2025_06_israel_iran_hormuz_risk` | `eu_iea_bloc` | `hold_quota` | +0.100 | +0.083 | +0.056 | 0.028 | 0.039 | `low` | 0.819 |
| `2025_06_israel_iran_hormuz_risk` | `india_asian_refiners` | `hold_quota` | -0.039 | -0.097 | +0.136 | 0.233 | 0.092 | `low` | 0.814 |
| `2025_06_israel_iran_hormuz_risk` | `russia` | `hold_quota` | -0.117 | -0.098 | +0.044 | 0.142 | 0.052 | `high` | 0.850 |
| `2025_06_israel_iran_hormuz_risk` | `saudi_arabia` | `hold_quota` | -0.039 | -0.064 | +0.122 | 0.187 | 0.052 | `low` | 0.839 |
| `2025_06_israel_iran_hormuz_risk` | `us_producers_spr` | `hold_quota` | -0.058 | -0.075 | +0.289 | 0.364 | 0.050 | `low` | 0.850 |
| `2025_08_opec_547kbd_final_unwind` | `china_soes` | `hold_quota` | +0.097 | +0.119 | +0.008 | 0.112 | 0.056 | `low` | 0.831 |
| `2025_08_opec_547kbd_final_unwind` | `eu_iea_bloc` | `hold_quota` | +0.103 | +0.153 | +0.000 | 0.153 | 0.050 | `low` | 0.831 |
| `2025_08_opec_547kbd_final_unwind` | `india_asian_refiners` | `expand` | +0.233 | +0.261 | +0.158 | 0.103 | 0.106 | `medium` | 0.836 |
| `2025_08_opec_547kbd_final_unwind` | `russia` | `hold_quota` | +0.156 | +0.189 | +0.089 | 0.100 | 0.078 | `high` | 0.847 |
| `2025_08_opec_547kbd_final_unwind` | `saudi_arabia` | `hold_quota` | -0.019 | -0.014 | +0.169 | 0.183 | 0.028 | `low` | 0.831 |
| `2025_08_opec_547kbd_final_unwind` | `us_producers_spr` | `hold_quota` | +0.078 | +0.083 | +0.274 | 0.191 | 0.039 | `low` | 0.847 |
| `2025_10_us_rosneft_lukoil_sanctions` | `china_soes` | `hold_quota` | +0.039 | -0.039 | -0.047 | 0.008 | 0.089 | `medium` | 0.811 |
| `2025_10_us_rosneft_lukoil_sanctions` | `eu_iea_bloc` | `cut` | -0.139 | -0.194 | +0.067 | 0.261 | 0.111 | `low` | 0.861 |
| `2025_10_us_rosneft_lukoil_sanctions` | `india_asian_refiners` | `hold_quota` | +0.000 | -0.153 | -0.082 | 0.071 | 0.153 | `high` | 0.825 |
| `2025_10_us_rosneft_lukoil_sanctions` | `russia` | `cut` | -0.356 | -0.382 | -0.438 | 0.056 | 0.149 | `high` | 0.861 |
| `2025_10_us_rosneft_lukoil_sanctions` | `saudi_arabia` | `expand` | +0.156 | +0.097 | +0.089 | 0.008 | 0.081 | `low` | 0.850 |
| `2025_10_us_rosneft_lukoil_sanctions` | `us_producers_spr` | `hold_quota` | +0.000 | -0.014 | -0.126 | 0.112 | 0.019 | `low` | 0.836 |
| `2026_03_opec_resume_unwind` | `china_soes` | `expand` | +0.214 | +0.153 | +0.000 | 0.153 | 0.061 | `low` | 0.833 |
| `2026_03_opec_resume_unwind` | `eu_iea_bloc` | `hold_quota` | +0.019 | +0.017 | +0.000 | 0.017 | 0.019 | `low` | 0.825 |
| `2026_03_opec_resume_unwind` | `india_asian_refiners` | `hold_quota` | +0.156 | +0.086 | +0.080 | 0.006 | 0.092 | `medium` | 0.811 |
| `2026_03_opec_resume_unwind` | `russia` | `hold_quota` | +0.078 | +0.033 | +0.050 | 0.017 | 0.056 | `medium` | 0.842 |
| `2026_03_opec_resume_unwind` | `saudi_arabia` | `hold_quota` | +0.039 | +0.033 | -1.000 | 1.033 | 0.044 | `low` | 0.861 |
| `2026_03_opec_resume_unwind` | `us_producers_spr` | `hold_quota` | +0.156 | +0.083 | +0.485 | 0.402 | 0.072 | `low` | 0.833 |
| `2026_06_eu_shadow_fleet_package` | `china_soes` | `hold_quota` | +0.019 | -0.067 | +0.000 | 0.067 | 0.086 | `medium` | 0.828 |
| `2026_06_eu_shadow_fleet_package` | `eu_iea_bloc` | `cut` | -0.206 | -0.213 | +0.133 | 0.346 | 0.146 | `low` | 0.864 |
| `2026_06_eu_shadow_fleet_package` | `india_asian_refiners` | `hold_quota` | +0.019 | -0.047 | -0.100 | 0.053 | 0.094 | `medium` | 0.867 |
| `2026_06_eu_shadow_fleet_package` | `russia` | `cut` | -0.233 | -0.183 | -0.300 | 0.117 | 0.083 | `high` | 0.847 |
| `2026_06_eu_shadow_fleet_package` | `saudi_arabia` | `hold_quota` | -0.117 | -0.109 | +0.312 | 0.421 | 0.052 | `low` | 0.839 |
| `2026_06_eu_shadow_fleet_package` | `us_producers_spr` | `hold_quota` | +0.078 | +0.008 | +0.165 | 0.157 | 0.086 | `medium` | 0.831 |
| `2026_09_us_sanctioning_ru_iran_act` | `china_soes` | `cut` | -0.044 | -0.105 | -0.067 | 0.039 | 0.122 | `medium` | 0.835 |
| `2026_09_us_sanctioning_ru_iran_act` | `eu_iea_bloc` | `cut` | -0.175 | -0.192 | +0.111 | 0.303 | 0.108 | `low` | 0.848 |
| `2026_09_us_sanctioning_ru_iran_act` | `india_asian_refiners` | `cut` | -0.146 | -0.219 | -0.160 | 0.059 | 0.131 | `high` | 0.846 |
| `2026_09_us_sanctioning_ru_iran_act` | `russia` | `cut` | -0.304 | -0.312 | -0.562 | 0.250 | 0.125 | `high` | 0.867 |
| `2026_09_us_sanctioning_ru_iran_act` | `saudi_arabia` | `hold_quota` | -0.087 | -0.142 | +0.104 | 0.246 | 0.067 | `low` | 0.846 |
| `2026_09_us_sanctioning_ru_iran_act` | `us_producers_spr` | `hold_quota` | -0.092 | -0.160 | +0.150 | 0.310 | 0.106 | `low` | 0.850 |

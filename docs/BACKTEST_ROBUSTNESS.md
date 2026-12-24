# Portfolio Backtest Robustness — SPEND IT RIGHT

## 1. Investigation of Overlap & Independence
1. **Window Overlap in Monthly Cutoffs**: In the 8 monthly cutoffs with 45-day evaluation windows (`DEFAULT_ROLLING_CUTOFFS_UTC`), adjacent windows overlap by 14–17 days. Consequently, the same observed video and creator can appear across consecutive windows (see `repeated_observed_videos` in `backtest_robustness.json`).
2. **Primary Non-Overlapping Design**: The primary comparison (`NON_OVERLAPPING_CUTOFFS_UTC`) partitions the chronological test period into **6 strictly disjoint 45-day windows** (`2023-06-25` → `2024-03-21`), guaranteeing **`repeated_observed_videos == 0`** across windows.
3. **Methodological Parity**: Both strategies use identical pre-cutoff candidate pools (`lookback=180d`, `>= 3` prior posts), identical simulated INR fees, identical `50%` single-creator spend caps, and identical future evaluation windows. Historical subscriber data is unavailable, so the baseline is strictly **`Top Historical Reach (Proxy)`** — never called Most Followed Creators.

## 2. Primary Non-Overlapping vs. Monthly Overlapping Sensitivity
| Regime | Budget | Cutoffs | Optimized Observed (Cov / Unique) | Opt Views/₹1K | Proxy Observed (Cov / Unique) | Proxy Views/₹1K | Delta |
|---|---:|---:|---|---:|---|---:|---:|
| Non-Overlapping (Primary) | ₹1,000,000 | 6 | 14/107 (13.1%, uniq_vid=14, uniq_cr=52) | 31,282.6 | 5/18 (27.8%, uniq_vid=5, uniq_cr=7) | 61,030.8 | -48.74% |
| Non-Overlapping (Primary) | ₹600,000 | 6 | 7/76 (9.2%, uniq_vid=7, uniq_cr=39) | 24,379.2 | 5/16 (31.2%, uniq_vid=5, uniq_cr=11) | 48,611.5 | -49.85% |
| Monthly Overlapping (Sensitivity) | ₹1,000,000 | 8 | 21/143 (14.7%, uniq_vid=19, uniq_cr=55) | 44,745.5 | 8/24 (33.3%, uniq_vid=5, uniq_cr=7) | 66,840.2 | -33.06% |
| Monthly Overlapping (Sensitivity) | ₹600,000 | 8 | 8/94 (8.5%, uniq_vid=7, uniq_cr=38) | 28,182.1 | 7/21 (33.3%, uniq_vid=6, uniq_cr=14) | 32,669.8 | -13.74% |

## 3. Sensitivity to Simulated Pricing Parameters (Non-Overlapping)
| Pricing Regime | Budget | Opt Observed (Cov) | Opt Views/₹1K | Proxy Views/₹1K | Delta |
|---|---:|---|---:|---:|---:|
| `higher_cpm_uncapped_750k` | ₹1,000,000 | 8/106 (7.5%) | 14,516.5 | 25,859.8 | -43.86% |
| `higher_cpm_uncapped_750k` | ₹600,000 | 5/73 (6.9%) | 14,228.9 | 4,910.6 | +189.76% |
| `midtier_cpm25_cap350k` | ₹1,000,000 | 24/141 (17.0%) | 53,227.0 | 67,655.4 | -21.33% |
| `midtier_cpm25_cap350k` | ₹600,000 | 12/88 (13.6%) | 63,616.0 | 38,400.5 | +65.66% |

## 4. Quantitative Train–Serving Reversal Decomposition (6 Disjoint Cutoffs)
| Budget | Stage | Avg Pool | Slots (Avg Fee) | Observed / Sel (Cov) | Realized Views/₹1K |
|---:|---|---:|---:|---:|---:|
| ₹1,000,000 | `stage1_old_5to9d_pool` | 253.3 | 33 (₹180,697) | 8/33 (24.2%) | 87,006.0 |
| ₹1,000,000 | `stage2_shared_ids_canonical_features` | 253.3 | 75 (₹79,840) | 19/75 (25.3%) | 47,642.3 |
| ₹1,000,000 | `stage3_full_canonical_cohort` | 1629.2 | 107 (₹56,065) | 14/107 (13.1%) | 31,282.6 |
| ₹1,000,000 | `baseline_proxy_full_cohort` | 1629.2 | 18 (₹331,667) | 5/18 (27.8%) | 61,030.8 |
| ₹600,000 | `stage1_old_5to9d_pool` | 253.3 | 31 (₹115,000) | 5/31 (16.1%) | 6,414.5 |
| ₹600,000 | `stage2_shared_ids_canonical_features` | 253.3 | 59 (₹60,898) | 13/59 (22.0%) | 35,792.5 |
| ₹600,000 | `stage3_full_canonical_cohort` | 1629.2 | 76 (₹47,329) | 7/76 (9.2%) | 24,379.2 |
| ₹600,000 | `baseline_proxy_full_cohort` | 1629.2 | 16 (₹221,062) | 5/16 (31.2%) | 48,611.5 |

## 5. Controlled Experimental Variants (Identical Pools, Budgets & Windows)
| Budget | Experimental Variant | Observed / Sel (Cov) | Spend | Pred V/₹1K | Uncond Real V/₹1K | Cond Obs V/₹1K | Mean HHI |
|---:|---|---|---:|---:|---:|---:|---:|
| ₹1,000,000 | Production Knapsack (balanced ROI proxy) | 14/107 (13.1%) | ₹59.99L | 134,426.5 | 31,282.6 | 218,723.2 | 0.096 |
| ₹1,000,000 | Top Historical Reach (Proxy: Greedy Hist Median) | 5/18 (27.8%) | ₹59.70L | 52,659.2 | 61,030.8 | 161,935.1 | 0.418 |
| ₹1,000,000 | Experimental: Greedy Predicted Median Reach (Top P50) | 9/22 (40.9%) | ₹59.55L | 95,317.5 | 79,733.8 | 141,145.8 | 0.392 |
| ₹1,000,000 | Experimental: Greedy Conservative Lower-Bound (Top P10) | 13/22 (59.1%) | ₹59.39L | 84,723.2 | 69,407.0 | 96,108.2 | 0.361 |
| ₹1,000,000 | Experimental: Greedy Risk-Adjusted Value (P10-weighted + Agents) | 11/23 (47.8%) | ₹59.77L | 96,415.6 | 86,664.5 | 134,824.0 | 0.374 |
| ₹1,000,000 | Experimental: Conservative Knapsack (lambda=0.55) | 13/102 (12.8%) | ₹59.95L | 131,979.5 | 36,090.1 | 203,921.0 | 0.106 |
| ₹1,000,000 | Experimental: Uncertainty-Discounted Knapsack (spread penalty) | 19/74 (25.7%) | ₹59.94L | 114,915.2 | 56,199.2 | 137,157.2 | 0.173 |
| ₹1,000,000 | Experimental: Evidence>=5 & 30d Posts>=2 Knapsack | 19/91 (20.9%) | ₹59.92L | 114,432.7 | 35,712.7 | 141,809.6 | 0.111 |
| ₹600,000 | Production Knapsack (balanced ROI proxy) | 7/76 (9.2%) | ₹35.97L | 146,188.7 | 24,379.2 | 222,005.4 | 0.091 |
| ₹600,000 | Top Historical Reach (Proxy: Greedy Hist Median) | 5/16 (31.2%) | ₹35.37L | 49,731.9 | 48,611.5 | 132,158.9 | 0.445 |
| ₹600,000 | Experimental: Greedy Predicted Median Reach (Top P50) | 9/17 (52.9%) | ₹35.62L | 79,957.4 | 61,532.2 | 105,171.6 | 0.415 |
| ₹600,000 | Experimental: Greedy Conservative Lower-Bound (Top P10) | 10/20 (50.0%) | ₹35.71L | 77,898.9 | 43,682.4 | 71,851.6 | 0.339 |
| ₹600,000 | Experimental: Greedy Risk-Adjusted Value (P10-weighted + Agents) | 9/18 (50.0%) | ₹35.34L | 83,628.9 | 53,274.9 | 98,417.9 | 0.392 |
| ₹600,000 | Experimental: Conservative Knapsack (lambda=0.55) | 10/69 (14.5%) | ₹35.98L | 140,467.7 | 37,737.7 | 151,202.9 | 0.130 |
| ₹600,000 | Experimental: Uncertainty-Discounted Knapsack (spread penalty) | 13/58 (22.4%) | ₹35.89L | 122,937.5 | 49,212.8 | 126,431.4 | 0.162 |
| ₹600,000 | Experimental: Evidence>=5 & 30d Posts>=2 Knapsack | 10/62 (16.1%) | ₹35.82L | 122,652.8 | 32,684.4 | 127,951.3 | 0.138 |

## 6. Key Caveats
- Unobserved creator slots are explicitly tracked and never dropped or imputed as zero views; however, aggregate `Uncond Real V/₹1K` divides realized views from observed trending posts by total simulated spend across both observed and unobserved slots.
- Trending-list sampling limits 45-day observation coverage (`2.8%` among ephemeral prior-trending creators vs `26.3%` among mega-tier leaders); results are exploratory and do not claim causal campaign lift.

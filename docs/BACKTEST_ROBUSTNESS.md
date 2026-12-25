# Portfolio Backtest Robustness — SPEND IT RIGHT

## 1. Investigation of Overlap & Independence
1. **Window Overlap in Monthly Cutoffs**: In the 8 monthly cutoffs with 45-day evaluation windows (`DEFAULT_ROLLING_CUTOFFS_UTC`), adjacent windows overlap by 14–17 days. Consequently, the same observed video and creator can appear across consecutive windows (see `repeated_observed_videos` in `backtest_robustness.json`).
2. **Primary Non-Overlapping Design**: The primary comparison (`NON_OVERLAPPING_CUTOFFS_UTC`) partitions the chronological test period into **6 strictly disjoint 45-day windows** (`2023-06-25` → `2024-03-21`), guaranteeing **`repeated_observed_videos == 0`** across windows.
3. **Methodological Parity**: Both strategies use identical pre-cutoff candidate pools (`lookback=180d`, `>= 3` prior posts), identical simulated INR fees, identical `50%` single-creator spend caps, and identical future evaluation windows. Historical subscriber data is unavailable, so the baseline is strictly **`Top Historical Reach (Proxy)`** — never called Most Followed Creators.

## 2. Primary Non-Overlapping vs. Monthly Overlapping Sensitivity
| Regime | Budget | Cutoffs | Optimized Observed (Cov / Unique) | Opt Views/₹1K | Proxy Observed (Cov / Unique) | Proxy Views/₹1K | Delta |
|---|---:|---:|---|---:|---|---:|---:|
| Non-Overlapping (Primary) | ₹1,000,000 | 6 | 11/107 (10.3%, uniq_vid=11, uniq_cr=53) | 25,390.2 | 5/18 (27.8%, uniq_vid=5, uniq_cr=7) | 61,030.8 | -58.40% |
| Non-Overlapping (Primary) | ₹600,000 | 6 | 9/68 (13.2%, uniq_vid=9, uniq_cr=34) | 26,395.7 | 5/16 (31.2%, uniq_vid=5, uniq_cr=11) | 48,611.5 | -45.70% |
| Monthly Overlapping (Sensitivity) | ₹1,000,000 | 8 | 20/134 (14.9%, uniq_vid=19, uniq_cr=50) | 47,297.1 | 8/24 (33.3%, uniq_vid=5, uniq_cr=7) | 66,840.2 | -29.24% |
| Monthly Overlapping (Sensitivity) | ₹600,000 | 8 | 12/93 (12.9%, uniq_vid=11, uniq_cr=39) | 37,791.3 | 7/21 (33.3%, uniq_vid=6, uniq_cr=14) | 32,669.8 | +15.68% |

## 3. Sensitivity to Simulated Pricing Parameters (Non-Overlapping)
| Pricing Regime | Budget | Opt Observed (Cov) | Opt Views/₹1K | Proxy Views/₹1K | Delta |
|---|---:|---|---:|---:|---:|
| `higher_cpm_uncapped_750k` | ₹1,000,000 | 10/112 (8.9%) | 16,003.9 | 25,859.8 | -38.11% |
| `higher_cpm_uncapped_750k` | ₹600,000 | 5/71 (7.0%) | 13,243.4 | 4,910.6 | +169.69% |
| `midtier_cpm25_cap350k` | ₹1,000,000 | 25/142 (17.6%) | 54,710.4 | 67,655.4 | -19.13% |
| `midtier_cpm25_cap350k` | ₹600,000 | 14/81 (17.3%) | 46,806.6 | 38,400.5 | +21.89% |

## 4. Quantitative Train–Serving Reversal Decomposition (6 Disjoint Cutoffs)
| Budget | Stage | Avg Pool | Slots (Avg Fee) | Observed / Sel (Cov) | Realized Views/₹1K |
|---:|---|---:|---:|---:|---:|
| ₹1,000,000 | `stage1_old_5to9d_pool` | 253.3 | 33 (₹181,121) | 8/33 (24.2%) | 86,802.2 |
| ₹1,000,000 | `stage2_shared_ids_canonical_features` | 253.3 | 67 (₹89,418) | 21/67 (31.3%) | 59,733.5 |
| ₹1,000,000 | `stage3_full_canonical_cohort` | 1629.2 | 107 (₹56,056) | 11/107 (10.3%) | 25,390.2 |
| ₹1,000,000 | `baseline_proxy_full_cohort` | 1629.2 | 18 (₹331,667) | 5/18 (27.8%) | 61,030.8 |
| ₹600,000 | `stage1_old_5to9d_pool` | 253.3 | 33 (₹107,848) | 6/33 (18.2%) | 7,075.9 |
| ₹600,000 | `stage2_shared_ids_canonical_features` | 253.3 | 55 (₹65,418) | 13/55 (23.6%) | 35,847.9 |
| ₹600,000 | `stage3_full_canonical_cohort` | 1629.2 | 68 (₹52,824) | 9/68 (13.2%) | 26,395.7 |
| ₹600,000 | `baseline_proxy_full_cohort` | 1629.2 | 16 (₹221,062) | 5/16 (31.2%) | 48,611.5 |

## 5. Controlled Experimental Variants (Identical Pools, Budgets & Windows)
| Budget | Experimental Variant | Observed / Sel (Cov) | Spend | Pred V/₹1K | Uncond Real V/₹1K | Cond Obs V/₹1K | Mean HHI |
|---:|---|---|---:|---:|---:|---:|---:|
| ₹1,000,000 | Production Knapsack (balanced ROI proxy) | 11/107 (10.3%) | ₹59.98L | 130,417.4 | 25,390.2 | 207,763.0 | 0.096 |
| ₹1,000,000 | Top Historical Reach (Proxy: Greedy Hist Median) | 5/18 (27.8%) | ₹59.70L | 52,659.2 | 61,030.8 | 161,935.1 | 0.418 |
| ₹1,000,000 | Experimental: Greedy Predicted Median Reach (Top P50) | 9/22 (40.9%) | ₹59.55L | 95,317.5 | 79,733.8 | 141,145.8 | 0.392 |
| ₹1,000,000 | Experimental: Greedy Conservative Lower-Bound (Top P10) | 13/22 (59.1%) | ₹59.39L | 84,723.2 | 69,407.0 | 96,108.2 | 0.361 |
| ₹1,000,000 | Experimental: Greedy Risk-Adjusted Value (P10-weighted + Agents) | 10/21 (47.6%) | ₹59.67L | 91,577.8 | 97,974.2 | 153,280.6 | 0.392 |
| ₹1,000,000 | Experimental: Conservative Knapsack (lambda=0.55) | 14/96 (14.6%) | ₹59.94L | 123,926.6 | 39,355.1 | 176,435.9 | 0.127 |
| ₹1,000,000 | Experimental: Uncertainty-Discounted Knapsack (spread penalty) | 19/74 (25.7%) | ₹59.94L | 114,915.2 | 56,199.2 | 137,157.2 | 0.173 |
| ₹1,000,000 | Experimental: Evidence>=5 & 30d Posts>=2 Knapsack | 18/85 (21.2%) | ₹59.93L | 112,196.1 | 42,756.9 | 135,362.8 | 0.141 |
| ₹600,000 | Production Knapsack (balanced ROI proxy) | 9/68 (13.2%) | ₹35.92L | 137,960.9 | 26,395.7 | 155,177.5 | 0.108 |
| ₹600,000 | Top Historical Reach (Proxy: Greedy Hist Median) | 5/16 (31.2%) | ₹35.37L | 49,731.9 | 48,611.5 | 132,158.9 | 0.445 |
| ₹600,000 | Experimental: Greedy Predicted Median Reach (Top P50) | 9/17 (52.9%) | ₹35.62L | 79,957.4 | 61,532.2 | 105,171.6 | 0.415 |
| ₹600,000 | Experimental: Greedy Conservative Lower-Bound (Top P10) | 10/20 (50.0%) | ₹35.71L | 77,898.9 | 43,682.4 | 71,851.6 | 0.339 |
| ₹600,000 | Experimental: Greedy Risk-Adjusted Value (P10-weighted + Agents) | 11/19 (57.9%) | ₹34.98L | 85,753.9 | 67,844.2 | 105,569.0 | 0.364 |
| ₹600,000 | Experimental: Conservative Knapsack (lambda=0.55) | 9/70 (12.9%) | ₹35.96L | 136,623.2 | 39,512.4 | 229,913.3 | 0.104 |
| ₹600,000 | Experimental: Uncertainty-Discounted Knapsack (spread penalty) | 13/58 (22.4%) | ₹35.89L | 122,937.5 | 49,212.8 | 126,431.4 | 0.162 |
| ₹600,000 | Experimental: Evidence>=5 & 30d Posts>=2 Knapsack | 13/68 (19.1%) | ₹35.94L | 120,051.7 | 39,766.2 | 165,607.9 | 0.106 |

## 6. Key Caveats
- Unobserved creator slots are explicitly tracked and never dropped or imputed as zero views; however, aggregate `Uncond Real V/₹1K` divides realized views from observed trending posts by total simulated spend across both observed and unobserved slots.
- Trending-list sampling limits 45-day observation coverage (`2.8%` among ephemeral prior-trending creators vs `26.3%` among mega-tier leaders); results are exploratory and do not claim causal campaign lift.

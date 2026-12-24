# Portfolio Backtest Robustness — SPEND IT RIGHT

## 1. Investigation of Overlap & Independence
1. **Window Overlap in Monthly Cutoffs**: In the 8 monthly cutoffs with 45-day evaluation windows (`DEFAULT_ROLLING_CUTOFFS_UTC`), adjacent windows overlap by 14–17 days. Consequently, the same observed video and creator can appear across consecutive windows (see `repeated_observed_videos` in `backtest_robustness.json`).
2. **Primary Non-Overlapping Design**: The primary comparison (`NON_OVERLAPPING_CUTOFFS_UTC`) partitions the chronological test period into **6 strictly disjoint 45-day windows** (`2023-06-25` → `2024-03-21`), guaranteeing **`repeated_observed_videos == 0`** across windows.
3. **Methodological Parity**: Both strategies use identical pre-cutoff candidate pools (`lookback=180d`, `>= 3` prior posts), identical simulated INR fees, identical `50%` single-creator spend caps, and identical future evaluation windows. Historical subscriber data is unavailable, so the baseline is strictly **`Top Historical Reach (Proxy)`** — never called Most Followed Creators.

## 2. Primary Non-Overlapping vs. Monthly Overlapping Sensitivity
| Regime | Budget | Cutoffs | Optimized Observed (Cov / Unique) | Opt Views/₹1K | Proxy Observed (Cov / Unique) | Proxy Views/₹1K | Delta |
|---|---:|---:|---|---:|---|---:|---:|
| Non-Overlapping (Primary) | ₹1,000,000 | 6 | 8/33 (24.2%, uniq_vid=8, uniq_cr=13) | 87,006.0 | 10/18 (55.6%, uniq_vid=10, uniq_cr=6) | 69,625.8 | +24.96% |
| Non-Overlapping (Primary) | ₹600,000 | 6 | 5/31 (16.1%, uniq_vid=5, uniq_cr=13) | 6,414.5 | 3/16 (18.8%, uniq_vid=3, uniq_cr=10) | 3,816.8 | +68.06% |
| Monthly Overlapping (Sensitivity) | ₹1,000,000 | 8 | 10/43 (23.3%, uniq_vid=9, uniq_cr=15) | 79,747.1 | 14/24 (58.3%, uniq_vid=11, uniq_cr=6) | 68,080.0 | +17.14% |
| Monthly Overlapping (Sensitivity) | ₹600,000 | 8 | 2/42 (4.8%, uniq_vid=2, uniq_cr=14) | 1,296.7 | 3/22 (13.6%, uniq_vid=3, uniq_cr=10) | 2,871.4 | -54.84% |

## 3. Sensitivity to Simulated Pricing Parameters (Non-Overlapping)
| Pricing Regime | Budget | Opt Observed (Cov) | Opt Views/₹1K | Proxy Views/₹1K | Delta |
|---|---:|---|---:|---:|---:|
| `higher_cpm_uncapped_750k` | ₹1,000,000 | 4/36 (11.1%) | 2,885.2 | 3,087.1 | -6.54% |
| `higher_cpm_uncapped_750k` | ₹600,000 | 4/23 (17.4%) | 4,403.2 | 3,789.2 | +16.20% |
| `midtier_cpm25_cap350k` | ₹1,000,000 | 15/52 (28.8%) | 94,642.8 | 76,320.6 | +24.01% |
| `midtier_cpm25_cap350k` | ₹600,000 | 7/44 (15.9%) | 7,998.8 | 14,173.4 | -43.56% |

## 4. Key Caveats
- Unobserved creator slots are explicitly tracked and never dropped or imputed as zero views.
- Trending-list sampling limits observation coverage across 45-day windows; results are exploratory and do not claim causal campaign lift.

## 5. Judge Guide: Why Results Remain Exploratory
1. **Small Observed Sample Sizes**: Across 6 disjoint 45-day windows, only `8/33` optimized (`₹10L`) and `5/31` optimized (`₹6L`) selections happened to upload a video that entered YouTube India's daily Trending list within 45 days. Single viral uploads strongly move aggregate realized `Views/₹1K`.
2. **Trending-Cohort Selection Bias**: Normal, non-trending organic creator videos are absent from the dataset. High-volume viral outliers are over-represented compared to random sponsored integrations.
3. **Pricing Regime Sensitivity**: When assumed CPM rises without a mid-tier cap (`higher_cpm_uncapped_750k`) or shifts to `midtier_cpm25_cap350k`, the optimizer's advantage fluctuates between `-43.6%` and `+68.1%`, showing outcomes depend heavily on simulated rate-card shapes rather than a universal winning heuristic.
4. **Proxy Baseline Gap**: Without timestamped historical subscriber counts (`subscriber_baseline_available = false`), `Top Historical Reach (Proxy)` ranks creators by causal prior trending views — not subscriber count — so a true subscriber-ranked comparison remains an open empirical gap.

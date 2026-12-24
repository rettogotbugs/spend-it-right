# Portfolio Backtest Summary — SPEND IT RIGHT

## 1. Subscriber Baseline Availability Check
- **Inspected Source**: `IN_youtube_trending_data.csv`, `post_training_data.csv`, `creator_catalog.csv`.
- **Finding**: `subscriber_baseline_available = false`. The historical YouTube trending dataset contains **no timestamped historical subscriber counts**.
- **Policy Compliance**: Current subscriber counts are not scraped or fabricated. The benchmark implements a clearly labelled **`Top Historical Reach (Proxy)`** baseline ranked by historical median views observed prior to each decision cutoff, under identical budgets, candidate pools, and simulated INR prices.

## 2. Primary Non-Overlapping Backtest (6 Disjoint 45-Day Windows, `2023-06-25` → `2024-03-21`)
Using `catboost_strict_prepublication_v2`, strictly aligned cohort history (`creator_history_snapshots.csv.gz`), and 6 disjoint 45-day windows (`repeated_observed_videos == 0`):

### A. ₹10,00,000 Budget
| Metric | Optimized Portfolio | Top Historical Reach (Proxy) |
|---|---:|---:|
| Selected Slots (Unique Creators) | 107 (52 unique) | 18 (7 unique) |
| Observed Posts / Unobserved Slots | 14 / 93 (14 unique videos) | 5 / 13 (5 unique videos) |
| Observation Coverage | 13.08% | 27.78% |
| Total Simulated Spend / Unallocated | ₹59,99,000 / ₹1,000 | ₹59,70,000 / ₹30,000 |
| Realized Gross Views | 18,76,64,478 | 36,43,53,875 |
| Realized Views per ₹1,000 Spent | **31,282.6** | **61,030.8** (`-48.74%`) |

### B. ₹6,00,000 Budget
| Metric | Optimized Portfolio | Top Historical Reach (Proxy) |
|---|---:|---:|
| Selected Slots (Unique Creators) | 76 (39 unique) | 16 (11 unique) |
| Observed Posts / Unobserved Slots | 7 / 69 (7 unique videos) | 5 / 11 (5 unique videos) |
| Observation Coverage | 9.21% | 31.25% |
| Total Simulated Spend / Unallocated | ₹35,97,000 / ₹3,000 | ₹35,37,000 / ₹63,000 |
| Realized Gross Views | 8,76,92,149 | 17,19,38,715 |
| Realized Views per ₹1,000 Spent | **24,379.2** | **48,611.5** (`-49.85%`) |

*Note*: Aligning serving history to the full `248,111`-snapshot cohort eliminates the prior `5–9d` subset inflation and expands the candidate pool from ~250 to ~1,630 creators per cutoff. Under default CPM pricing (`₹30K–₹450K`), the optimizer picks many lower-fee mid-tier creators who enter YouTube Trending less frequently (`9.2%–13.1%` vs. `27.8%–31.3%` for top-reach proxy leaders). See [BACKTEST_ROBUSTNESS.md](BACKTEST_ROBUSTNESS.md) for pricing sensitivity where `₹6L` shifts to `+189.76%` / `+65.66%`.

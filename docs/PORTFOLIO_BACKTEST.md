# Portfolio Backtest Summary — SPEND IT RIGHT

## 1. Subscriber Baseline Availability Check
- **Inspected Source**: `IN_youtube_trending_data.csv`, `post_training_data.csv`, `creator_catalog.csv`.
- **Finding**: `subscriber_baseline_available = false`. The historical YouTube trending dataset contains **no timestamped historical subscriber counts**.
- **Policy Compliance**: Current subscriber counts are not scraped or fabricated. The benchmark implements a clearly labelled **`Top Historical Reach (Proxy)`** baseline ranked by historical median views observed prior to each decision cutoff, under identical budgets, candidate pools, and simulated INR prices.

## 2. Primary Non-Overlapping Backtest (6 Disjoint 45-Day Windows, `2023-06-25` → `2024-03-21`)
Using `catboost_strict_prepublication_v2` and strictly disjoint 45-day windows (`repeated_observed_videos == 0`):

### A. ₹10,00,000 Budget
| Metric | Optimized Portfolio | Top Historical Reach (Proxy) |
|---|---:|---:|
| Selected Slots (Unique Creators) | 33 (13 unique) | 18 (6 unique) |
| Observed Posts / Unobserved Slots | 8 / 25 (8 unique videos) | 10 / 8 (10 unique videos) |
| Observation Coverage | 24.24% | 55.56% |
| Total Simulated Spend / Unallocated | ₹59,63,000 / ₹37,000 | ₹59,40,000 / ₹60,000 |
| Realized Gross Views | 51,88,16,684 | 41,35,77,076 |
| Realized Views per ₹1,000 Spent | **87,006.0** | **69,625.8** (+24.96%) |

### B. ₹6,00,000 Budget
| Metric | Optimized Portfolio | Top Historical Reach (Proxy) |
|---|---:|---:|
| Selected Slots (Unique Creators) | 31 (13 unique) | 16 (10 unique) |
| Observed Posts / Unobserved Slots | 5 / 26 (5 unique videos) | 3 / 13 (3 unique videos) |
| Observation Coverage | 16.13% | 18.75% |
| Total Simulated Spend / Unallocated | ₹35,65,000 / ₹35,000 | ₹35,45,000 / ₹55,000 |
| Realized Gross Views | 2,28,67,680 | 1,35,30,482 |
| Realized Views per ₹1,000 Spent | **6,414.5** | **3,816.8** (+68.06%) |

For monthly overlapping window sensitivity and simulated pricing parameter sensitivity (where outcomes vary noticeably across CPM/cap regimes due to small observed counts), see [BACKTEST_ROBUSTNESS.md](BACKTEST_ROBUSTNESS.md).

# Strict Pre-Publication Model Evaluation (`catboost_strict_prepublication_v2`)

## 1. Original `v1.0.0` vs. Strict Pre-Publication `v2`
| Metric (All Test, N=1,207) | Original `v1.0.0` (with target metadata) | Strict `v2` (pre-publication only) | Delta (`v2 - v1`) |
|---|---:|---:|---:|
| MAE (views) | 4,753,852 | 4,796,962 | +43,110 |
| RMSLE (log1p) | 0.7459 | 0.7690 | +0.0231 |
| R² (log1p) | 0.5851 | 0.5590 | -0.0261 |
| Spearman ρ | 0.7986 | 0.7713 | -0.0273 |

## 2. Target Window Sensitivity (`5–9d` Primary vs. `6–8d` Narrower Cohort)
| Cohort Window | Total Eligible | Unique Creators | Train / Val / Test | MAE | RMSLE | R² (log) | Spearman ρ | Calibrated 80% Cov |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **5.0–9.0 days (Primary)** | 8,043 | 1,931 | 5,630 / 1,206 / 1,207 | 4,796,962 | 0.7690 | 0.5590 | 0.7713 | 81.44% |
| **6.0–8.0 days (Narrower)** | 3,269 | 979 | 2,288 / 490 / 491 | 8,262,776 | 0.8102 | 0.4045 | 0.6948 | 84.11% |

*Decision*: Retained `5.0–9.0 days` as the primary cohort (nearly 2x creator coverage: 1,931 vs. 979), while explicitly documenting the observation-age spread.

## 3. Segment Breakdown (`v2` Chronological Test)
### By Target Observation Age Band
| Age Band | N | Coverage | Mean Width | MAE | RMSLE |
|---|---:|---:|---:|---:|---:|
| 5.0-6.0d | 755 | 80.1% | 12,298,775 | 2,720,954 | 0.7232 |
| 6.0-7.0d | 387 | 86.6% | 18,792,400 | 7,053,970 | 0.7459 |
| 7.0-9.0d | 65 | 66.1% | 22,150,196 | 15,472,706 | 1.2617 |

### By Historical Evidence Depth
| History Segment | N | Coverage | MAE | Median AE | RMSLE | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| 0_prior_posts (cold_start) | 51 | 84.3% | 6,242,595 | 2,379,218 | 1.1001 | 0.0000 |
| 1_to_4_prior_posts (limited) | 68 | 80.9% | 4,105,950 | 1,371,861 | 0.8229 | 0.7006 |
| 5_plus_prior_posts (stronger) | 1,088 | 81.3% | 4,772,386 | 1,476,103 | 0.7463 | 0.7908 |

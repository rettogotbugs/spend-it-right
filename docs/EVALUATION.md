# Model Evaluation Report — SPEND IT RIGHT (catboost_strict_prepublication_v2)

- **Model Version**: `catboost_strict_prepublication_v2`
- **Target**: near-seven-day observed views (5.0-9.0 days post-publication; median age 5.77d)
- **Cohort**: 2020-08-12 to 2024-04-15 UTC (India YouTube Trending Cohort)
- **Chronological Split Counts**: Train `5,630` / Validation `1,206` / Test `1,207`

## 1. Strict Model & Baseline Comparison
| Model | Split | N | MAE (views) | Median AE | RMSE (views) | RMSLE | R² (log) | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost Strict v2 (P50, All Test) | chronological_test | 1,207 | 4,796,962 | 1,523,895 | 11,839,174 | 0.7690 | 0.5590 | 0.7713 |
| CatBoost Strict v2 (P50, History Subset) | chronological_test | 1,156 | 4,733,184 | 1,474,130 | 11,302,466 | 0.7510 | 0.5812 | 0.7875 |
| Baseline A: Creator Recent 5-Post Median | chronological_test | 1,156 | 5,321,512 | 1,707,836 | 11,523,193 | 1.2885 | -0.2329 | 0.6465 |
| Baseline A2: Creator All-Prior Median | chronological_test | 1,156 | 5,799,934 | 1,677,685 | 12,903,950 | 1.2212 | -0.1075 | 0.6288 |
| CatBoost Strict v2 (P50, Validation) | validation | 1,206 | 3,970,949 | 1,459,089 | 9,106,254 | 0.7620 | 0.5664 | 0.7958 |

## 2. Prediction Interval Calibration (Target Nominal 80% via CQR)
- **Raw Test Coverage**: `65.29%` → **Calibrated Test Coverage**: `81.44%` (`q_hat_log = 0.230298`)
- **Mean / Median Width**: `14,911,348` / `8,976,238` views
- **Quantile Crossing Rate**: Test `0.00%`, Validation `0.08%`
- **Test Pinball Loss (views)**: P10 `656,064.8` | P50 `2,398,480.9` | P90 `1,967,895.6`

## 3. Top Feature Importances (P50 Strict v2)
| Feature | Importance |
|---|---:|
| prev_5_mean_views | 21.8621 |
| prev_5_std_views | 9.8773 |
| days_since_last_prior_post | 6.4141 |
| prev_all_median_views | 6.2750 |
| prior_posts_30d | 4.7309 |
| hist_mean_pub_hour_utc | 4.7204 |
| hist_comment_to_view_ratio | 4.2500 |
| hist_primary_category_id | 4.0648 |
| prev_5_median_likes | 3.9610 |
| prev_5_median_views | 3.9088 |
| prev_mean_title_len | 2.8975 |
| prev_mean_tag_count | 2.8668 |

## 4. Limitations
- Strict pre-publication constraint: v2 removes all target-post title, tag, description, assigned category, and publish-hour features (retained only in archived v1 comparison), which can reduce point accuracy while guaranteeing valid pre-publication forecasting.
- Trending-list selection bias: dataset only observes videos that appeared on YouTube India trending lists.
- Near-seven-day age spread: eligible snapshots span 5.0–9.0 days (median 5.77 days) rather than an exact 168-hour mark.
- Temporal shift caveat: conformalized quantile calibration is fit on 2022–2023 validation data and evaluated on 2023–2024 test data; coverage under future regime shifts is empirical, not guaranteed.
- Cold-start uncertainty: 51 test videos (4.2%) have 0 prior observed posts in the cohort and rely on global priors.

# Model Evaluation Report — SPEND IT RIGHT (catboost_strict_prepublication_v2)

- **Model Version**: `catboost_strict_prepublication_v2`
- **Target**: near-seven-day observed views (5.0-9.0 days post-publication; median age 5.77d)
- **Cohort**: 2020-08-12 to 2024-04-15 UTC (India YouTube Trending Cohort)
- **Chronological Split Counts**: Train `5,630` / Validation `1,206` / Test `1,207`

## 1. Strict Model & Baseline Comparison
| Model | Split | N | MAE (views) | Median AE | RMSE (views) | RMSLE | R² (log) | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost Strict v2 (P50, All Test) | chronological_test | 1,207 | 4,796,962 | 1,523,895 | 11,839,174 | 0.7690 | 0.5590 | 0.7713 |
| CatBoost Strict v2 (P50, Common Subset) | chronological_test | 1,043 | 4,981,095 | 1,550,328 | 11,739,828 | 0.7398 | 0.5827 | 0.7878 |
| Baseline A: Creator Recent 5-Post Average (5-9d Target Window) | chronological_test | 1,043 | 4,933,612 | 1,638,276 | 10,620,605 | 0.7311 | 0.5926 | 0.7907 |
| Reference: Creator Prior 5-Post Median (Any Snapshot Age) | chronological_test | 1,156 | 5,321,512 | 1,707,836 | 11,523,193 | 1.2885 | -0.2329 | 0.6465 |
| CatBoost Strict v2 (P50, Validation) | validation | 1,206 | 3,970,949 | 1,459,089 | 9,106,254 | 0.7620 | 0.5664 | 0.7958 |

## 1b. Does AI Outperform a Creator's Own Recent Average?
- **Baseline Definition**: Creator Recent 5-Post Average (5-9d Target Window) — Arithmetic mean of the same creator's up to 5 most recent eligible historical posts whose 5-9 day post-publication view outcome was already observable on or before the target post's publication timestamp. Marked unavailable when 0 eligible prior outcomes exist (no global fill).
- **Observability Cutoff**: Same creator only, target post excluded, both snapshot published_at and conservative effective_observed_at (date-only 00:00:00Z clamped to 23:59:59Z) <= target.published_at.
- **Coverage**: `1,043 / 1,207` (`86.41%`) across `359` of `474` unique test creators (`164` unavailable: `51` with 0 prior trending snapshots, `113` with prior snapshots lacking an observable 5-9d outcome at prediction cutoff).

| Population & Model | N | Coverage | MAE (views) | Median AE | RMSLE | R² (log) | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost Strict v2 (All Test) | 1,207 | 100.00% | 4,796,962 | 1,523,895 | 0.7690 | 0.5590 | 0.7713 |
| CatBoost Strict v2 (Common Subset) | 1,043 | 86.41% | 4,981,095 | 1,550,328 | 0.7398 | 0.5827 | 0.7878 |
| Creator Recent 5-Post Average (5-9d) | 1,043 | 86.41% | 4,933,612 | 1,638,276 | 0.7311 | 0.5926 | 0.7907 |

- **Interpretation**: On the shared 1,043-post evaluation subset (86.41% of the 1,207 test posts), the non-ML Creator Recent Average outperforms CatBoost Strict v2 on MAE, RMSLE, log R², Spearman ρ, while CatBoost achieves a lower Median AE (1,550,328 vs 1,638,276). Crucially, CatBoost also predicts across all 1,207 test posts (100% coverage, including 164 posts without observable prior 5-9d outcomes) and outputs CQR-calibrated P10-P90 intervals.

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

## 5. Portfolio Comparison Baseline: Reach Proxy vs. Most-Followed Creators
- **Subscriber Baseline Status**: `subscriber_baseline_available = false` (`IN_youtube_trending_data.csv` contains zero subscriber/follower columns across all snapshots; fixing gzip decompression recovered `34/36` (`94.4%`) pilot Wayback counts in `subscriber_recovery_audit.json`, but `41.7%–50.0%` `>180d` staleness on random active Indian channels in late-2023/Feb-2024 cutoffs, `Spearman(subs, views)=0.6557`, and Archive.org `[Errno 61]` sequential rate limits prevent unbiased `2,072`-creator recovery).
- **Retained Comparison Baseline**: **`Top Historical Reach (Proxy)`** — ranks eligible creators (`>= 3` prior posts, `<= 180d` lookback, constrained by `50%` single-creator cap and simulated INR CPM fees) strictly by pre-cutoff historical median views (`prev_all_median_views <= t_cut`). Never mislabeled as *Most Followed Creators*.
- **Exploratory 6-Window Outcomes (`portfolio_backtest.json`)**: Production Knapsack achieves `25,390.2` vs. `61,030.8` V/₹1K (`-58.40%`) at `₹10,00,000` (`11/107` observed vs. `5/18` proxy) and `26,395.7` vs. `48,611.5` V/₹1K (`-45.70%`) at `₹6,00,000` (`9/68` vs. `5/16`). Both metrics reflect sparse trending-list observation coverage rather than non-trending uploads.

## 6. Trend Scout Rolling-Origin Forecast Evaluation (`+1w..+4w`)
- **Granularity & Method**: 15 YouTube India Trending content categories (not open-ended semantic topics) · Causal Log1p EWMA (alpha=0.25, fast/slow trajectory alpha=0.35/0.12)
- **Rolling Evaluation Scope**: `39` chronological origins (`2023-06-20` → `2024-03-12`), identical common population across all 4 models (`N=2,047` all, `N=2,015` sufficient cadence).
- **Category Cadence Breakdown**: 15 total categories across 39 origins: 13 always sufficient, 1 mixed (Category 29 (4/39 sufficient, 35/39 sparse)), 1 always sparse (Pets & Animals).
- **MAE Improvement**: `-24.04%` vs. Naive Last Observed; `-12.04%` vs. 4-Week Moving Average.
- **Walk-Forward Residual Band Coverage (`q80_log`)**: `73.62%` overall (`1,507/2,047`), `73.45%` sufficient-cadence (`1,480/2,015`), `74.61%` at +1w (**uncalibrated heuristic residual band**, not conformal-calibrated).

| Forecaster (Weekly Category Median Views) | N | MAE | RMSE | sMAPE | MASE |
|---|---:|---:|---:|---:|---:|
| Trend Scout (Log1p EWMA alpha=0.25) | 2,047 | 358,321.1 | 836,713.4 | 40.81% | 0.6119 |
| Naive Baseline (Last Observed Week) | 2,047 | 471,737.6 | 1,106,387.4 | 49.88% | 0.8064 |
| 4-Week Moving Average Baseline | 2,047 | 407,348.2 | 926,510.9 | 44.30% | 0.6815 |
| 8-Week Moving Average Baseline | 2,047 | 409,399.8 | 922,733.2 | 43.34% | 0.6534 |

### Trend Scout Error by Forecast Horizon
| Horizon | N | MAE | RMSE | sMAPE | MASE |
|---|---:|---:|---:|---:|---:|
| +1w | 512 | 356,415.2 | 818,768.8 | 40.06% | 0.6062 |
| +2w | 511 | 361,679.6 | 851,661.5 | 41.17% | 0.6177 |
| +3w | 512 | 357,989.3 | 845,817.2 | 40.73% | 0.6121 |
| +4w | 512 | 357,207.0 | 830,234.9 | 41.28% | 0.6115 |

## 7. Campaign Auditor Real-Cohort Descriptive Audit (No Ground-Truth Fraud Labels)
- **Methodology**: Deterministic, strictly pre-cutoff statistical trust checks (peer-group MAD modified Z-scores with minimum peer `N >= 15` and global cohort fallback, creator-relative 5-post vs all-history view shifts, dispersion/skew, and record consistency) paired with metadata-based category/constraint suitability. **`used_trained_ml_classifier = false`**.
- **Ground-Truth Limitation**: `ground_truth_labels_available = false`. No supervised fraud/manipulation or brand-safety labels exist in `IN_youtube_trending_data.csv`; precision/recall/F1 are intentionally NOT fabricated.
- **Evaluated Active Cohort (`<= 2024-04-15`)**: `2,068` creators (`>= 1` prior post in 240d); `review_recommended` rate `8.22%`, `insufficient_evidence` rate `7.06%`, global fallback used for `5` creator(s).

| Trust Classification | Creators |
|---|---:|
| no_significant_anomaly | 1,752 |
| insufficient_evidence | 146 |
| review_recommended | 170 |

| Review Signal Triggered | Creators Flagged |
|---|---:|
| hist_like_to_view_ratio | 39 |
| hist_comment_to_view_ratio | 27 |
| engagement_ratio_decoupling | 26 |
| creator_recent_view_shift | 100 |
| historical_view_variability | 32 |

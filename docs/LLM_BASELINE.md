# LLM Zero-Shot Baseline Report — SPEND IT RIGHT

- **Status**: `pending_credentials`
- **Provider**: `none`
- **Model Identifier**: `None`
- **Prompt Version**: `llm_baseline_v2.0.0_strict_prepub` (Temperature `0.0`)
- **Fixed Evaluation Subset**: `N = 200` deterministic chronological test rows (`seed=42`)
- **Failed Requests**: `0`

## Input Feature Manifest (Strict Pre-Publication Only)
`video_id`, `creator_id`, `prior_post_count`, `prior_snapshot_count`, `has_prior_history`, `prev_5_median_views`, `prev_5_mean_views`, `prev_all_median_views`, `prev_5_std_views`, `prev_5_cv_views`, `prev_5_median_likes`, `prev_5_median_comments`, `hist_like_to_view_ratio`, `hist_comment_to_view_ratio`, `days_since_last_prior_post`, `prior_posts_30d`, `prior_posts_90d`, `prev_mean_title_len`, `prev_mean_tag_count`, `prev_has_description_rate`, `hist_primary_category_id`, `hist_primary_category_share`, `hist_unique_categories_count`, `hist_mean_pub_hour_utc`, `hist_std_pub_hour_utc`, `hist_mode_pub_dayofweek_utc`, `hist_mean_posting_interval_days`

## Benchmarks on Identical 200-Row Subset
- **CatBoost Strict `v2` P50 (`N=200`)**: MAE `4,203,844`, Median AE `1,216,375`, RMSLE `0.7406`, Spearman `0.7631`.
- **Creator Recent 5-Post Median (`N=190` with history)**: MAE `5,306,667`, Median AE `1,875,458`, RMSLE `1.4127`, Spearman `0.6012`.
- **LLM Estimate**: `pending_credentials` — LLM credentials are not configured (LLM_PROVIDER=none or missing API key). Comparison is marked pending; no predictions were fabricated.

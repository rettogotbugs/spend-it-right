# LLM Zero-Shot Baseline Report — SPEND IT RIGHT

- **Status**: `pending_credentials`
- **Provider**: `none`
- **Model Identifier**: `None`
- **Prompt Version**: `llm_baseline_v2.1.0_strict_prepub` (Temperature `0.0`)
- **Prompt Hash (SHA-256)**: `ea86837fcd015a62c0bb77016e6a7432a74b392d51fd25e7587edf848a1ddf9a`
- **Evaluation Scope**: `N = 1,207` chronological test posts (`valid = 0`, `failed = 0`, `coverage = 0.00%`)
- **Missing Environment Variables (if pending)**: `LLM_PROVIDER (openai | gemini | anthropic), LLM_MODEL, OPENAI_API_KEY (or GEMINI_API_KEY / ANTHROPIC_API_KEY)`

## Evaluation Methodology
Independent zero-shot prediction per post using strictly pre-publication creator history + anonymized creator_id (no target views/metadata, no raw video_id in prompt, temperature=0.0, finite non-negative JSON validation, SHA-256 cached).

## Input Feature Manifest (Strict Pre-Publication Only; Zero Target/Raw Video ID)
`creator_id`, `prior_post_count`, `prior_snapshot_count`, `has_prior_history`, `prev_5_median_views`, `prev_5_mean_views`, `prev_all_median_views`, `prev_5_std_views`, `prev_5_cv_views`, `prev_5_median_likes`, `prev_5_median_comments`, `hist_like_to_view_ratio`, `hist_comment_to_view_ratio`, `days_since_last_prior_post`, `prior_posts_30d`, `prior_posts_90d`, `prev_mean_title_len`, `prev_mean_tag_count`, `prev_has_description_rate`, `hist_primary_category_id`, `hist_primary_category_share`, `hist_unique_categories_count`, `hist_mean_pub_hour_utc`, `hist_std_pub_hour_utc`, `hist_mode_pub_dayofweek_utc`, `hist_mean_posting_interval_days`

## Three-Way Benchmark (`CatBoost Strict v2` vs. `Creator Recent Average` vs. `LLM Baseline`)
| Model | N | Coverage | MAE | Median AE | RMSE | RMSLE | R² (log) | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost Strict `v2` (Complete Test) | 1,207 | 100.00% | 4,796,962 | 1,523,895 | 11,839,174 | 0.7690 | 0.5590 | 0.7713 |
| Creator Recent 5-Post Avg (5-9d Window) | 1,043 | 86.41% | 4,933,612 | 1,638,276 | 10,620,605 | 0.7311 | 0.5926 | 0.7907 |
| LLM Baseline (`none`) | 0 | 0.00% | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

- **Status Note**: LLM credentials are not configured (missing: LLM_PROVIDER (openai | gemini | anthropic), LLM_MODEL, OPENAI_API_KEY (or GEMINI_API_KEY / ANTHROPIC_API_KEY)). Evaluation remains pending; no LLM predictions were fabricated.

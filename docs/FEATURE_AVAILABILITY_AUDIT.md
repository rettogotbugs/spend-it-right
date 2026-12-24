# Feature Availability & Temporal Leakage Audit — SPEND IT RIGHT

## Executive Finding
An exhaustive audit of all **37 features** used in `catboost_quantile_cqr_v1.0.0` (`backend/artifacts/feature_manifest.json`) identified **two distinct groups**:
1. **No raw view/like/comment leakage**: None of the `v1.0.0` features used the target video's `view_count`, `likes`, `comment_count`, or snapshots observed after `target.published_at` (midnight-stamped `trending_date` rows were conservatively treated as `23:59:59Z`).
2. **Target-post metadata & timestamp leakage/unavailability (35.63% of v1 importance)**: **19 of the 37 features** in `v1.0.0` came from the target video's observed record (`title`, `tags`, `description`, `categoryId`, `pub_hour_utc`, `pub_dayofweek_utc`, `pub_month_utc`, plus `text_svd_0..7` computed on target `title + tags`). Even when `TfidfVectorizer` was fitted only on `train`, target `title`, `tags`, `description`, and `categoryId` can be edited after upload and are **not available** before a creator writes/produces a future sponsored post; similarly, exact `pub_hour_utc` and `pub_dayofweek_utc` are not known in advance before scheduling/publishing. Furthermore, at portfolio-planning time (`t_cut`), dummy values had to be substituted for these fields, creating train/serve skew.

**Policy Decision**: All **19** target-post metadata/timestamp features are **excluded** from the strict model (`catboost_strict_prepublication_v2`) and replaced with strictly causal **historical creator patterns** (historical modal category, historical posting-hour/weekday distributions, historical posting cadence).

---

## 1. Complete Feature-by-Feature Audit (`v1.0.0` + New Strict `v2` Features)

### Group A — Definitely Pre-Publication (Retained / Added in `v2`)
All computed strictly from prior creator videos (`video_id != target_video_id` and `effective_observed_at <= forecast_cutoff_utc`), preserving `NaN` when prior history is absent.

| Feature | Information Contained | Source | First Available | Before Target Live? | Future Info Risk? | Action |
|---|---|---|---|---|---|---|
| `prior_post_count` | Distinct prior observed videos for creator | Deduplicated cohort snapshots | Before forecast time | Yes | None | **Retain** |
| `prior_snapshot_count` | Total prior trending snapshots for creator | Deduplicated cohort snapshots | Before forecast time | Yes | None | **Retain** |
| `has_prior_history` | Indicator (`prior_post_count > 0`) | Derived from `prior_post_count` | Before forecast time | Yes | None | **Retain** |
| `prev_5_median_views` | Median latest views across up to 5 prior posts | Prior snapshots `<= t` | After prior posts observed | Yes | None | **Retain** |
| `prev_5_mean_views` | Mean latest views across up to 5 prior posts | Prior snapshots `<= t` | After prior posts observed | Yes | None | **Retain** |
| `prev_all_median_views` | Median latest views across all prior posts | Prior snapshots `<= t` | After prior posts observed | Yes | None | **Retain** |
| `prev_5_std_views` | Sample std of views across up to 5 prior posts | Prior snapshots `<= t` | After ≥2 prior posts | Yes | None | **Retain** |
| `prev_5_cv_views` | Coefficient of variation (`std / mean`) | Prior snapshots `<= t` | After ≥2 prior posts | Yes | None | **Retain** |
| `prev_5_median_likes` | Median latest likes across up to 5 prior posts | Prior snapshots `<= t` | After prior posts observed | Yes | None | **Retain** |
| `prev_5_median_comments` | Median latest comments across up to 5 prior posts | Prior snapshots `<= t` | After prior posts observed | Yes | None | **Retain** |
| `hist_like_to_view_ratio` | Sum prior likes / sum prior views | Prior snapshots `<= t` | After prior posts observed | Yes | None | **Retain** |
| `hist_comment_to_view_ratio` | Sum prior comments / sum prior views | Prior snapshots `<= t` | After prior posts observed | Yes | None | **Retain** |
| `prev_mean_title_len` | Mean title char length of prior posts | Prior video metadata `<= t` | Before target live | Yes | Minimal (prior titles) | **Retain** |
| `prev_mean_tag_count` | Mean tag count of prior posts | Prior video metadata `<= t` | Before target live | Yes | Minimal (prior tags) | **Retain** |
| `prev_has_description_rate` | Share of prior posts with description | Prior video metadata `<= t` | Before target live | Yes | Minimal | **Retain** |
| `hist_primary_category_id` *(new in v2)* | Creator's modal `categoryId` across prior posts | Prior posts `<= t` | Before target live | Yes | None | **Add in v2** |
| `hist_primary_category_share` *(new in v2)* | Fraction of prior posts in creator's modal category | Prior posts `<= t` | Before target live | Yes | None | **Add in v2** |
| `hist_unique_categories_count` *(new in v2)* | Count of distinct categories posted by creator | Prior posts `<= t` | Before target live | Yes | None | **Add in v2** |
| `hist_mean_pub_hour_utc` *(new in v2)* | Mean UTC publish hour across creator's prior posts | Prior `publishedAt <= t` | Before target live | Yes | None | **Add in v2** |
| `hist_std_pub_hour_utc` *(new in v2)* | Std of UTC publish hour across prior posts | Prior `publishedAt <= t` | Before target live | Yes | None | **Add in v2** |
| `hist_mode_pub_dayofweek_utc` *(new in v2)* | Modal UTC weekday (0–6) across prior posts | Prior `publishedAt <= t` | Before target live | Yes | None | **Add in v2** |
| `hist_mean_posting_interval_days` *(new in v2)* | Mean days between consecutive prior posts | Prior `publishedAt <= t` | After ≥2 prior posts | Yes | None | **Add in v2** |

---

### Group B — Conditional / Forecast-Time Reference Features (Retained with Explicit Definition)
These measure recency/cadence relative to the **forecast reference timestamp** ($t_{\text{ref}}$, which equals `target.published_at` in post-level evaluation and `cutoff_utc` in portfolio planning). They do not read any target-post attributes, but require knowing *when* a forecast is requested.

| Feature | Information Contained | Source | Availability | Condition / Caveat | Action |
|---|---|---|---|---|---|
| `days_since_last_prior_post` | Days elapsed from latest prior post to forecast reference time $t_{\text{ref}}$ | `t_ref - last_prior_pub` | Known at forecast time | Uses $t_{\text{ref}}$; in planning/backtest $t_{\text{ref}} = t_{\text{cut}}$ | **Retain (as `days_since_last_prior_post` relative to $t_{\text{ref}}$)** |
| `prior_posts_30d` | Prior observed posts in `[t_ref - 30d, t_ref)` | Prior `publishedAt` | Known at forecast time | Depends only on prior posts before $t_{\text{ref}}$ | **Retain** |
| `prior_posts_90d` *(new in v2)* | Prior observed posts in `[t_ref - 90d, t_ref)` | Prior `publishedAt` | Known at forecast time | Smooths 30d sparsity | **Add in v2** |

---

### Group C — Post-Publication / Unverifiable Pre-Publish Target Metadata (Disallowed & Removed in `v2`)
All 19 features below belonged to `v1.0.0` (`35.63%` of combined P50 importance) and are **removed** from `catboost_strict_prepublication_v2`:

| Feature (`v1.0.0`) | `v1` P50 Importance | Reason Disallowed in Strict Pre-Publication Model |
|---|---:|---|
| `text_svd_0` .. `text_svd_7` (8 features) | 21.06% (sum) | Derived from target video `title` and `tags`; editable post-upload and unavailable before creator produces the sponsored post. |
| `pub_hour_utc` | 4.43% | Target video's actual upload hour; unknown prior to publishing (replaced by `hist_mean_pub_hour_utc`, `hist_std_pub_hour_utc`). |
| `title_length_chars` | 1.40% | Target video's title character length; unavailable before creative drafting / editable after upload. |
| `pub_month_utc` | 1.37% | Target video's actual publication month timestamp component. |
| `category_id` | 1.22% | Target video's assigned category (replaced by `hist_primary_category_id`). |
| `category_match_prior_share` | 1.20% | Compares target video's `category_id` to history (replaced by `hist_primary_category_share`). |
| `tag_count` | 1.08% | Target video's tag count; unavailable pre-publish / editable post-upload. |
| `has_description` | 1.00% | Target video's description presence; editable post-upload. |
| `title_caps_ratio` | 0.97% | Target video's title capitalization; unavailable pre-publish. |
| `description_length_chars` | 0.91% | Target video's description length; editable post-upload. |
| `title_word_count` | 0.66% | Target video's title word count; unavailable pre-publish. |
| `pub_dayofweek_utc` | 0.44% | Target video's actual upload weekday (replaced by `hist_mode_pub_dayofweek_utc`). |
| `title_has_question_or_exclaim` | 0.04% | Target video's title punctuation; unavailable pre-publish. |

*(Note: `prev_mean_title_len`, `prev_mean_tag_count`, and `prev_has_description_rate` only summarize **prior** posts observed before $t_{\text{ref}}$; while prior titles/tags could theoretically have been edited before $t_{\text{ref}}$, they represent observed historical creator norms at $t_{\text{ref}}$ and contain zero target-post information.)*

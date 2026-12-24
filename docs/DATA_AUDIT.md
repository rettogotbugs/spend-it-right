# Data Quality & Target Eligibility Audit — SPEND IT RIGHT

## 1. Phase A — Raw Dataset Inspection
- **Available Raw Files**: `IN_category_id.json`, `IN_youtube_trending_data.csv`
- **Actual Raw Columns (16)**: `video_id`, `title`, `publishedAt`, `channelId`, `channelTitle`, `categoryId`, `trending_date`, `tags`, `view_count`, `likes`, `dislikes`, `comment_count`, `thumbnail_link`, `comments_disabled`, `ratings_disabled`, `description`
- **Raw Rows (Full CSV)**: 255,244
- **Full Raw Observation Span (UTC)**: `2020-08-12T00:00:00+00:00` → `2026-12-24T00:00:00+00:00`
- **Excluded Post-Cutoff Rows (`> 2024-04-15`)**: 3,967 (all 3,967 are from `2026-12-05` onward, excluded to prevent mixing incompatible chart/view definitions)

### Primary Cohort (`observed_at <= 2024-04-15T23:59:59Z`)
- **Cohort Raw Rows**: 251,277
- **Exact Duplicate Rows**: 78
- **Duplicate `(video_id, observed_at)` Rows Removed**: 3,166 (resolved deterministically by keeping the highest-engagement/latest snapshot on that date)
- **Cohort Deduplicated Rows**: 248,111
- **Unique `video_id`s**: 78,847
- **Unique Anonymized Creators**: 4,521
- **Videos with >= 2 Observations**: 64,557
- **Cohort Publication Span (UTC)**: `2020-07-23T11:30:37+00:00` → `2024-04-15T05:47:57+00:00`
- **Cohort Observation Span (UTC)**: `2020-08-12T00:00:00+00:00` → `2024-04-15T00:00:00+00:00`

### Missing Values by Column (Full Raw CSV)
| Column | Missing Count |
|---|---:|
| `video_id` | 0 |
| `title` | 0 |
| `publishedAt` | 0 |
| `channelId` | 0 |
| `channelTitle` | 1 |
| `categoryId` | 0 |
| `trending_date` | 0 |
| `tags` | 0 |
| `view_count` | 0 |
| `likes` | 0 |
| `dislikes` | 0 |
| `comment_count` | 0 |
| `thumbnail_link` | 0 |
| `comments_disabled` | 0 |
| `ratings_disabled` | 0 |
| `description` | 19,548 |

### Observations per Video Distribution (Top 12 Counts, Deduplicated Cohort)
| Snapshots per Video | Unique Videos |
|---:|---:|
| 1 | 14,290 |
| 2 | 17,251 |
| 3 | 17,726 |
| 4 | 13,448 |
| 5 | 8,728 |
| 6 | 4,444 |
| 7 | 1,968 |
| 8 | 723 |
| 9 | 215 |
| 10 | 44 |
| 11 | 10 |

### Publication-to-Observation Age (Days, Deduplicated Cohort)
- **Min / P05 / P25 / Median / P75 / P90 / P95 / Max**: `-0.4543` / `0.2352` / `0.7645` / `1.7291` / `2.8764` / `4.4433` / `5.2727` / `30.4166`
- *Note*: Negative `min` (`-0.4543` days) occurs because `trending_date` is recorded as midnight `00:00:00Z` for that UTC date while `publishedAt` includes exact hours/minutes later on that same day. Feature engineering enforces an end-of-day ceiling (`23:59:59Z`) for midnight-stamped observations so same-day snapshots never leak into future target posts.

### Channels Meeting Minimum Observed Video Thresholds
- `>= 2` observed videos: **3,604**
- `>= 3` observed videos: **3,151**
- `>= 5` observed videos: **2,592**
- `>= 10` observed videos: **1,821**

## 2. Phase C — Seven-Day Target Eligibility (`5.0 <= age_days <= 9.0`)
- **Total Candidate Videos**: 78,847
- **Eligible Videos (5–9 day observed snapshot)**: **8,043** (10.2%)
- **Excluded Videos (no 5–9 day observation)**: 70,804
- **Eligible Unique Creators**: **1,931**
- **Selected Target Observation Age (Days)**: min `5.0051`, p25 `5.4988`, median `5.7708`, mean `6.0348`, p75 `6.5625`, max `8.8957`

### Temporal Distribution of Eligible Videos (by Publication Year)
| Year | Eligible Videos |
|---|---:|
| 2020 | 1,064 |
| 2021 | 2,427 |
| 2022 | 2,492 |
| 2023 | 1,699 |
| 2024 | 361 |

## 3. Phase E — Chronological Split Summary
- **Train (`70%`)**: **5,630** posts (`<= 2022-10-24T09:10:13+00:00`)
- **Validation (`15%`)**: **1,206** posts (`<= 2023-06-24T12:32:59+00:00`)
- **Test (`15%`)**: **1,207** posts (strictly later publication timestamps)

## 4. Known Data Limitations
- **Trending Selection Bias**: Only videos that entered YouTube India's daily trending lists appear in this dataset.
- **No Duration Column**: `IN_youtube_trending_data.csv` has no video duration column; duration features are omitted from the model feature set.
- **Day-Only Observation Granularity**: `trending_date` is midnight-aligned (`00:00:00Z`), handled conservatively in causal feature filtering.
- **Zero Dislikes**: YouTube hid public dislike counts on `2021-12-13`; dislikes are excluded from modeling features.

## 5. Phase 0 Duplicate & Target Window Verification
- **Duplicate `(video_id, observed_at)` Comparison (3,166 pairs)**:
  - `highest_engagement` (sort by views, likes, comments ascending, keep last): 8,043 eligible targets, median 4,621,053 views, mean 9,402,325.8 views.
  - `highest_views` (sort by views ascending, keep last): 8,043 eligible targets, 0 differences vs. highest-engagement.
  - `last_csv_record` (keep latest row in file order): 8,043 eligible targets, 0 differences vs. highest-engagement (confirming duplicate pairs represent an earlier and later scrape pass on the same UTC date).
  - `first_csv_record` (keep earliest row in file order): 8,043 eligible targets, 132 targets differ (1.6%), median 4,616,707 views (-0.094%), mean 9,396,904.4 views (-0.058%).
  - **Final Policy**: Deterministic `last` snapshot per `(video_id, observed_at)` after sorting ascending by `(view_count, likes, comment_count)` (equivalent to keeping the later intra-day scrape pass).
- **Target Age Window Sensitivity (`near-seven-day observed views`)**:
  - `5.0–9.0 days` (selected primary cohort): **8,043** videos across **1,931** creators (Train 5,630 / Val 1,206 / Test 1,207).
  - `6.0–8.0 days`: **3,269** videos across **979** creators.
  - `6.5–7.5 days`: **2,300** videos across **780** creators.

# Data Sources, Acquisition & Licensing — SPEND IT RIGHT

## 1. Primary Dataset
- **Dataset**: YouTube Trending Video Dataset (India region)
- **URL**: https://www.kaggle.com/datasets/rsrishav/youtube-trending-video-dataset
- **Maintainer**: Rishav Sharma (`rsrishav`) on Kaggle
- **Files Used**:
  - `IN_youtube_trending_data.csv` (daily trending snapshot records for India)
  - `IN_category_id.json` (YouTube category ID to category title mapping for India)
- **Collection Mechanism**: Collected by the dataset author via the YouTube Data API (`mostPopular` / trending charts). SPEND IT RIGHT does **not** scrape YouTube and does **not** contact creators.

## 2. Historical Cohort Boundary Policy (Cutoff: `2024-04-15`)
Per the dataset's December 2026 update notes on Kaggle:
1. **Collection Gap**: Daily collection stopped after **15 April 2024** and resumed on **5 December 2026**. There are no records between `2024-04-16` and `2026-12-04`.
2. **Chart Definition Change (21 July 2025)**: YouTube retired its general "Trending Now" page; subsequent `mostPopular` API responses draw from Trending Music, Movies, and Gaming charts rather than the earlier general trending list.
3. **View-Count Definition Changes**: YouTube updated public view counting (Shorts starts/replays from `2025-03-31`; co-views from `2026-11-16`).
4. **Dislikes Privacy Change**: Public dislike counts became private on `2021-12-13`, so `dislikes` is `0` for all observations from that date forward.

**Policy Decision**: The primary historical cohort strictly includes records with observation/trending date `<= 2024-04-15` UTC inclusive. Records from December 2026 onward are excluded so incompatible chart regimes and view-count definitions are never silently mixed.

## 3. Acquisition Instructions (No Mandatory API Credentials)
The pipeline first checks whether `backend/data/raw/IN_youtube_trending_data.csv` and `backend/data/raw/IN_category_id.json` already exist locally.

If absent, you can obtain them without Kaggle API credentials using either option:

### Option A — Direct Public Download Script / `curl`
Kaggle's dataset download endpoint redirects publicly for this dataset without requiring API keys:
```bash
mkdir -p backend/data/raw
curl -fSL "https://www.kaggle.com/api/v1/datasets/download/rsrishav/youtube-trending-video-dataset?fileName=IN_category_id.json" \
  -o backend/data/raw/IN_category_id.json
curl -fSL "https://www.kaggle.com/api/v1/datasets/download/rsrishav/youtube-trending-video-dataset?fileName=IN_youtube_trending_data.csv" \
  -o backend/data/raw/IN_youtube_trending_data.csv
```

### Option B — Manual Browser Download from Kaggle
1. Visit https://www.kaggle.com/datasets/rsrishav/youtube-trending-video-dataset
2. Download `IN_youtube_trending_data.csv` and `IN_category_id.json`
3. Place both files in `backend/data/raw/`

Then run the reproducible Milestone 2 pipeline:
```bash
cd backend
uv run python -m ml.data_pipeline
```

## 4. Stated Licence & Reuse / Policy Uncertainties
- **Stated Kaggle Licence**: `CC0: Public Domain` (`https://creativecommons.org/publicdomain/zero/1.0/`).
- **Important Legal & Platform Caveats**:
  1. **Underlying YouTube Data & API Terms**: Although the Kaggle compilation carries a `CC0` marker, the underlying video metadata originates from the YouTube Data API and YouTube creator uploads. YouTube API Services Terms of Service and copyright ownership of titles, descriptions, and thumbnails remain governed by YouTube / Google policies and original rightsholders.
  2. **Selection Bias**: The dataset contains only videos that appeared in daily YouTube India trending snapshots (up to ~200 videos/day), not a random sample of all YouTube uploads.
  3. **Creator Anonymization**: To respect creator privacy and avoid targeting individuals in submitted materials, channel identifiers and channel names are mapped to anonymized IDs (`CR-001`, `CR-002`, ...) in all processed outputs. The source mapping is kept strictly internal in `backend/data/internal/` (git-ignored).
  4. **No Real Rate Cards**: Sponsorship prices remain explicitly **SIMULATED**; this dataset contains no commercial pricing data.

## 5. Historical Subscriber Baseline Feasibility (`tubecensus` & Wayback Machine)
- We investigated `blast-cu/tubecensus` (`v1.0.2`, MIT code license; Zenodo `18267682` / HuggingFace `ceggleston/tubecensus` `CC-BY-4.0`, `812.4 MiB` `cohorts.csv` covering `2007–2019` only and `7.73 GB` `snapshots/ids.rocksdb` index through `2023`) alongside direct Wayback Machine recovery across our `4,521` `UC...` channels (`2,072` active across cutoffs).
- After resolving `Content-Encoding: gzip` decompression and `ytInitialData` header parsing (`backend/ml/subscriber_recovery.py`), a stratified `N = 36` audit (`backend/artifacts/subscriber_recovery_audit.json`) recovered `34/36` (`94.4%`) pilot counts, but established that `41.7%–50.0%` of random active Indian channels lacked `<= 180d` captures in Nov 2023–Feb 2024 (vs. `16.7%` in mega/optimizer channels), `Spearman(subs, prev_all_median_views) = 0.6557` precludes top-view pre-filtering, and Archive.org enforces strict sequential rate limits (`[Errno 61]` at `max_workers=4`; `~5.5–8h` across `2,072` creators).
- Consequently, `subscriber_baseline_available` remains `false`; our backtest retains the explicitly labelled **`Top Historical Reach (Proxy)`** instead of forcing an archive-biased partial subscriber baseline or leaking post-cutoff counts. See [TUBECENSUS_RESEARCH.md](TUBECENSUS_RESEARCH.md).

## 6. Compact Production History Artifact (`creator_history_snapshots.csv.gz`)
- **Provenance**: Generated deterministically by `uv run python -m ml.data_pipeline` from the deduplicated `<= 2024-04-15` cohort (`248,111` rows, `78,847` unique videos, `4,521` anonymized `CR-xxx` creators), alongside `category_names.json` (`692 B`).
- **Size & Runtime Footprint**: `5.3 MB` gzip-compressed CSV on disk (1.3% of the `409 MB` raw Kaggle CSV); loads into memory in ~`115 ms` (`~220 MB` peak RSS, fitting comfortably inside Render Free's `512 MB` container).
- **Schema (11 Non-PII Columns)**: `video_id`, `creator_id`, `published_at`, `observed_at`, `category_id`, `view_count`, `likes`, `comment_count`, `title_len`, `tag_count`, `has_description`. Raw titles, descriptions, tags, thumbnails, channel IDs, and channel titles are completely omitted.
- **Point-in-Time Guarantee**: At forecast time `as_of_ts`, `compute_effective_observation_time(observed_at)` clamps midnight-stamped dates (`00:00:00Z`) to `23:59:59Z` and strictly excludes any snapshot with `effective_observed_at > as_of_ts`.

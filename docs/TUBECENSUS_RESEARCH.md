# Historical Subscriber Baseline Research (`tubecensus`) — SPEND IT RIGHT

## 1. Objective
The competition asks to compare our creator portfolio against a most-followed-creator portfolio under identical budgets and simulated INR prices. Because `IN_youtube_trending_data.csv` contains **no historical subscriber counts**, we evaluated [`blast-cu/tubecensus`](https://github.com/blast-cu/tubecensus) (`tubecensus==1.0.2`) to determine whether historical Wayback Machine channel snapshots could reconstruct timestamped subscriber counts for our **4,521** anonymized creators (`backend/data/internal/creator_id_mapping.json`) across our chronological backtest cutoffs (`2023-06-25` through `2024-02-05`).

## 2. Package Implementation & Storage Audit
Inspecting the published `tubecensus-1.0.2-py3-none-any.whl` package (`tubecensus/client.py`, `fetcher.py`, `parser.py`) and the accompanying HuggingFace dataset (`ceggleston/tubecensus`) established:
1. **Upfront Dataset Download (`16.44 GiB`)**: Calling `TubeCensus()` unconditionally invokes `huggingface_hub.snapshot_download(repo_id="ceggleston/tubecensus", repo_type="dataset")`, downloading `census/census_ids.txt` (`2,548.5 MiB`), `cache/cohorts.csv` (`868.2 MiB`), and RocksDB Wayback index shards (`ids.rocksdb`, `usernames.rocksdb`, `customs.rocksdb`, `handles.rocksdb`, `516+ MiB` per SST file).
2. **Temporal Index Boundary**: TubeCensus documentation states its pre-indexed census covers unique Wayback URLs **up to 2023**, preceding our late-2023 / early-2024 cutoffs (`2023-12-22`, `2024-02-05`).
3. **Channel Identifier Compatibility**: `4,521 / 4,521` internal records in `creator_id_mapping.json` carry valid `UC...` `source_channel_id` strings compatible with `youtube.com/channel/<id>` lookups (`ids.rocksdb`).
4. **Live Wayback HTML Dependency**: Even with the local RocksDB index, `TubeCensus.fetch()` still downloads archived HTML from `web.archive.org/web/<ts>/<url>` over HTTP and attempts regex/BeautifulSoup extraction (`parse_initial_data`, `parse_buttons`, etc.) for subscriber counts.

## 3. Licensing Separation
- **Software package (`tubecensus==1.0.2`)**: **MIT License** (Boulder Language and Social Technologies, 2026).
- **Pre-indexed dataset (`ceggleston/tubecensus`)**: **`CC-BY-4.0`**. Attribution is required for redistribution/adaptation; underlying archived HTML remains subject to Internet Archive availability and YouTube page structure.

## 4. Empirical Small-Sample Feasibility Probe (`N = 12` Creators)
Before downloading the `16.44 GiB` cache, we ran a small-sample probe against Wayback Machine CDX and archived HTML captures (`from=20220101&to=20240205`, strictly respecting pre-cutoff timestamps without backward interpolation) across 12 anonymized Indian creators (6 active optimizer candidates + 3 `Top Historical Reach (Proxy)` leaders + 3 general IDs):
- **CDX index hits (`2022-01` to `2024-02-05`)**: `9 / 12` had `>= 1` `200`-status capture.
- **Recent captures (`2023-01` to `2024-02-05`)**: `4 / 12` (`CR-2347` `2023-12-16`, `CR-1627` `2024-01-24`, `CR-669` `2023-03-31`, `CR-472` `2023-03-30`).
- **Rate limits & connection failures**: `3 / 12` CDX queries and `4 / 9` HTML snapshot requests failed with `TimeoutError` or `URLError [Errno 61] Connection refused` under mild concurrency (`max_workers=4`), and `2 / 3` sequential probes (`1.5s` pacing) also hit connection refusals.
- **Parsed historical subscriber counts**: **`0 / 12`** succeeded. Even when an archived 2023 capture downloaded completely (e.g., `CR-012` at `2023-12-07T19:49:13Z`, `96,674` bytes), the archived HTML contained no `ytInitialData` payload and `0` `subscriber` strings (`has_ytInitialData=False, sub_mentions=0`), returning `None` under `tubecensus.parser` rules.

## 5. Final Decision
- **Coverage is inadequate** for building a leak-free, reproducible historical subscriber panel across all backtest cutoffs without unreliable live Wayback scraping or unverified backward interpolation.
- **Preserved Policy**: Retain **`Top Historical Reach (Proxy)`** (ranked strictly by prior observed trending views on/before each cutoff), explicitly mark the subscriber-ranked baseline **incomplete (`subscriber_baseline_available = false`)**, and never claim the reach proxy is equivalent to a *Most Followed Creators* baseline.

# Technical Evaluation Dossier — SPEND IT RIGHT

This dossier documents the exact engineering choices, chronological validation results, train–serving parity remediation, and exploratory backtest findings behind **`catboost_strict_prepublication_v2`** and the deterministic INR optimizer. Negative results and incomplete baselines are reported without spin.

---

## 1. Why CatBoost Quantile Regression Was Selected
- **Native Tabular Missingness Handling**: Strict pre-publication features intentionally preserve cold-start and thin-history gaps (`prior_post_count = 0` has `18` `NaN` columns; `1` prior post has `4` `NaN` variance/cadence columns) rather than imputing synthetic averages. CatBoost handles missing numeric values natively inside split directions.
- **Native Categorical Support**: `target_category_name` and `hist_primary_category_id` are processed natively without fragile sparse one-hot encoding.
- **Uncertainty-Native Objectives**: Training three independent models (`Quantile:alpha=0.1`, `0.5`, `0.9`) directly estimates the conditional asymmetric distribution of `log1p(near-7d views)`, matching right-skewed creator view counts.
- **CPU Inference Footprint**: Tree inference runs on `0.1 vCPU` (Render Free) within `~315.89 MB` peak RSS, requiring no GPU.

---

## 2. Chronological Data Splits & Temporal Boundary
- **Primary Cohort (`<= 2024-04-15 UTC`)**: From `255,244` raw snapshots (`IN_youtube_trending_data.csv`), `3,967` rows from December 2026 onward were excluded due to a documented multi-year Kaggle hiatus (`2024-04` to `2026-12`) and structural YouTube chart/Shorts view definition shifts. Deduplicating `78` exact and `3,166` conflicting same-day snapshots (highest engagement retained) yields `248,111` clean snapshots (`78,847` unique videos across `4,521` anonymized channels `CR-001`..`CR-4521`).
- **Target Definition**: **Near-seven-day observed views**, defined as the actual observed trending snapshot closest to `day 7` within `[5.0, 9.0]` days post-publication (`8,043` eligible videos across `1,931` creators; median age `5.77` days). Unobserved 7-day views are never interpolated.
- **Strictly Ordered Chronological Splits (Zero Timestamp Overlap)**:
  - **Train**: `5,630` videos (`2020-08-03` to `2022-10-24 UTC`, including internal tail `15%` for early stopping).
  - **Validation**: `1,206` videos (`2022-10-24` to `2023-06-24 UTC`) — reserved strictly for Conformalized Quantile Regression (CQR) calibration.
  - **Held-Out Test**: `1,207` videos (`2023-06-24` to `2024-04-09 UTC`) — untouched until final evaluation.

---

## 3. Point-in-Time Leakage Prevention & Strict Feature Contract
- **Same-Day Midnight Clamping (`23:59:59 UTC`)**: `trending_date` in the raw CSV is date-only (`00:00:00 UTC`). `compute_effective_observation_time` shifts midnight timestamps to `23:59:59 UTC` so same-day snapshots can never leak into earlier-in-the-day forecasts.
- **`v1.0.0` -> `v2` Audit Remediation**: While legacy `v1.0.0` had zero view/like/comment leakage, an exhaustive audit revealed `19 / 37` features (`35.63%` of P50 importance, e.g., `text_svd_0..7` = `21.06%`, `pub_hour_utc` = `4.43%`) used target-post metadata unavailable before upload.
- **Strict 25-Feature Contract**: Removing all `19` post-publication target metadata fields from the legacy `37` left `18` valid causal features, to which `7` newly engineered pre-publication history features (historical category distribution and upload-cadence stats) were added (`18 + 7 = 25` strict pre-publication features). `catboost_strict_prepublication_v2` freezes this 25-feature contract exclusively, and production `QuantilePredictor` hard-blocks legacy `v1` artifacts (`ModelNotReadyError`).

---

## 4. Quantile Performance, Creator Recent Average Baseline & Calibration (`N = 1,207` Test)
| Model / Baseline | N | Coverage | MAE (Views) | Median AE | RMSLE | `R² (log1p)` | Spearman `ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CatBoost Strict `v2` (All Test)** | 1,207 | 100.00% | 4,796,962 | **1,523,895** | 0.7690 | 0.5590 | 0.7713 |
| **CatBoost Strict `v2` (Common Subset)** | 1,043 | 86.41% | 4,981,095 | **1,550,328** | 0.7398 | 0.5827 | 0.7878 |
| **Creator Recent 5-Post Average (5–9d)** | 1,043 | 86.41% | **4,933,612** | 1,638,276 | **0.7311** | **0.5926** | **0.7907** |

- **Does AI outperform a creator's own recent average? (Honest Finding)**:
  - **Methodology**: Arithmetic mean of the same creator's up to `5` most recent eligible historical posts whose `5.0–9.0` day target-window outcome was already observable on or before `target.published_at` (with conservative `23:59:59 UTC` clamping on date-only `observed_at` timestamps; zero future, unobservable, or cross-creator leakage; no global fill when unavailable).
  - **Population Coverage (`1,043 / 1,207` = `86.41%` across `359` of `474` test creators)**: `164` (`13.59%`) test posts have no observable 5–9d baseline prediction (`51` cold-start with `0` snapshots + `113` with prior trending snapshots lacking an observable 5–9d outcome at prediction cutoff).
  - **Interpretation**: On the shared `1,043`-post subset where 5–9d creator history is observable, the non-ML **Creator Recent Average** slightly outperforms `CatBoost Strict v2` on MAE, RMSLE, `R² (log1p)`, and Spearman `ρ` (unlike the earlier unwindowed day 0–4 snapshot median reference which suffered `RMSLE = 1.2885`). `CatBoost Strict v2` retains lower Median AE (`1.55M` vs `1.64M`), **100% coverage** across sparse/cold-start history (`1,207` rows), and CQR uncertainty intervals.

- **Validation CQR Calibration**: Using validation residuals (`N=1,206`, `q_hat_log = 0.2303`), empirical central 80% coverage improves from **`65.29%` (raw)** to **`81.44%` (calibrated)** (`0.00%` quantile crossing; mean width `14.91M`, median width `8.98M`). Log pinball losses: `P10=0.1146`, `P50=0.2927`, `P90=0.1482`.
- **Segment Caveats**: Coverage holds well on `5–6d` (`80.1%`, `N=755`) and `6–7d` (`86.6%`, `N=387`) but drops to **`66.1%`** on `7–9d` (`N=65`). Because temporal creator data is non-exchangeable, CQR coverage under future distribution shift is empirical rather than mathematically guaranteed.

---

## 5. Train–Serving Feature Parity & Compact Historical Artifact
- **Root Cause Found**: Offline training computed historical priors across all `248,111` deduplicated snapshots (`78,847` videos), whereas live serving and early backtests initially read only `post_training_data.csv` (`8,043` `5–9d`-eligible rows, omitting `96.76%` of clean trending records). Across cutoff evaluations (`N=233–256`), that caused a `2.17x–2.39x` historical view inflation and `19.7%–24.5%` median `P50` skew.
- **Compact Artifact Resolution**: Exported [creator_history_snapshots.csv.gz](../backend/data/processed/creator_history_snapshots.csv.gz) (`5.3 MB`, `248,111` anonymized non-PII rows) and [category_names.json](../backend/data/processed/category_names.json) (`692 B`), tracked via Git/Docker without shipping the `409 MB` raw CSV.
- **Measured Parity Result**: Across all **`1,207` test rows** and all four prior-post depth buckets (`0`, `1`, `2`, `>=3`), serving and offline pipelines now achieve **`0` NaN mismatches, `0.00e+00` feature difference, and `0.00e+00` CatBoost prediction delta**, expanding active cutoff pools from `233–256` to **`1,618–1,638` creators**.

---

## 6. Budget Constraints & Simulated INR Pricing
- **Simulated Pricing (`sim_cpm_inr_v1.0.0`, `is_simulated=true`)**: Deterministically prices creators from blended historical views (`0.65` recent + `0.35` long-term) using `₹25,000` base fee + `₹35` assumed CPM (`0.90x` limited-history multiplier if `<5` posts), rounded to `₹1,000` steps and clamped to `[₹30,000, ₹4,50,000]`. These are transparent demo assumptions, not Indian creator market rate cards.
- **Constrained Knapsack Allocator (`allocator.py`)**: Uses ceiling fee discretization + independent post-allocation budget integrity guard to guarantee `total_allocated_inr <= budget_inr`, zero duplicate creators, explicit tracking of `unallocated_inr`, and a full rejected-creator lookup beyond the top-30 API payload so Decision Copilot can explain any candidate.

---

## 7. Exploratory Rolling Backtest, Cohort Reversal & Controlled Experiments
Six strictly non-overlapping 45-day test windows (`2023-06-25` to `2024-03-21 UTC`, `repeated_observed_videos == 0`, `25`-day end buffer) compare identical pre-cutoff candidate pools (`min_prior_posts=3`, `lookback=180d`) against **`Top Historical Reach (Proxy)`**:

| Strategy / Stage (6 Disjoint Cutoffs · Strictly Exploratory) | `₹10L` Obs / Sel (Cov) | `₹10L` Real V/₹1K | `₹6L` Obs / Sel (Cov) | `₹6L` Real V/₹1K | Mean HHI (`₹10L`) |
|---|---:|---:|---:|---:|---:|
| **Production Knapsack (Balanced ROI)** | `11 / 107` (`10.3%`) | **25,390.2** (`-58.40%`) | `9 / 68` (`13.2%`) | **26,395.7** (`-45.70%`) | 0.096 |
| **Top Historical Reach (Proxy)** | `5 / 18` (`27.8%`) | 61,030.8 | `5 / 16` (`31.2%`) | 48,611.5 | 0.418 |
| *Reversal Stage 1: Old 5–9d Pool* | `8 / 33` (`24.2%`) | 86,802.2 (`+24.96%`) | `6 / 33` (`18.2%`) | 7,075.9 (`+68.06%`) | — |
| *Reversal Stage 2: Shared IDs, New Feats* | `21 / 67` (`31.3%`) | 59,733.5 | `13 / 55` (`23.6%`) | 35,847.9 | — |
| *Exp: Greedy Risk-Adjusted Value* | `10 / 21` (`47.6%`) | **97,974.2** (`+60.5%`) | `11 / 19` (`57.9%`) | **67,844.2** (`+39.6%`) | 0.392 |
| *Exp: Greedy Top P50 Reach* | `9 / 22` (`40.9%`) | 79,733.8 (`+30.6%`) | `9 / 17` (`52.9%`) | **61,532.2** (`+26.6%`) | 0.392 |
| *Exp: Uncertainty-Discounted Knapsack* | `19 / 74` (`25.7%`) | **56,199.2** | `13 / 58` (`22.4%`) | **49,212.8** | 0.173 |

### Why Cohort Correction Reversed the Backtest & Why It Remains Exploratory
1. **10x Lower Re-Trending Rate in Ephemeral Creators**: Expanding from `253.3` repeat `5–9d` creators/cutoff to `1,629.2` added `~1,375` creators/cutoff whose prior trending hits lasted `<5` days; their future 45-day `5–9d` charting rate is only **`2.5%–3.7%`** vs. **`26.6%–36.3%`** in regulars.
2. **Conditional Prediction vs. Base-Fee Arbitrage**: On `N=723` observed post-cutoff videos, CatBoost ranks realized views better than historical medians (`Spearman 0.7557` vs `0.6238`). However, `₹30–40K` candidates (`N=4,715`) price off `~250K` raw history (`med ROI_proxy = 50.0`) while `v2` predicts conditional `5–9d` upside (~`1.9M`), causing `Spearman(ROI_proxy, Observed_Bool) = -0.0529`. Observed-only conditional efficiency (`Cond Obs V/₹1K`) favors `Production Knapsack` (`207,763.0` vs `161,935.1` at `₹10L`), whereas unconditional `Real V/₹1K` treats unobserved creators as `0` trending views while keeping `100%` of their fees in the denominator.
3. **Why Production Allocator Was Not Silently Swapped**: All controlled variants above (`Greedy Risk-Adjusted`, `Greedy Top P50`, `Uncertainty-Discounted Knapsack`) remain strictly exploratory because outcomes reflect sparse trending-chart observations rather than total upload views. Under pricing sensitivity (`higher_cpm_uncapped_750k`, `midtier_cpm25_cap350k`), deltas swing from `-38.11%` to `+169.69%`. Changing production weights purely to exploit trending-chart censoring (without non-trending upload views or real rate cards) would overfit an incomplete proxy.

### Trend Scout Rolling-Origin Category Forecasting (`39` Origins · `+1w..+4w`)
- **Explicit Scope & Disjoint Cadence Breakdown**: Forecasts operate on `weekly_topic_data.csv` (`15` YouTube India Trending content categories, not open-ended semantic topics), using strictly **completed** 7-day buckets (`week_start_utc + 7d <= cutoff`) and Log1p EWMA (`alpha=0.25`, trajectory `alpha_fast/slow=0.35/0.12`). Across `39` rolling origins, `13` categories maintain sufficient cadence at all `39/39` origins, `1` category is mixed (`Category 29`: sufficient at `4/39` origins, sparse at `35/39` origins — explaining why `14` reached sufficient cadence at `>=1` origin and `2` were sparse at `>=1` origin), and `1` category is always sparse (`Pets & Animals`: sparse at `39/39` origins), totaling `13 + 1 + 1 = 15`. Sparse states force `insufficient_evidence` (`0.50` neutral `momentum_score`, exact `1.00x` multiplier).
- **Out-of-Time Results on Identical Common Population (`2023-06-20` to `2024-03-12 UTC`, `N = 2,047` all / `N = 2,015` sufficient / `N = 2,340` volume)**: Evaluated on the identical `2,047` non-NaN observations across all 4 methods (`+1w`: `512`, `+2w`: `511`, `+3w`: `512`, `+4w`: `512`), `Trend Scout EWMA` achieves `MAE = 358,321.1` (`RMSE = 836,713.4`, `sMAPE = 40.81%`, `MASE = 0.6119`), outperforming `Naive Last Week` (`MAE = 471,737.6`, `-24.04%`), `4-Week Moving Average` (`MAE = 407,348.2`, `-12.04%`), and `8-Week Moving Average` (`MAE = 409,399.8`, `MASE = 0.6534`) at every horizon (`+1w..+4w`). Over zero-filled `unique_videos` (`N = 2,340`), EWMA attains `MAE = 5.5` (`MASE = 0.9234`) vs. Naive `6.7` (`1.1189`) and 4w MA `6.0` (`1.0116`).
- **Uncalibrated Heuristic Interval Audit (`q80_log`)**: Measuring out-of-time coverage of the heuristic 1-step walk-forward `q80_log` bands across the same `2,047` multi-step forecasts yields **`73.62%`** overall (`1,507 / 2,047`), **`73.45%`** (`1,480 / 2,015`) on sufficient-cadence observations, and **`74.61%`** (`382 / 512`) at `+1w`. Because these bands are uncalibrated heuristics (not conformal-calibrated like CatBoost's `81.44%` CQR intervals), they are explicitly labeled `uncalibrated residual band`.

### Campaign Auditor Rule-Based Trust & Metadata Suitability (`N = 2,068` Active Cohort)
- **Actual Method & Missing Ground-Truth Disclosure**: Evaluates historical creators strictly pre-cutoff using category-peer log-ratio MAD Z-scores (`MIN_PEER_GROUP_SIZE = 15`, falling back transparently to the global cohort for tiny categories) across `hist_like_to_view_ratio`, `hist_comment_to_view_ratio`, `engagement_ratio_decoupling`, `creator_recent_view_shift`, `historical_view_variability`, and record count consistency. Content suitability classifies `strong_fit`, `potential_fit`, `weak_fit`, `conflict_with_explicit_constraints`, or `insufficient_information` using `primary_category`, `available_categories`, structural snapshot fields (`title_len`, `tag_count`, `has_description`), and `BriefParser` `excluded_topics` / `brand_constraints`. Neither component trains a supervised ML classifier (`used_trained_ml_classifier = false`, `ground_truth_labels_available = false`).
- **Descriptive Real-Cohort Output vs. Synthetic Robustness Tests**: Across `2,068` creators (`>= 1` prior post in 240d `<= 2024-04-15 UTC`), `1,752` (`84.7%`) show `no_significant_anomaly`, `170` (`8.22%`) trigger `review_recommended` (`100` view shifts, `39` like-ratio outliers, `32` extreme CV, `27` comment-ratio outliers, `26` decoupling), and `146` (`7.06%`) carry `insufficient_evidence`, with `5` creators using global peer fallback. Synthetic outlier injections (`CR-LIKE-SPIKE`, `CR-COMM-SPIKE`, `CR-DECOUPLE`, `CR-VIEW-SURGE`, `CR-EXTREME-CV`, `CR-INCONSISTENT`) are separated strictly into software robustness tests rather than claimed as real-world fraud detection accuracy.

### Three-Agent Arbitration & End-to-End Integration (`services/coordination.py`)
- **Production Precedence**: Both live `/api/campaign/plan` + `/api/campaign/revise` and controlled integration tests (`test_three_agent_coordination.py`, Scenarios `A–G`) execute the identical arbitration pipeline: `A: Hard Constraints` (`excluded_creator_ids`, `<1` prior post, `conflict_with_explicit_constraints` → `not_eligible`) > `B: Evidence & Audit Risk` (`insufficient_evidence`; `review_recommended` → `0.85x` audit & `0.85x` reliability moderation) > `C: CatBoost P10/P50/P90 Performance` (visible even for rejected/flagged creators) > `D: Bounded Trend Scout [0.85x, 1.15x]`. Scenarios `A–G` are controlled synthetic software tests verifying disagreement handling rather than empirical market evaluation.
- **Bounded Causal Impact**: Trend Scout feeds `trend_multiplier` $\in [0.85, 1.15]$ cleanly into `score_creator_candidate` (zero CatBoost `v2` overlap); counterfactual flips alter knapsack selection when views/fees match while unable to rescue `ineligible` creators. In the 6-cutoff backtest above, replacing the heuristic with EWMA shifted 1 slot per budget (`107 -> 106` at `₹10L`, `76 -> 77` at `₹6L`) without altering exploratory conclusions.

---

## 8. Unresolved Competition Baseline Gaps
- **LLM Baseline (`llm_baseline_v2.1.0_strict_prepub`, `N=1,207` complete test scope)**: Status remains `pending_credentials` (missing `LLM_PROVIDER`, `LLM_MODEL`, and `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`; zero local runtime installed; zero scores fabricated). The deterministic runner (`backend/ml/llm_baseline.py`) excludes raw `video_id` and target metadata, passes only anonymized `creator_id` and the identical 25 strict pre-publication features, logs SHA-256 `prompt_hash` (`ea86837fcd015a62...`) + `input_hash`, validates finite non-negative JSON (`{"predicted_views", "reason"}`), retries rate limits/HTTP failures cleanly, and persists resumable cached predictions. Reference metrics across the full split: CatBoost Strict `v2` (`N=1,207`, `100%`) `MAE = 4,796,962` / `RMSLE = 0.7690` / `Spearman = 0.7713`; Creator Recent 5-Post Average (`N=1,043`, `86.41%`) `MAE = 4,933,612` / `RMSLE = 0.7311` / `Spearman = 0.7907`.
- **Historical Subscriber Baseline vs. Reach Proxy**: Trending CSVs contain no subscriber/follower counts (`0` columns across raw and processed tables) and TubeCensus pre-parsed `cohorts.csv` (`812.4 MiB`) covers `2007–2019` only. A gzip-corrected stratified `N=36` Wayback Machine audit (`subscriber_recovery_audit.json`) resolved the earlier `0/12` decoding/rate-limit failure and extracted `34/36` (`94.4%`) verified point-in-time subscriber counts, but demonstrated why a full-universe `2,072`-creator baseline remains biased/blocked: `41.7%–50.0%` of random active Indian channels lacked `<=180d` snapshots in Nov 2023–Feb 2024 (vs. `16.7%` in mega/optimizer channels), `Spearman(subs, prev_all_median_views) = 0.6557` precludes top-view pre-filtering, and Archive.org triggers `[Errno 61]` on concurrent scrapes (`~5.5–8h` sequentially). Consequently, `subscriber_baseline_available` remains `false`; our rolling portfolio backtest preserves **`Top Historical Reach (Proxy)`** (ranked strictly by `prev_all_median_views <= t_cut` under identical simulated INR prices, `50%` single-creator cap, and `budget_inr`) and explicitly discloses that view reach is not equivalent to follower count and results are strictly exploratory.

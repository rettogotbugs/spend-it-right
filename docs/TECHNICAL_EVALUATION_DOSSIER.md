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

## 4. Quantile Performance & Conformal Calibration (`N = 1,207` Test)
| Model / Baseline | N | MAE (Views) | Median AE | RMSLE | `R² (log1p)` | Spearman `ρ` |
|---|---:|---:|---:|---:|---:|---:|
| **CatBoost Strict `v2` (All Test)** | 1,207 | 4,796,962 | 1,523,895 | **0.7690** | **0.5590** | **0.7713** |
| **CatBoost Strict `v2` (History Subset)** | 1,156 | 4,733,184 | 1,474,130 | **0.7510** | **0.5812** | **0.7875** |
| Baseline A: Creator Recent 5-Post Med | 1,156 | 5,321,512 | 1,707,836 | 1.2885 | -0.2329 | 0.6465 |
| Baseline A2: Creator All-Prior Median | 1,156 | 5,799,934 | 1,677,685 | 1.2212 | -0.1075 | 0.6288 |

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
| **Production Knapsack (Balanced ROI)** | `14 / 107` (`13.1%`) | **31,282.6** (`-48.74%`) | `7 / 76` (`9.2%`) | **24,379.2** (`-49.85%`) | 0.096 |
| **Top Historical Reach (Proxy)** | `5 / 18` (`27.8%`) | 61,030.8 | `5 / 16` (`31.2%`) | 48,611.5 | 0.418 |
| *Reversal Stage 1: Old 5–9d Pool* | `8 / 33` (`24.2%`) | 87,006.0 (`+24.96%`) | `5 / 31` (`16.1%`) | 6,414.5 (`+68.06%`) | — |
| *Reversal Stage 2: Shared IDs, New Feats* | `19 / 75` (`25.3%`) | 47,642.3 | `13 / 59` (`22.0%`) | 35,792.5 | — |
| *Exp: Greedy Risk-Adjusted Value* | `11 / 23` (`47.8%`) | **86,664.5** (`+42.0%`) | `9 / 18` (`50.0%`) | **53,274.9** (`+9.6%`) | 0.374 |
| *Exp: Greedy Top P50 Reach* | `9 / 22` (`40.9%`) | 79,733.8 (`+30.6%`) | `9 / 17` (`52.9%`) | **61,532.2** (`+26.6%`) | 0.392 |
| *Exp: Uncertainty-Discounted Knapsack* | `19 / 74` (`25.7%`) | **56,199.2** | `13 / 58` (`22.4%`) | **49,212.8** | 0.173 |

### Why Cohort Correction Reversed the Backtest & Why It Remains Exploratory
1. **10x Lower Re-Trending Rate in Ephemeral Creators**: Expanding from `253.3` repeat `5–9d` creators/cutoff to `1,629.2` added `~1,375` creators/cutoff whose prior trending hits lasted `<5` days; their future 45-day `5–9d` charting rate is only **`2.5%–3.7%`** vs. **`26.6%–36.3%`** in regulars.
2. **Conditional Prediction vs. Base-Fee Arbitrage**: On `N=723` observed post-cutoff videos, CatBoost ranks realized views better than historical medians (`Spearman 0.7557` vs `0.6238`). However, `₹30–40K` candidates (`N=4,715`) price off `~250K` raw history (`med ROI_proxy = 50.0`) while `v2` predicts conditional `5–9d` upside (~`1.9M`), causing `Spearman(ROI_proxy, Observed_Bool) = -0.0529`. Observed-only conditional efficiency (`Cond Obs V/₹1K`) favors `Production Knapsack` (`218,723.2` vs `161,935.1` at `₹10L`), whereas unconditional `Real V/₹1K` treats unobserved creators as `0` trending views while keeping `100%` of their fees in the denominator.
3. **Why Production Allocator Was Not Silently Swapped**: All controlled variants above (`Greedy Risk-Adjusted`, `Greedy Top P50`, `Uncertainty-Discounted Knapsack`) remain strictly exploratory because outcomes reflect sparse trending-chart observations rather than total upload views. Under pricing sensitivity (`higher_cpm_uncapped_750k`, `midtier_cpm25_cap350k`), deltas swing from `-43.86%` to `+189.76%`. Changing production weights purely to exploit trending-chart censoring (without non-trending upload views or real rate cards) would overfit an incomplete proxy.

---

## 8. Unresolved Competition Baseline Gaps
- **LLM Baseline (`llm_baseline_v2.0.0_strict_prepub`)**: Status remains `pending_credentials` (no local runtime or API key provisioned; zero scores fabricated). On the frozen `N=200` strict subset, CatBoost scores `RMSLE = 0.7406` (`ρ = 0.7631`) vs. Recent-5 (`N=190`) `RMSLE = 1.4127` (`ρ = 0.6012`).
- **Historical Subscriber Baseline**: Trending CSVs contain no subscriber counts. An empirical probe of `blast-cu/tubecensus` (`v1.0.2`, `16.44 GiB` Wayback dataset) yielded `0 / 12` extractable historical subscriber counts from archived HTML, keeping `subscriber_baseline_available = false` and `Top Historical Reach (Proxy)` intact.

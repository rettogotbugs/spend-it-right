# SPEND IT RIGHT: Evidence-Backed Creator Campaign Planning & Budget Optimization
**Technical Submission Report (5 Pages)**

---

## Page 1: Problem, Solution, and AI-Native Product Experience

### 1.1 Business Problem
Brand managers planning creator campaigns routinely allocate `₹5–₹25 lakh` using surface-level follower counts, spreadsheets, or unverified LLM estimates. This fails in three ways: creator views fluctuate sharply post-to-post, mega-reach picks consume budgets with low diversification, and mid-campaign revisions ("cut budget to ₹6 lakh" or "exclude a creator") force slow manual rework.

### 1.2 Solution: SPEND IT RIGHT
**SPEND IT RIGHT** translates natural-language briefs into evidence-backed creator spending plans in Indian Rupees (`INR`). LLMs/parsers extract constraints only—never inventing views, prices, confidence intervals, or allocations. All numbers trace strictly to observed historical data, frozen CatBoost quantile models, deterministic forecasting/audit rules, simulated CPM assumptions, or constrained integer optimization.

### 1.3 AI-Native Web Application (4 Integrated Views)
1. **Campaign Planner**: Natural-language brief input + editable `INR` budget (`POST /api/campaign/plan`) and backend cold-start wake recovery (`90s` timeout, no blind POST retries).
2. **Campaign Workspace & Decision Copilot**: KPI summaries, `Recharts` budget share view, per-creator `P10 / P50 / P90` intervals, all three specialist agent cards, a **Creator Evidence Dossier** (showing quantile range, simulated fee breakdown, Trend Scout `+4w` category trajectory, Campaign Auditor trust/suitability signals, and **Three-Agent Arbitration** resolution), full rejected-creator visibility, and **Decision Copilot** (`POST /api/campaign/revise`).
3. **Model Evidence**: Live telemetry (`GET /api/model/report`) comparing `catboost_strict_prepublication_v2` against Creator Recent 5-Post Average, Pending LLM Baseline, Trend Scout rolling-origin evaluation, Campaign Auditor real-cohort descriptive stats, CQR coverage, and causal feature importance.
4. **Portfolio Backtest**: 6 disjoint non-overlapping 45-day cutoffs (`₹10L` and `₹6L`) under **`Top Historical Reach (Proxy)`** with explicit observation-coverage caveats.

---

## Page 2: Public Data Sources, Limitations, Anonymization, and Temporal Feature Audit

### 2.1 Primary Dataset & Regime Integrity
- **Source**: Kaggle *YouTube Trending Video Dataset — India* (`IN_youtube_trending_data.csv`, `IN_category_id.json`, Kaggle `CC0: Public Domain`; underlying metadata subject to YouTube API Terms and creator rights). Zero scraping is performed.
- **Temporal Boundary (`<= 2024-04-15`)**: Excludes `3,967` records from Dec 2026 onward due to a multi-year collection gap and chart/Shorts metric changes, retaining `248,111` clean deduplicated snapshots (`78,847` unique videos, `4,521` channels).
- **Target Definition**: **Near-seven-day observed views** — real trending snapshot closest to `day 7` within `[5.0, 9.0]` days (`8,043` eligible videos across `1,931` creators; median age `5.77` days; missing targets never interpolated).

### 2.2 Anonymization & Historical Subscriber Research
- **Anonymization**: Raw `channelId`/`channelTitle` are stripped and mapped internally (`CR-001`..`CR-4521`) inside a git-ignored directory.
- **Missing Full-Universe Subscribers (`subscriber_recovery_audit.json`)**: After fixing gzip decompression (`CR-012` `2023-12-07` -> `13.9M` subs) and sequential rate pacing, a stratified `N=36` Wayback audit recovered `34/36` (`94.4%`) pilot snapshots, but revealed `41.7%–50.0%` `>180d` staleness in late-2023/Feb-2024 random active channels (vs. `16.7%` in mega-channels), `Spearman(subs, views)=0.6557` precluding top-view filtering, zero `2022–2024` data in TubeCensus `cohorts.csv`, and Archive.org `[Errno 61]` burst blocks (`subscriber_baseline_available = false`; **`Top Historical Reach (Proxy)`** retained).

### 2.3 Strict Pre-Publication Audit (`v1.0.0` vs. `v2`) & Train–Serving Parity
- **20 Target-Metadata Removals**: Auditing `v1.0.0` (`37` features) removed `20` post-publication/target fields (`36.68%` P50 importance: target `text_svd_0..7`, `pub_hour_utc`, `title_*`, `tag_count`, `category_id`, and category-match fields). `catboost_strict_prepublication_v2` uses **25 strictly pre-publication causal features** with `23:59:59 UTC` midnight observation clamping and native `NaN` preservation; legacy `v1` is blocked in production (`enforce_strict_prepublication=True`).
- **Compact Production History (`creator_history_snapshots.csv.gz`, `5.3 MB`)**: Both offline training and live/backtest inference invoke `compute_creator_features_from_prior_snapshots`, achieving **`0.0` numerical diff and `0` `NaN` mismatches** across all `1,207` test rows without shipping the `409 MB` raw CSV.

---

## Page 3: Three Specialist Agents, Coordination Precedence, and Constrained Optimization

### 3.1 Specialist Agents (Strictly Pre-Cutoff & Zero Fake Classifiers)
1. **Trend Scout (`trend_scout.py`, `ml/trend_forecasting.py`)**: Forecasts `+1w..+4w` trajectories across `15` YouTube India Trending content categories (not semantic topics) using **Causal Log1p EWMA** (`alpha=0.25`, `alpha_fast/slow=0.35/0.12`) over completed 7-day weeks (`week_start_utc + 7d <= cutoff`). Sparse categories get `insufficient_evidence` (`0.50` → exact `1.00x`).
2. **Influencer Intel (`influencer_intel.py`)**: Rejects `<1` prior post cold starts and runs frozen `catboost_strict_prepublication_v2` (`P10`, `P50`, `P90`, CatBoost `1.2.10`, Train `5,630` / Val `1,206` / Test `1,207` split chronologically). Predictions stay visible even when other agents disagree.
3. **Campaign Auditor (`campaign_auditor.py`, `ml/creator_audit.py`)**: Runs rule-based peer-group log-ratio MAD Z-scores (`MIN_PEER_GROUP_SIZE = 15`, global cohort fallback), creator-relative 5-post vs all-history view shifts (`>=3.0x` / `<=0.30x`), engagement decoupling, dispersion/skew, and invariant checks—issuing **non-accusatory review warnings** (`used_trained_ml_classifier = false`, `ground_truth_labels_available = false`). Classifies suitability (`strong_fit`, `potential_fit`, `weak_fit`, `conflict_with_explicit_constraints`, `insufficient_information`) from categories, structural counts (`title_len`, `tag_count`, `has_description`), and `BriefParser` constraints (`excluded_topics`, `brand_constraints`), explicitly disclosing omitted title/tag text and video audio/visuals.

### 3.2 Three-Agent Coordination & Deterministic Knapsack Optimization
Production arbitration (`services/coordination.py`) enforces one precedence hierarchy (**`A → B → C → D`**): **A. Hard Constraints** (manager exclusions, `<1` post, excluded topics → `not_eligible`, `0.0x`) > **B. Evidence Quality & Audit Risk** (`<2` posts → `insufficient_evidence`; outliers → `recommended_with_review`, `0.85x` audit & `0.85x` reliability moderation) > **C. CatBoost P10/P50/P90 Performance** (risk-adjusted views per simulated INR under deterministic CPM `sim_cpm_inr_v1.0.0`, `[₹30,000, ₹4,50,000]`) > **D. Trend Scout** (`[0.85x, 1.15x]`). Discrete ceiling knapsack (`₹1,000` units + post-allocation integrity check) enforces that allocated spend never exceeds `budget_inr`. Controlled end-to-end orchestration Scenarios `A–G` validate all disagreement and revision pathways.

---

## Page 4: Chronological Evaluation, Baselines, Calibration, and Exploratory Backtest

### 4.1 Model & Baseline Comparisons (`N = 1,207` Complete Test Split)
| Model / Baseline | Coverage (`N`) | MAE (Views) | Median AE | RMSLE | `R² (log1p)` | Spearman `ρ` |
|---|---:|---:|---:|---:|---:|---:|
| **CatBoost Strict `v2` (All Test)** | `1,207` (`100%`) | `4,796,962` | `1,523,895` | `0.7690` | `0.5590` | `0.7713` |
| **CatBoost Strict `v2` (Common Subset)** | `1,043` (`86.41%`) | `4,981,095` | `1,550,328` | `0.7398` | `0.5827` | `0.7878` |
| **Baseline A: Creator Recent 5-Post Avg (5–9d)** | `1,043` (`86.41%`) | **`4,933,612`** | `1,638,276` | **`0.7311`** | **`0.5926`** | **`0.7907`** |
- **Honest Baseline Finding**: Over the `1,043` shared test posts with observable prior `5–9d` outcomes (`164` unavailable: `51` cold start, `113` lacking observable prior `5–9d` outcomes at forecast time), **Creator Recent Average** slightly outperforms CatBoost on MAE, RMSLE, `R² (log)`, and Spearman `ρ`, while CatBoost delivers `100%` test coverage, lower Median AE, and CQR intervals.
- **LLM Baseline (`llm_baseline_v2.1.0_strict_prepub`, `N = 1,207` scope)**: Status is **`pending_credentials`** (deterministic zero-shot runner, `temperature=0.0`, SHA-256 prompt/input cache, no API keys provisioned; zero metrics fabricated).

### 4.2 Prediction Interval Calibration, Trend Forecasting & Auditor Descriptive Stats
- **CatBoost CQR Coverage (`N = 1,207`)**: Validation `q_hat_log = 0.2303` raises test 80% coverage from `65.29%` (raw) to **`81.44%`** (mean width `1,49,11,348`; crossing rate `0.00%`).
- **Trend Scout Rolling-Origin (`39` origins `2023-06-20..2024-03-12 UTC`, `+1w..+4w`, identical `N = 2,047` all / `N = 2,015` sufficient across all 4 methods)**: `15` categories (`13` always sufficient + `1` mixed `Category 29` [`4/39` sufficient, `35/39` sparse] + `1` always sparse `Pets & Animals`). `Trend Scout EWMA` achieves `MAE = 358,321.1` (`RMSE = 836,713.4`, `sMAPE = 40.81%`, `MASE = 0.6119`), beating `Naive` (`471,737.6`, **`-24.04%`**), `4w MA` (`407,348.2`, **`-12.04%`**), and `8w MA` (`409,399.8`) at every horizon. Uncalibrated walk-forward `q80_log` heuristic bands measure **`73.62%`** empirical coverage (`1,507 / 2,047`; `74.61%` at `+1w`), explicitly labeled uncalibrated.
- **Campaign Auditor Real Cohort (`N = 2,068`, `>= 1` post `<= 2024-04-15`)**: `84.72%` (`1,752`) clear, **`8.22%`** (`170`) `review_recommended` (`100` view shifts, `39` like outliers, `32` extreme CV, `27` comment outliers, `26` decoupling), **`7.06%`** (`146`) `insufficient_evidence`, `5` global peer fallbacks; zero fraud/safety ground-truth labels exist.

### 4.3 Exploratory 6-Window Portfolio Backtest (`repeated_observed_videos == 0`)
- **`₹10,00,000` (`6` Disjoint Windows)**: Production Knapsack selects `107` slots (`11/107 = 10.3%` observed, `₹59,98,000` simulated spend) yielding **`25,390.2`** realized views/`₹1K` vs. **`Top Historical Reach (Proxy)`** `5/18 = 27.8%` (`61,030.8` V/`₹1K`; **`-58.40%`** delta).
- **`₹6,00,000` (`6` Disjoint Windows)**: Production Knapsack selects `68` slots (`9/68 = 13.2%` observed, `₹35,92,000` spend) yielding **`26,395.7`** V/`₹1K` vs. Proxy `5/16 = 31.2%` (`48,611.5` V/`₹1K`; **`-45.70%`** delta).
- **Sensitivity & Root Cause**: Trending-only observation censoring (`2.5%–3.7%` 45d re-trending in ephemeral candidates vs. `26.6%–36.3%` in regulars) plus base-CPM pricing swings results (`-38.11%` to `+169.69%` across CPM configs; exploratory `Greedy Risk-Adjusted Value` achieves `+60.5%` / `+39.6%` on the same pool). Results are strictly exploratory; production weights remain unchanged.

---

## Page 5: Verification, Reproducibility, Deployment Readiness, and Limitations

### 5.1 Verification & End-to-End Behaviour
- **Automated Tests (Post-Final-Edit)**: `cd backend && .venv/bin/ruff check . && .venv/bin/pytest -q` → **All checks passed, `94` pytest tests passing** (including Recent Average, LLM leakage/retry, Proxy Backtest, Trend Scout causality/horizons, Campaign Auditor MAD/suitability, Historical Subscriber Recovery / gzip / staleness guards, and Three-Agent Coordination Scenarios `A–G` + live FastAPI orchestration); `cd apps/web && ./node_modules/.bin/tsc -b && ./node_modules/.bin/vite build && ./node_modules/.bin/vitest run` → **TypeScript & Vite production build clean, `9` Vitest tests passing**; `0` leaked secrets, zero `UC...` channel IDs, `REPRO_MATCH=True`.
- **Verified Local E2E Flow**: `"Skincare launch"` (`₹10,00,000` budget) allocates `₹10,00,000` across `30` creators (`7.27 Cr` predicted median views; top pick `CR-2669` at `₹48,000`, `recommended_with_review`); Decision Copilot cut `"Reduce the budget to ₹6 lakh."` yields `₹6,00,000` across `18` creators (`4.98 Cr` views); excluding `CR-2669` deterministically swaps `3` slots (`CR-2658, CR-2768, CR-1839`) within `₹6,00,000`.

### 5.2 Reproducibility Commands
1. `cd backend && uv sync --python 3.12 --extra dev && uv run python -m ml.data_pipeline`
2. `uv run python -m scripts.train_model && uv run python -m scripts.evaluate_model && uv run python -m scripts.run_backtest`
3. `uv run ruff check . && uv run pytest -v` and `cd ../apps/web && npm run build && npx vitest run`

### 5.3 Explicit Remaining Gaps & Competition Release Status
- **Credentials & Subscribers**: LLM baseline (`N=1,207`) remains `pending_credentials`; verified full-universe `2,072`-creator historical follower panels remain unavailable (`subscriber_recovery_audit.json`: `34/36` gzip-corrected Wayback parses succeeded, but `41.7%–50.0%` `>180d` staleness bias in random active Indian creators, `Spearman=0.6557`, and Archive.org `[Errno 61]` rate limits block unbiased full-universe recovery, so `Top Historical Reach (Proxy)` is retained).
- **Unmeasured Ground Truth & Missing Raw Content**: Dataset lacks fake-engagement/brand-safety labels, non-trending uploads, real creator rate cards (`is_simulated=true`), and raw video audio/visuals.
- **Release Packaging**: Final release `commit 2bdcfdd` is pushed to GitHub `main` and verified against live Render (`https://spend-it-right-api.onrender.com`) and Vercel (`https://spend-it-right-six.vercel.app`) endpoints; Unveo has generated the demo video scenes (`unveo-out/`) from `DEMO_TWO_MINUTE_SCRIPT.md`, which are currently undergoing final review.

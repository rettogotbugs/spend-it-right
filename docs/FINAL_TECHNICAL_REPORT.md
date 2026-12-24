# SPEND IT RIGHT: Evidence-Backed Creator Campaign Planning & Budget Optimization
**Technical Submission Report (5 Pages)**

---

## Page 1: Problem, Solution, and AI-Native Product Experience

### 1.1 Business Problem
Brand managers planning creator campaigns routinely allocate `₹5–₹25 lakh` based on surface-level follower counts, generic spreadsheets, or unverified LLM guesses. This fails in three ways: raw view counts fluctuate by orders of magnitude even within the same creator, selecting solely top-reach accounts starves budget diversity, and natural-language goal changes ("cut budget to ₹6 lakh" or "exclude a creator") normally force slow manual replanning.

### 1.2 Solution: SPEND IT RIGHT
**SPEND IT RIGHT** converts an ordinary-language campaign brief into an evidence-backed, budget-constrained creator allocation plan in Indian Rupees (`INR`). Rather than letting an LLM hallucinate view forecasts, creator fees, or allocations, the platform cleanly separates semantic understanding (LLM/deterministic brief parser) from calibrated statistical inference (CatBoost quantile models) and deterministic constrained optimization. Every figure shown to the manager traces directly to historical observations, trained model artifacts, or explicitly labelled simulation assumptions.

### 1.3 AI-Native Product Experience
The React + TypeScript + FastAPI web application exposes four tightly integrated views:
1. **Campaign Planner**: Free-text campaign brief input (plus curated India launch presets such as college-student sunscreen) with editable `INR` budget control (`POST /api/campaign/plan`).
2. **Campaign Workspace & Decision Copilot**: Displays financial allocation breakdown, budget share visualizations (`Recharts`), per-creator calibrated `P10 / P50 / P90` prediction intervals, all three specialist agent reports, an interactive **Creator Evidence Dossier** drawer (showing selection rationale, historical baseline, causality drivers, and limitations), and a natural-language **Decision Copilot** (`POST /api/campaign/revise`) supporting budget cuts, creator exclusions, Q&A ("Why select CR-2669?"), and before-and-after portfolio diffs.
3. **Model Evidence**: Presents live evaluation telemetry (`GET /api/model/report`), including CatBoost `v2` vs. recent-performance and pending LLM baselines, CQR calibration coverage, feature importance, and dataset caveats.
4. **Portfolio Backtest**: Reports chronological non-overlapping backtest comparisons (`₹10L` and `₹6L`) alongside explicit trending-cohort observation coverage warnings.

---

## Page 2: Public Data Sources, Limitations, Anonymization, and Temporal Feature Availability

### 2.1 Primary Dataset & Regime Integrity
- **Source**: Public Kaggle *YouTube Trending Video Dataset — India* (`IN_youtube_trending_data.csv`, `IN_category_id.json`, stated Kaggle license `CC0: Public Domain`; underlying metadata subject to YouTube Data API Terms of Service and creator rights). Zero YouTube scraping is performed.
- **Temporal Boundary (`<= 2024-04-15`)**: From `255,244` raw snapshots (`2020-08-12` to `2026-12-24`), we exclude `3,967` records from December 2026 onward because Kaggle documents an April 2024–December 2026 collection gap alongside structural changes in YouTube chart definitions (July 2025) and view counting (Shorts replay/co-view rules).
- **Cohort & Deduplication**: Filtering to `<= 2024-04-15` yields `251,277` rows. Resolving `78` exact duplicates and `3,166` conflicting same-day snapshots (retaining highest observed engagement deterministically) produces `248,111` clean snapshots spanning `78,847` unique videos across `4,521` unique channels.
- **Target Definition**: **Near-seven-day observed views**, defined as the real snapshot closest to `day 7` within `[5.0, 9.0]` days post-publication (`8,043` eligible videos across `1,931` creators; median age `5.77` days). Missing 7-day views are never interpolated or fabricated.

### 2.2 Anonymization & Historical Subscriber Audit
- **Strict Creator Privacy**: Source `channelId` and `channelTitle` are stripped from all public artifacts and replaced with anonymized IDs (`CR-001` … `CR-4521`). The mapping stays inside a git-ignored internal file.
- **Missing Subscribers (`tubecensus` Probe)**: Because trending snapshots omit historical subscriber counts, we audited `blast-cu/tubecensus` (`v1.0.2`, MIT code; HuggingFace `ceggleston/tubecensus` `CC-BY-4.0`, `16.44 GiB` cache covering URLs only through `2023`). In a 12-creator empirical Wayback Machine probe (`2022-01` to `2024-02-05`), `9/12` had CDX captures (`4/12` in `2023+`), repeated Archive.org timeouts/refusals occurred, and **`0/12`** yielded parseable subscriber counts from archived HTML. Consequently, historical subscriber coverage is marked incomplete (`subscriber_baseline_available = false`).

### 2.3 Exhaustive Temporal Feature Availability Audit (`v1.0.0` vs. `v2`)
- **Audit Discovery**: While `v1.0.0` had zero view/like/comment leakage, `19 / 37` features (`35.63%` of P50 importance, e.g. `text_svd_0..7` = `21.06%`, `pub_hour_utc` = `4.43%`, target `title_*`, `tag_count`, `category_id`) came from target-post metadata unavailable before content creation and stubbed at planning time.
- **Strict Pre-Publication Policy (`v2`)**: Excluded all 19 target-post fields and trained `catboost_strict_prepublication_v2` exclusively on **25 strictly pre-publication causal features** (prior `<= t` trending medians/means/CV, engagement ratios, historical modal category, and historical posting-hour/cadence distributions; missingness preserved as `NaN`).

---

## Page 3: Specialist Agents, Strict CatBoost Architecture, and Optimization

### 3.1 Three Influential Specialist Agents
All three agents operate on real processed inputs and directly alter scoring and eligibility:
1. **Trend Scout** (`trend_scout.py`): Evaluates category momentum from `weekly_topic_data.csv` strictly **as of the campaign cutoff date** (`<= t_cut`, preventing future leak), producing bounded trend multipliers `[0.85, 1.15]`.
2. **Influencer Intel** (`influencer_intel.py`): Rejects cold-start candidates (`< 1` prior post) and invokes trained `catboost_strict_prepublication_v2` quantile regressors (`P10`, `P50`, `P90`) with CQR calibration, producing factual driver evidence and spread warnings.
3. **Campaign Auditor** (`campaign_auditor.py`): Inspects historical engagement ratios, statistical variance, cold-start/thin-history risk (`< 3` posts), and brief alignment (hard exclusions vs. statistical anomalies requiring review without accusing creators of fraud), returning bounded reliability multipliers `[0.65, 1.10]`.

### 3.2 Strict CatBoost Training (`catboost_strict_prepublication_v2`)
- **Chronological Splits (Zero Overlap)**: Train `5,630` (`2020-08-03` to `2022-10-24`) · Validation `1,206` (`2022-10-24` to `2023-06-24`) · Held-Out Test `1,207` (`2023-06-24` to `2024-04-09`). Early stopping uses only the final 15% inside Train (`iterations=250`, `depth=6`, `lr=0.04`, `l2=6.0`, `seed=42`, CatBoost `1.2.10`).
- **Models & Safeguard**: Three independent `Quantile` CatBoost regressors (`alpha = 0.1, 0.5, 0.9`) predicting `log1p(target_views_7d)` inverted via `max(0, expm1(.))`. Top features are strictly causal: `prev_5_mean_views` (`21.86%`), `prev_5_std_views` (`9.88%`), `days_since_last_prior_post` (`6.41%`), `prev_all_median_views` (`6.28%`), `prior_posts_30d` (`4.73%`). Production `QuantilePredictor` blocks legacy `v1` artifacts (`enforce_strict_prepublication=True`).

### 3.3 Simulated INR Pricing & Deterministic Knapsack Allocator
- **Simulated Pricing (`sim_cpm_inr_v1.0.0`, `is_simulated=true`)**: Deterministically computed from blended prior historical views (`0.65` recent + `0.35` long-term) using `₹25,000` base + `₹35` assumed CPM, bounded to `[₹30,000, ₹4,50,000]` in `₹1,000` steps. **These are demo assumptions, never real creator rate cards.**
- **Optimization Objective**: Dynamic-programming integer knapsack (`₹1,000` units) maximizing risk-adjusted value (`[P50 - risk_aversion * (P50 - P10)] * fit * trend * reliability`) subject to budget cap, zero duplicate creators, and optional exclusions/diversity constraints. Unused budget is explicitly reported; summed creator bounds are labeled illustrative scenario sums, never calibrated portfolio CIs.

---

## Page 4: Chronological Evaluation, Baselines, Calibration, and Portfolio Backtest

### 4.1 Model Performance vs. Baselines (Chronological Held-Out Test)
| Model / Baseline | Sample (`N`) | MAE (Views) | Median AE | RMSLE | `R² (log1p)` | Spearman `ρ` |
|---|---:|---:|---:|---:|---:|---:|
| **CatBoost Strict `v2` (All Test)** | 1,207 | `4,796,962` | `1,523,895` | `0.7690` | `0.5590` | `0.7713` |
| *(Reference)* Archived `v1.0.0` (w/ target metadata) | 1,207 | `4,753,852` | `1,553,070` | `0.7459` | `0.5851` | `0.7986` |
| **CatBoost Strict `v2` (History Subset)** | 1,156 | `4,733,184` | `1,474,130` | `0.7510` | `0.5812` | `0.7875` |
| **Baseline A: Creator Recent 5-Post Median** | 1,156 | `5,321,512` | `1,707,836` | `1.2885` | `-0.2329` | `0.6465` |
| **Baseline A2: Creator All-Prior Median** | 1,156 | `5,799,934` | `1,677,685` | `1.2212` | `-0.1075` | `0.6288` |
- **LLM Baseline (`llm_baseline_v2.0.0_strict_prepub`)**: Status is **`pending_credentials`** (no local LLM runtime or API keys configured; zero predictions fabricated). On the frozen `N=200` comparison subset, CatBoost Strict `v2` scores `MAE = 4,203,844`, `RMSLE = 0.7406`, `Spearman ρ = 0.7631` vs. Recent-5 (`N=190`) `MAE = 5,306,667`, `RMSLE = 1.4127`, `Spearman ρ = 0.6012`.
- **Cohort Sensitivity (`6.0–8.0d` narrower window)**: `3,269` videos (`979` creators), `MAE = 8,262,776`, `RMSLE = 0.8102`, `Spearman ρ = 0.6948`, calibrated coverage `84.11%`. Retained `5–9d` for ~2x creator breadth.

### 4.2 Uncertainty Calibration (Validation-Only CQR)
Using validation residuals (`N=1,206`, `q_hat_log = 0.2303`), CQR raises test empirical 80% coverage from `65.29%` (raw) to **`81.44%`** (mean width `1,49,11,348` views; median width `89,76,238`; test quantile-crossing rate `0.00%`). Across target-age bands: `5–6d` (`80.1%`, `N=755`), `6–7d` (`86.6%`, `N=387`), `7–9d` (`66.1%`, `N=65`).

### 4.3 Non-Overlapping Chronological Portfolio Backtest (`6` Disjoint 45-Day Windows)
Using strict `as-of` features built over `creator_history_snapshots.csv.gz` (`0.0` train/serve feature drift), zero repeated observed videos (`repeated_observed_videos == 0`), identical budgets, and **`Top Historical Reach (Proxy)`** (due to unavailable historical subscribers):
- **`₹10,00,000` Cohort**: Optimized selected `107` slots (`52` unique creators, `₹59,99,000` simulated spend, **`14/107 = 13.1%` observed**, `14` unique videos) delivering **`31,282.6`** realized gross organic views per `₹1,000` spent vs. Proxy `5/18 = 27.8%` observed (`₹59,70,000` spend, `61,030.8` views/₹1K; **`-48.74%`** delta).
- **`₹6,00,000` Cohort**: Optimized selected `76` slots (`39` unique creators, `₹35,97,000` simulated spend, **`7/76 = 9.2%` observed**) delivering **`24,379.2`** views/₹1K vs. Proxy `5/16 = 31.2%` observed (`₹35,37,000` spend, `48,611.5` views/₹1K; **`-49.85%`** delta).
- **Sensitivity & Controlled Experiments (Exploratory)**: Monthly overlapping cutoffs yield `-33.06%` (`21/143` vs. `8/24` at `₹10L`) and `-13.74%` (`8/94` vs. `7/21` at `₹6L`); alternate CPM regimes span `-43.86%` to `+189.76%`. Controlled audits isolate the reversal to two structural effects: (1) canonical snapshot history adds ~`1,375` ephemeral trending creators/cutoff (`2.5%–3.7%` 45d re-trending vs. `26.6%–36.3%` in `5–9d` regulars), and (2) flat `₹25K` base/`₹35` CPM pricing vs. conditional `5–9d` `P50` gives `₹30–40K` creators peak `ROI_proxy` despite `1.8%` chart-return odds (`690.3` unconditional vs. `218,723.2` conditional observed-only V/₹1K at `₹10L`). On the exact same candidate pools, CatBoost `Greedy Risk-Adjusted Value` hits `86,664.5` (`+42.0%` vs. Proxy at `₹10L`) and `Greedy Top P50` hits `61,532.2` (`+26.6%` at `₹6L`), while `Uncertainty-Discounted Knapsack` doubles observation coverage (`25.7%` / `22.4%`, `56,199.2` / `49,212.8` V/₹1K) while retaining diversification (`HHI = 0.16–0.17`). Production weights remain unchanged pending non-trending outcome data.

---

## Page 5: System Implementation, Reproducibility, Limitations, and Future Work

### 5.1 Production Architecture & Verified Implementation
- **API & Performance**: FastAPI backend (`48` passing pytest tests, `ruff` clean) serves `/api/health`, `/api/campaign/plan`, `/api/campaign/revise`, `/api/model/report`, `/api/creators` (version/mtime-keyed cache on `creator_history_snapshots.csv.gz` with safe error isolation and `X-Cache` header), and `/api/campaign/backtest`.
- **Frontend & Deployment**: React + Vite + Tailwind + Recharts (`9` Vitest tests passing, clean production `dist/` build); containerized via `backend/Dockerfile` (`backend/.dockerignore` excludes `.venv/`, `data/raw/`, `data/internal/` while keeping Git-tracked `creator_history_snapshots.csv.gz` `5.3 MB` & `category_names.json`, verified relative-path runtime `DATA_DIR=data` & fresh-process RSS `219.9 MB`) and `render.yaml`.
- **Example Verified End-to-End Flow**: `"Skincare launch"` preset (`₹10,00,000` budget) -> `₹10,00,000` allocated (`₹0` unallocated) across `30` creators (`7.29 Cr` predicted organic median views; top pick `CR-2669` at `₹48,000`); natural-language revision `"Reduce the budget to ₹6 lakh."` -> `₹6,00,000` allocated (`₹0` unallocated) across `18` creators (`4.97 Cr` median views).

### 5.2 Reproducibility Pipeline
All processed data, `catboost_strict_prepublication_v2` weights, CQR calibration, evaluations, and backtests regenerate deterministically via:
1. `cd backend && uv sync --python 3.12 --extra dev`
2. `uv run python -m ml.data_pipeline` *(creates `post_training_data.csv`, `creator_catalog.csv`, `weekly_topic_data.csv`)*
3. `uv run python -m scripts.train_model && uv run python -m scripts.evaluate_model && uv run python -m scripts.run_backtest`

### 5.3 Explicit Limitations & Future Roadmap
- **Organic Views != Sponsored Conversion Lift**: Predictions estimate historical organic trending near-7-day views (`5–9d`), **not** guaranteed paid-integration reach, unique audience deduplication, or sales conversions.
- **Trending-Cohort Selection Bias & Train-Serving Parity**: Creators not entering India's Trending chart during backtest windows appear unobserved; backtest metrics are strictly exploratory. Live serving and backtesting now reconstruct all 25 causal features through the canonical kernel over `backend/data/processed/creator_history_snapshots.csv.gz` (`5.3 MB`, `248,111` anonymized non-PII snapshots), achieving exact train-serving parity (`0.0` numerical diff across `1,207` test rows and zero `NaN` mismatches). Remaining skew stems solely from offline evaluation using `5–9d` target-eligible creator timestamps vs. live inference evaluating active trending creators as of `2024-04-15`.
- **Simulated Pricing & Pending Baselines**: Creator fees are deterministic CPM proxies; the zero-shot LLM baseline awaits an authorized provider key, and a genuine historical subscriber-ranked baseline requires licensed creator panel APIs beyond Wayback scraping.
- **Next Steps**: (1) Execute `llm_baseline.py` once an authorized LLM provider key is provisioned; (2) integrate brand first-party campaign fee & conversion telemetry; (3) add reach-deduplication and multi-format deliverables (Shorts vs. long-form).

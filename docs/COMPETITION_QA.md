# Competition Q&A Preparation — SPEND IT RIGHT

Evidence-backed responses for technical judges, grounded in `evaluation.json`, `data_audit.json`, `backtest_robustness.json`, and the live codebase (`commit 37e541d`).

---

### 1. Why did you choose CatBoost?
Creator history in public trending datasets is sparse and non-uniform: `51` test creators have `0` prior posts (`18` `NaN` features) and `21` have `1` prior post (`4` `NaN` variance/cadence features). CatBoost handles missing numerical values natively without synthetic zero-imputation, supports categorical category features cleanly, optimizes `Quantile:alpha` objectives directly on `log1p(views)`, and executes fast CPU inference (`~315.9 MB` RSS within Render Free's `512 MB` RAM cap).

### 2. Why use quantile regression (`P10 / P50 / P90`) instead of a single point prediction?
Organic creator views are heavily right-skewed and noisy even within the same channel. Point estimates conceal downside variance. Training three independent quantile regressors (`0.1`, `0.5`, `0.9`) lets the scoring engine penalize wide downside uncertainty (`P50 - lambda*(P50 - P10)`) and exposes honest individual confidence bands to the brand manager.

### 3. How do you avoid temporal data leakage?
Four concrete safeguards:
1. **Chronological Splits**: All `8,043` eligible target videos split strictly by `published_at` (`5,630` train -> `1,206` validation -> `1,207` test) with zero future ties.
2. **Midnight Observation Clamping**: Date-only `trending_date` stamps are anchored to `23:59:59 UTC` (`compute_effective_observation_time`) so same-day trending records never leak into earlier forecasts.
3. **Strict Pre-Publication Feature Audit (`v2`)**: Audited and removed `19 / 37` `v1` features derived from target-post metadata (`text_svd`, target title/tags, upload hour, target category), locking `v2` to `25` strictly causal history/cadence features and blocking `v1_legacy` in production.
4. **As-Of Agent Cutoffs**: `TrendScoutAgent` filters `weekly_topic_data.csv` strictly to **completed** 7-day weeks (`week_start_utc + 7d <= t_cut`) so intra-week future records never leak, forecasting `+1w..+4w` trajectories across `15` YouTube India Trending categories via causal `Log1p EWMA` (`MAE -24.04%` vs. Naive and `-12.04%` vs. 4w MA over `39` rolling origins, identical `N=2,047` obs; uncalibrated `q80_log` residual bands achieve `73.62%` measured coverage vs CatBoost's `81.44%` CQR coverage).

### 4. What is CQR calibration, and does it guarantee coverage here?
Conformalized Quantile Regression (CQR) computes conformity scores `max(lower - actual, actual - upper)` in `log1p` space on the untouched validation set (`N = 1,206`), finding finite-sample residual correction `q_hat_log = 0.2303` (`q_hat_log` is never fitted on test data). Applying it raises test 80% coverage from `65.29%` (raw) to **`81.44%`** with `0.00%` quantile crossing. **However**, because chronological time-series data is non-exchangeable, CQR does *not* provide an unconditional mathematical coverage guarantee under future regime shift (e.g., coverage drops to `66.1%` on `7–9d` targets).

### 5. How did you achieve exact train–serving parity?
We discovered that offline training computed priors across all `248,111` clean snapshots (`78,847` videos), whereas live serving initially queried only `post_training_data.csv` (`8,043` `5–9d` videos), causing `2.17x–2.39x` view inflation. We extracted a shared causal feature contract (`compute_creator_features_from_prior_snapshots` + vectorized `build_as_of_creator_features`) and shipped [creator_history_snapshots.csv.gz](../backend/data/processed/creator_history_snapshots.csv.gz) (`5.3 MB`, anonymized non-PII). Verification across all `1,207` test rows and all history-depth buckets (`0`, `1`, `2`, `>=3`) shows **`0` NaN mismatches and `0.0` prediction delta**.

### 6. Why is the dataset limited to YouTube India Trending observations?
Public Kaggle data (`IN_youtube_trending_data.csv`, `<= 2024-04-15`) captures only videos that reached India's daily Trending chart (`<= 2024-04-15` chosen cleanly before a multi-year collection hiatus and 2025/2026 chart-rule changes). Non-trending uploads are absent. We explicitly disclose this selection bias on Model Evidence, Portfolio Backtest, and the 5-page report: predictions estimate *near-7-day organic trending-cohort views*, not general channel baselines or paid integration lift.

### 7. Why are creator fees simulated?
Verified commercial Indian creator rate cards are proprietary and absent from public datasets. Rather than inventing opaque numbers via an LLM or misrepresenting proxies as market quotes, `optimizer/pricing.py` computes deterministic INR demo fees (`₹25,000` base + `₹35` CPM on blended historical views, clamped to `[₹30,000, ₹4,50,000]`) and labels every fee `is_simulated = true` (`SIMULATED ASSUMPTION`) across API schemas and UI tables.

### 8. Why did your portfolio backtest performance reverse after cohort parity (`-58.40%` / `-45.70%`)?
Three measured mechanisms documented in [BACKTEST_AUDIT_AND_REVERSAL.md](BACKTEST_AUDIT_AND_REVERSAL.md):
1. Restoring full trending history expanded candidate pools from `253.3` (`5–9d` regulars with `26.6%–36.3%` 45d re-trending) to `1,629.2` creators/cutoff, adding `~1,375` ephemeral-trending creators with only **`2.5%–3.7%`** 45d `5–9d` re-charting odds.
2. Uninflated fees contracted by `37.9%` (`0.621x`) while conditional `5–9d` CatBoost `P50` shrank `13.3%` (`0.867x`), giving `₹30–40K` candidates artificial `ROI_proxy` advantage (`Spearman(ROI_proxy, Observed_Bool) = -0.0529`).
3. Unconditional `realized_views_per_1000_inr` credits unobserved non-trending creators as `0` views in the numerator while keeping `100%` of their fees in the denominator (even though on observed-only spend, Production Knapsack delivers **`207.8K` V/₹1K vs `161.9K` Proxy at `₹10L`**). Controlled experiments (`Greedy Risk-Adjusted Value` `+60.5%`, `Uncertainty-Discounted Knapsack`) demonstrate the CatBoost predictions add strong signal (`Spearman 0.7557` vs `0.6238`), while highlighting the interaction between simulated flat-CPM fees and trending-only observation censoring.

### 9. What is your optimizer actually optimizing?
Exact discrete `0/1` ceiling knapsack (`optimizer/allocator.py` in `₹1,000` steps + post-allocation integrity guard) maximizing:
$$\text{Risk-Adjusted Value} = \max\bigl(0,\; P50 - \lambda (P50 - P10)\bigr) \times m_{\text{fit}} \times m_{\text{trend}} \times m_{\text{reliability}} \times m_{\text{audit}}$$
subject to $\sum \text{fee}_i \le \text{budget}_{\text{INR}}$, zero duplicate creators, max single-creator spend share (`50%` default), minimum evidence depth, and manager exclusions/diversity constraints.

### 10. Why isn't the LLM baseline completed, and how does the Creator Recent Average baseline perform?
No paid LLM API key (`OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`) or local LLM runtime (`ollama`) is configured in the runtime environment, and we strictly prohibit extracting IDE secrets or fabricating baseline scores. The complete `N=1,207` evaluation harness (`llm_baseline_v2.1.0_strict_prepub`, SHA-256 `prompt_hash` + `input_hash`, zero raw `video_id` or target leakage, strict finite non-negative JSON validation, bounded `429`/`5xx` retries, and resumable disk cache in `backend/ml/llm_baseline.py`) is fully tested and transparently reports `pending_credentials`. Separately, the **Creator Recent 5-Post Average** baseline (arithmetic mean of a creator's up to 5 most recent prior `5–9d` outcomes strictly observable `<= target.published_at`, covering `1,043 / 1,207` = `86.41%` test posts) is completely evaluated: on those `1,043` shared rows it achieves `MAE = 4.93M`, `RMSLE = 0.7311`, `R² (log) = 0.5926`, and `Spearman ρ = 0.7907`—slightly outperforming `CatBoost Strict v2` (`MAE = 4.98M`, `RMSLE = 0.7398`, `Spearman ρ = 0.7878`), while CatBoost provides lower Median AE (`1.55M` vs `1.64M`), `100%` test coverage across the `164` posts lacking prior `5–9d` outcomes, and calibrated `P10–P90` intervals.

### 11. What happens when there is insufficient creator history, and how does Campaign Auditor detect anomalies & suitability?
- **`0` prior posts**: `InfluencerIntel` rejects cold-start scoring and `CampaignAuditor` marks status `ineligible` / `insufficient_information` (excluded from optimization).
- **`1` prior post**: `CampaignAuditor` marks `insufficient_evidence` (penalty `0.75x`, excluded from default planning `min_evidence_count=2` and backtest `min_evidence_count=3`, surfaced explicitly in Creator Detail Panel).
- Missing CatBoost features stay `NaN`—never zero-imputed.
- **Trust & Suitability Audit**: `CampaignAuditorAgent` runs strictly pre-cutoff category-peer MAD Z-score checks (`MIN_PEER_GROUP_SIZE = 15` with global fallback), creator-relative view-shift checks, and dispersion/invariant checks (`8.22%` `review_recommended` across `2,068` active creators; warnings only, never claiming fraud) alongside metadata-based category/constraint suitability (`excluded_topics`, `brand_constraints`), explicitly disclosing that raw title/tag strings, video audio/visuals, and ground-truth fraud labels do not exist in `IN_youtube_trending_data.csv` / `creator_history_snapshots.csv.gz`.

### 12. What are the key limitations of SPEND IT RIGHT right now?
1. **Organic != Paid Lift**: Predicts near-7-day organic trending views (`5–9d`), not sponsored conversions or deduplicated unique audience reach.
2. **Trending Selection Bias & Exploratory Backtests**: Omission of non-trending uploads caps 45-day portfolio observation coverage (`10.3%–13.2%` opt / `27.8%–31.2%` proxy) and swings pricing sensitivity (`-38.11%` to `+169.69%`).
3. **Simulated Rate Cards & Missing Historical Subscribers**: Real negotiations and timestamped subscriber panels (`0/12` via Wayback `tubecensus`) require commercial partner feeds; historical reach is strictly a proxy (`Top Historical Reach (Proxy)`), not a substitute for follower count.
4. **LLM Baseline Pending**: Requires external provider credentials (`OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`).

### 13. Why does the backtest use "Top Historical Reach (Proxy)" instead of a true "Most-Followed Creators" baseline?
Because `IN_youtube_trending_data.csv` contains zero subscriber/follower fields, and our empirical 12-channel Wayback probe via `blast-cu/tubecensus` recovered `0/12` parseable historical subscriber counts prior to our `2023–2024` cutoffs. Scraping current subscriber counts and projecting them backward would introduce severe future leakage, and inventing counts would violate scientific integrity. Instead, **`Top Historical Reach (Proxy)`** deterministically ranks the identical pre-cutoff (`<= t_cut`) eligible creator pool by past observed median views under identical simulated INR fees and budget constraints—and the UI, API (`subscriber_baseline_available: false`), and documentation explicitly warn that historical view reach is not equivalent to follower count.

### 14. How do Trend Scout, Influencer Intel, and Campaign Auditor resolve disagreements?
Production planning runs all three agents on identical pre-cutoff creator features and enforces a deterministic precedence hierarchy ([coordination.py](../backend/services/coordination.py)): **A. Hard Constraints** (manager exclusions, `<1` post, excluded topics → `not_eligible`) > **B. Evidence Quality & Audit Risk** (`insufficient_evidence` held out; peer/view-shift outliers moderated to `recommended_with_review` with `0.85x` audit & reliability scaling without accusing fraud) > **C. CatBoost P10/P50/P90 Performance** (predictions remain visible even on downgraded/rejected creators) > **D. Bounded Trend Scout `[0.85x, 1.15x]`**. Verified across controlled Scenarios `A–G` in [test_three_agent_coordination.py](../backend/tests/test_three_agent_coordination.py) directly through `CampaignOrchestrator` (separately from real-cohort model metrics) and surfaced per creator in the Dossier, Rejected Table, and Decision Copilot.

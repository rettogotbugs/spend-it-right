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
4. **As-Of Agent Cutoffs**: `TrendScoutAgent` filters `weekly_topic_data.csv` strictly `<= t_cut` during backtests.

### 4. What is CQR calibration, and does it guarantee coverage here?
Conformalized Quantile Regression (CQR) computes conformity scores `max(lower - actual, actual - upper)` in `log1p` space on the untouched validation set (`N = 1,206`), finding finite-sample residual correction `q_hat_log = 0.2303` (`q_hat_log` is never fitted on test data). Applying it raises test 80% coverage from `65.29%` (raw) to **`81.44%`** with `0.00%` quantile crossing. **However**, because chronological time-series data is non-exchangeable, CQR does *not* provide an unconditional mathematical coverage guarantee under future regime shift (e.g., coverage drops to `66.1%` on `7–9d` targets).

### 5. How did you achieve exact train–serving parity?
We discovered that offline training computed priors across all `248,111` clean snapshots (`78,847` videos), whereas live serving initially queried only `post_training_data.csv` (`8,043` `5–9d` videos), causing `2.17x–2.39x` view inflation. We extracted a shared causal feature contract (`compute_creator_features_from_prior_snapshots` + vectorized `build_as_of_creator_features`) and shipped [creator_history_snapshots.csv.gz](../backend/data/processed/creator_history_snapshots.csv.gz) (`5.3 MB`, anonymized non-PII). Verification across all `1,207` test rows and all history-depth buckets (`0`, `1`, `2`, `>=3`) shows **`0` NaN mismatches and `0.0` prediction delta**.

### 6. Why is the dataset limited to YouTube India Trending observations?
Public Kaggle data (`IN_youtube_trending_data.csv`, `<= 2024-04-15`) captures only videos that reached India's daily Trending chart (`<= 2024-04-15` chosen cleanly before a multi-year collection hiatus and 2025/2026 chart-rule changes). Non-trending uploads are absent. We explicitly disclose this selection bias on Model Evidence, Portfolio Backtest, and the 5-page report: predictions estimate *near-7-day organic trending-cohort views*, not general channel baselines or paid integration lift.

### 7. Why are creator fees simulated?
Verified commercial Indian creator rate cards are proprietary and absent from public datasets. Rather than inventing opaque numbers via an LLM or misrepresenting proxies as market quotes, `optimizer/pricing.py` computes deterministic INR demo fees (`₹25,000` base + `₹35` CPM on blended historical views, clamped to `[₹30,000, ₹4,50,000]`) and labels every fee `is_simulated = true` (`SIMULATED ASSUMPTION`) across API schemas and UI tables.

### 8. Why did your portfolio backtest performance reverse after cohort parity (`-48.74%` / `-49.85%`)?
Three measured mechanisms documented in [BACKTEST_AUDIT_AND_REVERSAL.md](BACKTEST_AUDIT_AND_REVERSAL.md):
1. Restoring full trending history expanded candidate pools from `253.3` (`5–9d` regulars with `26.6%–36.3%` 45d re-trending) to `1,629.2` creators/cutoff, adding `~1,375` ephemeral-trending creators with only **`2.5%–3.7%`** 45d `5–9d` re-charting odds.
2. Uninflated fees contracted by `37.9%` (`0.621x`) while conditional `5–9d` CatBoost `P50` shrank `13.3%` (`0.867x`), giving `₹30–40K` candidates artificial `ROI_proxy` advantage (`Spearman(ROI_proxy, Observed_Bool) = -0.0529`).
3. Unconditional `realized_views_per_1000_inr` credits unobserved non-trending creators as `0` views in the numerator while keeping `100%` of their fees in the denominator (even though on observed-only spend, Production Knapsack delivers **`218.7K` V/₹1K vs `161.9K` Proxy at `₹10L`**). Controlled experiments (`Greedy Risk-Adjusted Value` `+42.0%`, `Uncertainty-Discounted Knapsack` `+79.6%`) demonstrate the CatBoost predictions add strong signal (`Spearman 0.7557` vs `0.6238`), while highlighting the interaction between simulated flat-CPM fees and trending-only observation censoring.

### 9. What is your optimizer actually optimizing?
Exact discrete `0/1` ceiling knapsack (`optimizer/allocator.py` in `₹1,000` steps + post-allocation integrity guard) maximizing:
$$\text{Risk-Adjusted Value} = \max\bigl(0,\; P50 - \lambda (P50 - P10)\bigr) \times m_{\text{fit}} \times m_{\text{trend}} \times m_{\text{reliability}} \times m_{\text{audit}}$$
subject to $\sum \text{fee}_i \le \text{budget}_{\text{INR}}$, zero duplicate creators, max single-creator spend share (`50%` default), minimum evidence depth, and manager exclusions/diversity constraints.

### 10. Why isn't the LLM baseline completed?
No paid LLM API key or local LLM runtime was configured in the runtime environment, and we strictly prohibit both extracting IDE secrets and fabricating baseline scores. The deterministic 200-sample evaluation manifest (`llm_baseline_v2.0.0_strict_prepub`) and reproducible prompt runner (`backend/ml/llm_baseline.py`) are ready and transparently report `pending_credentials` alongside exact same-subset CatBoost and Recent-5 scores.

### 11. What happens when there is insufficient creator history?
- **`0` prior posts**: `InfluencerIntel` rejects cold-start scoring and `CampaignAuditor` marks status `ineligible` (excluded from optimization).
- **`1` prior post**: `CampaignAuditor` marks `insufficient_evidence` (penalty `0.75x`, excluded from default planning `min_evidence_count=2` and backtest `min_evidence_count=3`, surfaced explicitly in Creator Detail Panel).
- Missing features stay `NaN`—never zero-imputed.

### 12. What are the key limitations of SPEND IT RIGHT right now?
1. **Organic != Paid Lift**: Predicts near-7-day organic trending views (`5–9d`), not sponsored conversions or deduplicated unique audience reach.
2. **Trending Selection Bias & Exploratory Backtests**: Omission of non-trending uploads caps 45-day portfolio observation coverage (`9.2%–13.1%` opt / `27.8%–31.2%` proxy) and swings pricing sensitivity (`-43.86%` to `+189.76%`).
3. **Simulated Rate Cards & Missing Subscribers**: Real negotiations and panel subscriber counts (`0/12` via Wayback `tubecensus`) require commercial partner feeds.
4. **LLM Baseline Pending**: Requires external provider credentials (`OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`).

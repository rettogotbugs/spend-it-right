# Specialist Agent Logic — SPEND IT RIGHT

All three agents execute independently on real pre-cutoff inputs and produce structured `AgentReport` payloads (`summary`, `findings`, `evidence`, `confidence`, `limitations`) that directly shape candidate eligibility and optimization scores.

## 1. Trend Scout ([trend_scout.py](file:///Users/anshunavbora/Documents/Anshunav%20-%20Code/Spend%20It%20Right/backend/agents/trend_scout.py))
- **Inputs**: `weekly_topic_data.csv` filtered strictly to `week_start_utc <= as_of_utc`.
- **Outputs**: Per-category `historical_growth_pct` (recent 4 weeks vs. prior 8 weeks), `volume_growth_pct`, bounded `momentum_score` $\in [0.15, 0.95]$, `momentum_direction` (`accelerating`, `steady`, `cooling`), damped 4-week `forecast_median_views`, and `evidence_count` (observed weeks).
- **Decision Impact**: Feeds `trend_score` into `score_creator_candidate` (`trend_multiplier` $\in [0.85, 1.15]$).

## 2. Influencer Intel ([influencer_intel.py](file:///Users/anshunavbora/Documents/Anshunav%20-%20Code/Spend%20It%20Right/backend/agents/influencer_intel.py))
- **Inputs**: Causal pre-publication creator features + trained `QuantilePredictor` (`catboost_strict_prepublication_v2`: `model_p10.cbm`, `model_p50.cbm`, `model_p90.cbm`, CQR `q_hat_log=0.230298`).
- **Outputs**: Calibrated `predicted_views_low`, `predicted_views_median`, `predicted_views_high`, `historical_baseline`, `prior_post_count`, `target_definition`, `model_version`, deterministic `prediction_evidence`, and `uncertainty_notes`. Rejects `<1` prior post cold-start rows and raises `ModelNotReadyError` if artifacts are missing.
- **Decision Impact**: Supplies `predicted_views_low` and `predicted_views_median` used to compute `risk_adjusted_views`.

## 3. Campaign Auditor ([campaign_auditor.py](file:///Users/anshunavbora/Documents/Anshunav%20-%20Code/Spend%20It%20Right/backend/agents/campaign_auditor.py))
- **Inputs**: Historical creator metadata & engagement ratios (`hist_like_to_view_ratio`, `hist_comment_to_view_ratio`, `prev_5_cv_views`, `prior_post_count`, `available_categories`) + manager brief constraints.
- **Distinctions**:
  1. `ineligible` (`audit_multiplier=0.0`): Manager exclusions, `<1` prior post, or hard category incompatibility when narrow categories are requested.
  2. `review_required` (`audit_multiplier=0.85`): Statistical outlier engagement ratios vs. cohort medians (explicitly noted as **not proof of manipulation**).
  3. `insufficient_evidence` (`audit_multiplier=0.75`): Single prior post (`prior_post_count == 1`), retained with explicit caveats rather than blindly dropped.
  4. `eligible` (`audit_multiplier=1.0`): Cleared, with ordinary dispersion (`prev_5_cv_views`) factored into `reliability_score` $\in [0.25, 0.95]$.
- **Decision Impact**: Directly gates `eligibility_status`, `campaign_fit_score`, `reliability_score`, and `audit_multiplier`.

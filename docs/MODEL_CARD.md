# Model Card — SPEND IT RIGHT Strict Pre-Publication Quantile Models

## Model Status & Identity
- **Active Production Model**: `catboost_strict_prepublication_v2` (CatBoost `1.2.10`, random seed `42`)
- **Archived Comparison Model**: `catboost_quantile_cqr_v1.0.0` (archived in `backend/artifacts/v1_legacy/`; excluded from production because 19 of 37 features used target-post metadata/title SVD/upload-hour).
- **Architecture**: Three `CatBoostRegressor` models (`Quantile:alpha=0.1`, `0.5`, `0.9`) predicting `log1p(near-seven-day observed views)` from **25 strictly pre-publication creator historical features** (`cat_features=["hist_primary_category_id"]`), transformed back via `expm1` clipped at `>= 0`.
- **Interval Calibration**: Conformalized Quantile Regression (CQR) in `log1p` space fitted exclusively on chronological validation (`n = 1,206`, `q_hat_log = 0.230298`, nominal 80% central interval).

## Training Data & Chronological Splits
- **Source**: Kaggle YouTube Trending Video Dataset (India region, `CC0: Public Domain`), filtered strictly to observations `<= 2024-04-15T23:59:59Z`.
- **Target**: `near-seven-day observed views` (observed snapshot in `5.0–9.0` days closest to `7.0` days; median observation age `5.77` days).
- **Split Counts**: Train `5,630` (`2020-08-03` → `2022-10-24`), Validation `1,206` (`2022-10-24` → `2023-06-24`), Chronological Test `1,207` (`2023-06-24` → `2024-04-09`).

## Evaluation Summary (`catboost_strict_prepublication_v2`, Untouched Test N=1,207)
- **All Test (`N=1,207`)**: MAE `4,796,962`, Median AE `1,523,895`, RMSE `11,839,174`, RMSLE `0.7690`, R² (log) `0.5590`, Spearman `ρ = 0.7713`.
- **History Subset (`N=1,156` with ≥1 prior post) vs. Creator Recent 5-Post Median Baseline**:
  - CatBoost Strict `v2`: MAE `4,733,184`, Median AE `1,474,130`, RMSLE `0.7510`, R² (log) `0.5812`, Spearman `ρ = 0.7875`.
  - Baseline A (Recent 5-Post Median): MAE `5,321,512`, Median AE `1,707,836`, RMSLE `1.2885`, R² (log) `-0.2329`, Spearman `ρ = 0.6465`.
- **Calibration (80% Nominal)**: Raw test coverage `65.29%` → CQR-calibrated coverage **`81.44%`** (mean width `14,911,348` views; test crossing rate `0.00%`).
- **LLM Baseline (`llm_baseline_v2.0.0_strict_prepub`, N=200 fixed sample)**: Currently `pending_credentials` (`LLM_PROVIDER=none`).

## Known Limitations
- **Trending Selection Bias**: Dataset observes trending India videos only, not baseline non-trending uploads.
- **Cold-Start Indistinguishability**: In `v2`, 51 test rows with `0` prior posts receive identical global priors (`Spearman = 0.0` within cold-start segment) and are rejected by `InfluencerIntelAgent` for campaign allocation.
- **Observation Age Spread & Temporal Shift**: Snapshots span 5–9 days; CQR coverage (`81.44%`) is empirical under temporal shift, not an unconditional guarantee.
- **Simulated Pricing & Proxy Backtest**: Documented in [pricing_config.json](../backend/optimizer/pricing_config.json) and [BACKTEST_ROBUSTNESS.md](BACKTEST_ROBUSTNESS.md).

## Train vs. Serving Feature Consistency Audit
- **Resolved Architecture**: Production serving (`orchestrator.py`) and backtesting (`portfolio_backtest.py`) load **`creator_history_snapshots.csv.gz`** (`5.26 MB`, `248,111` anonymized deduplicated snapshots, 11 non-PII columns) plus `category_names.json` (`692 B`), rather than shipping the `409 MB` raw Kaggle CSV or falling back to the `8,043`-row `5–9d` subset table.
- **Single Shared Feature Kernel (`feature_engineering.compute_creator_features_from_prior_snapshots`)**: Both offline training (`build_historical_features`) and live/backtest as-of inference (`build_as_of_creator_features`) call the identical causal snapshot kernel with strict `effective_observed_at <= as_of_ts` filtering.
- **Measured Before vs. After Parity (`N = 1,207` Test Rows; `0`, `1`, `2`, `>=3` Prior Posts)**:
  - **Before** (serving over `post_training_data.csv` `5–9d` subset): Median `prior_post_count` gap of `28–30` posts (`22.2%` retention), `2.17x–2.39x` median inflation on `prev_all_median_views`, `1`-post lag on carried engagement/title columns, and **`19.67%–24.46%` median P50 prediction delta** across historical cutoffs (`2023-06-25`, `2023-12-22`, `2024-02-05`).
  - **After** (serving over `creator_history_snapshots.csv.gz`): **`0` `NaN` mismatches**, **`0.0` numerical feature difference** across all 25 strict features, and **`0.0` P10/P50/P90 prediction delta** across `0` (`N=51`, `18` `NaN` features), `1` (`N=21`, `4` dispersion/cadence `NaN` features), `2` (`N=18`), and `>= 3` (`N=1,117`) prior-post groups.
- **Missing-Value & Eligibility Policy**: Missing history preserves `NaN` natively for CatBoost (zero synthetic constants). Planning requires `>= 2` prior posts in the 240-day lookback; `0`-post cold starts are rejected by `InfluencerIntelAgent` and `CampaignAuditorAgent`, and `1`-post creators receive `insufficient_evidence`.

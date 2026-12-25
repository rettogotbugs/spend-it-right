"""Time-aware category forecasting & chronological rolling-origin evaluation for Trend Scout.

Data contract:
- Input comes strictly from `weekly_topic_data.csv`, which aggregates 15 YouTube India
  Trending content categories (explicitly labelled categories, not open-ended semantic topics).
- Each row (`week_start_utc`) covers [week_start_utc, week_start_utc + 7d). To prevent
  intra-week future leakage, a weekly bucket is eligible as of `cutoff_utc` only when its
  full 7-day window has completed: `week_start_utc + 7d <= cutoff_utc` (unless rows lack any
  complete prior history in tiny synthetic fixtures, where empty state is returned honestly).
- Forecasting method: Log1p Exponentially Weighted Moving Average (`alpha = 0.25`) over a
  complete 7-day calendar grid with dual-timescale EWMA trend estimation (`alpha_fast = 0.35`,
  `alpha_slow = 0.12`) and causal walk-forward residual intervals. Zero test-set tuning.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EWMA_LEVEL_ALPHA = 0.25
EWMA_FAST_ALPHA = 0.35
EWMA_SLOW_ALPHA = 0.12
DEFAULT_HORIZON_WEEKS = 4
MIN_SUFFICIENT_OBSERVED_WEEKS = 12
MIN_RECENT_12W_OBSERVED = 4
TEST_ORIGIN_START_UTC = "2023-06-20T00:00:00Z"


@dataclass(frozen=True)
class CategoryForecast:
    category_name: str
    category_id: int
    historical_observations_used: int
    calendar_weeks_span: int
    recent_12w_observed: int
    recent_4w_observed: int
    recent_4w_median_views: float
    prior_8w_median_views: float
    historical_growth_pct: float
    estimated_growth_pct: float
    volume_growth_pct: float
    forecast_horizon_weeks: int
    forecast_median_views: float
    forecast_low_views: float
    forecast_high_views: float
    predicted_future_views_weekly: list[float]
    predicted_future_videos_weekly: list[float]
    uncertainty_rel_width: float
    trend_classification: str
    momentum_score: float
    confidence: float
    evaluation_status: str
    data_provenance: str


def _ewma_log1p(values: np.ndarray, alpha: float) -> float:
    obs = np.log1p(np.maximum(0.0, values.astype(float)))
    level = float(obs[0])
    for x in obs[1:]:
        level = alpha * float(x) + (1.0 - alpha) * level
    return level


def _walk_forward_log1p_q80(values: np.ndarray, alpha: float = EWMA_LEVEL_ALPHA) -> tuple[float, int]:
    """Compute causal 80th-percentile absolute log1p error across prior 1-step predictions."""
    obs = np.log1p(np.maximum(0.0, values.astype(float)))
    if len(obs) < 5:
        return 0.75, 0
    level = float(obs[0])
    abs_errs: list[float] = []
    for idx, x in enumerate(obs[1:], start=1):
        if idx >= 3:
            abs_errs.append(abs(float(x) - level))
        level = alpha * float(x) + (1.0 - alpha) * level
    if len(abs_errs) < 4:
        return 0.75, len(abs_errs)
    q80 = float(np.quantile(abs_errs, 0.80))
    return float(np.clip(q80, 0.12, 1.50)), len(abs_errs)


def forecast_category_series(
    grp_sorted: pd.DataFrame,
    cat_name: str,
    last_completed_week: pd.Timestamp,
    earliest_week: pd.Timestamp,
    horizon_weeks: int = DEFAULT_HORIZON_WEEKS,
) -> CategoryForecast:
    """Produce strictly causal category forecasts on a regular 7-day calendar grid."""
    cat_id = int(grp_sorted["category_id"].iloc[-1])
    grid = pd.date_range(earliest_week, last_completed_week, freq="7D", tz="UTC")
    calendar_span = len(grid)

    indexed = grp_sorted.drop_duplicates(subset=["week_dt"], keep="last").set_index("week_dt")
    if set(indexed.index).issubset(set(grid)):
        med_series = indexed["median_views"].reindex(grid).to_numpy(dtype=float)
        vol_series = indexed["unique_videos"].reindex(grid).fillna(0.0).to_numpy(dtype=float)
    else:
        full_idx = pd.DatetimeIndex(sorted(set(indexed.index)))
        med_series = indexed["median_views"].reindex(full_idx).to_numpy(dtype=float)
        vol_series = indexed["unique_videos"].reindex(full_idx).fillna(0.0).to_numpy(dtype=float)
        calendar_span = len(full_idx)

    obs_mask = ~np.isnan(med_series)
    obs_views = med_series[obs_mask]
    hist_obs_used = len(obs_views)

    recent_4_slice = med_series[-min(4, calendar_span) :]
    prior_start = max(0, calendar_span - 12)
    prior_end = max(0, calendar_span - 4)
    prior_8_slice = med_series[prior_start:prior_end]
    recent_12_slice = med_series[-min(12, calendar_span) :]

    recent_4w_obs = int(np.sum(~np.isnan(recent_4_slice)))
    recent_12w_obs = int(np.sum(~np.isnan(recent_12_slice)))

    recent_4w_med = (
        float(np.nanmedian(recent_4_slice))
        if np.any(~np.isnan(recent_4_slice))
        else (float(np.median(obs_views[-4:])) if hist_obs_used > 0 else 0.0)
    )
    prior_8w_med = (
        float(np.nanmedian(prior_8_slice))
        if np.any(~np.isnan(prior_8_slice))
        else recent_4w_med
    )
    hist_growth_pct = ((recent_4w_med - prior_8w_med) / max(prior_8w_med, 1.0)) * 100.0

    vol_recent = float(np.mean(vol_series[-min(4, calendar_span) :]))
    vol_prior_slice = vol_series[prior_start:prior_end]
    vol_prior = float(np.mean(vol_prior_slice)) if len(vol_prior_slice) > 0 else vol_recent
    vol_growth_pct = ((vol_recent - vol_prior) / max(vol_prior, 1.0)) * 100.0

    vol_ewma_log = _ewma_log1p(vol_series, EWMA_LEVEL_ALPHA)
    forecast_vol = round(float(np.expm1(max(0.0, vol_ewma_log))), 2)
    pred_vol_weekly = [forecast_vol] * horizon_weeks

    if hist_obs_used == 0:
        return CategoryForecast(
            category_name=cat_name,
            category_id=cat_id,
            historical_observations_used=0,
            calendar_weeks_span=calendar_span,
            recent_12w_observed=0,
            recent_4w_observed=0,
            recent_4w_median_views=0.0,
            prior_8w_median_views=0.0,
            historical_growth_pct=0.0,
            estimated_growth_pct=0.0,
            volume_growth_pct=0.0,
            forecast_horizon_weeks=horizon_weeks,
            forecast_median_views=0.0,
            forecast_low_views=0.0,
            forecast_high_views=0.0,
            predicted_future_views_weekly=[0.0] * horizon_weeks,
            predicted_future_videos_weekly=pred_vol_weekly,
            uncertainty_rel_width=1.0,
            trend_classification="insufficient_evidence",
            momentum_score=0.50,
            confidence=0.15,
            evaluation_status="insufficient_evidence",
            data_provenance="weekly_topic_data (YouTube India trending category snapshots; zero completed weeks)",
        )

    level_log = _ewma_log1p(obs_views, EWMA_LEVEL_ALPHA)
    fast_log = _ewma_log1p(obs_views, EWMA_FAST_ALPHA)
    slow_log = _ewma_log1p(obs_views, EWMA_SLOW_ALPHA)

    forecast_views = round(float(np.expm1(max(0.0, level_log))), 1)
    fast_views = float(np.expm1(max(0.0, fast_log)))
    slow_views = float(np.expm1(max(0.0, slow_log)))
    est_growth_pct = ((fast_views - slow_views) / max(slow_views, 1.0)) * 100.0

    q80_log, n_resids = _walk_forward_log1p_q80(obs_views, EWMA_LEVEL_ALPHA)
    low_views = round(float(np.expm1(max(0.0, level_log - q80_log))), 1)
    high_views = round(float(np.expm1(max(0.0, level_log + q80_log))), 1)
    rel_width = round((high_views - low_views) / max(forecast_views, 1.0), 4)

    is_sufficient = (
        hist_obs_used >= MIN_SUFFICIENT_OBSERVED_WEEKS
        and recent_12w_obs >= MIN_RECENT_12W_OBSERVED
    )

    if not is_sufficient:
        classification = "insufficient_evidence"
        # Neutral score so sparse/insufficient categories never distort ranking
        momentum_score = 0.50
        eval_status = "insufficient_evidence"
        conf = min(0.45, 0.18 + 0.015 * hist_obs_used)
    else:
        if est_growth_pct >= 8.0:
            classification = "rising"
        elif est_growth_pct <= -8.0:
            classification = "declining"
        else:
            classification = "stable"

        combined_signal = 0.70 * (est_growth_pct / 35.0) + 0.30 * (vol_growth_pct / 50.0)
        raw_shift = 0.30 * float(np.tanh(combined_signal))
        # Shrink slightly when residual volatility is high or residuals are few
        vol_damp = float(np.clip(1.0 - 0.15 * max(0.0, q80_log - 0.50), 0.70, 1.0))
        momentum_score = float(np.clip(0.50 + raw_shift * vol_damp, 0.15, 0.90))
        eval_status = "evaluated_out_of_time"

        cadence_ratio = recent_12w_obs / 12.0
        vol_penalty = min(0.25, 0.15 * q80_log)
        conf = float(np.clip(0.45 + 0.25 * cadence_ratio + min(0.20, 0.002 * n_resids) - vol_penalty, 0.35, 0.88))

    return CategoryForecast(
        category_name=cat_name,
        category_id=cat_id,
        historical_observations_used=hist_obs_used,
        calendar_weeks_span=calendar_span,
        recent_12w_observed=recent_12w_obs,
        recent_4w_observed=recent_4w_obs,
        recent_4w_median_views=round(recent_4w_med, 1),
        prior_8w_median_views=round(prior_8w_med, 1),
        historical_growth_pct=round(hist_growth_pct, 2),
        estimated_growth_pct=round(est_growth_pct, 2),
        volume_growth_pct=round(vol_growth_pct, 2),
        forecast_horizon_weeks=horizon_weeks,
        forecast_median_views=forecast_views,
        forecast_low_views=low_views,
        forecast_high_views=high_views,
        predicted_future_views_weekly=[forecast_views] * horizon_weeks,
        predicted_future_videos_weekly=pred_vol_weekly,
        uncertainty_rel_width=rel_width,
        trend_classification=classification,
        momentum_score=round(momentum_score, 4),
        confidence=round(conf, 3),
        evaluation_status=eval_status,
        data_provenance=(
            f"weekly_topic_data.csv (YouTube India trending category snapshots; "
            f"{hist_obs_used} observed / {calendar_span} calendar weeks <= {last_completed_week.date().isoformat()})"
        ),
    )


def _compute_forecast_metrics(
    actuals: np.ndarray,
    preds: np.ndarray,
    naive_scales: np.ndarray,
) -> dict[str, Any]:
    if len(actuals) == 0:
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "smape_pct": 0.0,
            "mase": None,
            "sample_size": 0,
        }
    errs = np.abs(actuals - preds)
    mae = float(np.mean(errs))
    rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))
    denoms = np.abs(actuals) + np.abs(preds)
    smape = np.zeros_like(errs, dtype=float)
    np.divide(2.0 * errs * 100.0, denoms, out=smape, where=denoms > 0)
    valid_scale = naive_scales > 0
    mase = (
        round(float(np.mean(errs[valid_scale] / naive_scales[valid_scale])), 4)
        if np.any(valid_scale)
        else None
    )
    decimals = 2 if mae < 1000.0 else 1
    return {
        "mae": round(mae, decimals),
        "rmse": round(rmse, decimals),
        "smape_pct": round(float(np.mean(smape)), 2),
        "mase": mase,
        "sample_size": len(actuals),
    }


def evaluate_trend_forecasting(
    weekly_topic_csv: Path | None = None,
    test_origin_start_utc: str = TEST_ORIGIN_START_UTC,
    horizon_weeks: int = DEFAULT_HORIZON_WEEKS,
) -> dict[str, Any]:
    """Run chronological rolling-origin evaluation of Trend Scout vs Naive & Moving-Average baselines."""
    csv_path = weekly_topic_csv or (
        Path(__file__).resolve().parent.parent / "data" / "processed" / "weekly_topic_data.csv"
    )
    if not csv_path.exists():
        return {
            "available": False,
            "message": f"Weekly category dataset missing at {csv_path}.",
        }

    df = pd.read_csv(csv_path)
    if df.empty:
        return {"available": False, "message": "Weekly category dataset is empty."}

    df["week_dt"] = pd.to_datetime(df["week_start_utc"], utc=True)
    all_weeks = pd.date_range(df["week_dt"].min(), df["week_dt"].max(), freq="7D", tz="UTC")
    pivot_med = df.pivot_table(
        index="week_dt", columns="category_name", values="median_views", aggfunc="last"
    ).reindex(all_weeks)
    pivot_vol = (
        df.pivot_table(index="week_dt", columns="category_name", values="unique_videos", aggfunc="last")
        .reindex(all_weeks)
        .fillna(0.0)
    )

    origin_start = pd.Timestamp(test_origin_start_utc)
    if origin_start.tzinfo is None:
        origin_start = origin_start.tz_localize("UTC")

    origins = [
        idx
        for idx, w in enumerate(all_weeks)
        if w >= origin_start and idx + horizon_weeks < len(all_weeks)
    ]
    if not origins:
        return {
            "available": False,
            "message": "Insufficient future weeks after evaluation start date for rolling origins.",
        }

    models = ("trend_scout_ewma", "naive_last", "moving_avg_4w", "moving_avg_8w")
    records_views: dict[str, list[tuple[int, float, float, float, bool]]] = {m: [] for m in models}
    records_vol: dict[str, list[tuple[int, float, float, float]]] = {m: [] for m in models}
    interval_records: list[tuple[int, bool, bool, float]] = []  # (horizon, is_suff, covered, rel_width)
    cats_evaluated_views: set[str] = set()
    cats_sufficient_views: set[str] = set()
    cats_skipped_insufficient: set[str] = set()
    cat_origin_status: dict[str, dict[str, int]] = {}

    for cat in sorted(pivot_med.columns):
        s_med = pivot_med[cat].to_numpy(dtype=float)
        s_vol = pivot_vol[cat].to_numpy(dtype=float)
        cat_key = str(cat)
        cat_origin_status[cat_key] = {"sufficient": 0, "sparse": 0}
        for o_idx in origins:
            hist_med = s_med[: o_idx + 1]
            obs_med = hist_med[~np.isnan(hist_med)]
            if len(obs_med) < MIN_SUFFICIENT_OBSERVED_WEEKS:
                cats_skipped_insufficient.add(cat_key)
                cat_origin_status[cat_key]["sparse"] += 1
                continue

            hist_12 = hist_med[-min(12, len(hist_med)) :]
            is_sufficient = int(np.sum(~np.isnan(hist_12))) >= MIN_RECENT_12W_OBSERVED
            if is_sufficient:
                cats_sufficient_views.add(cat_key)
                cat_origin_status[cat_key]["sufficient"] += 1
            else:
                cats_skipped_insufficient.add(cat_key)
                cat_origin_status[cat_key]["sparse"] += 1

            naive_scale_v = float(np.mean(np.abs(np.diff(obs_med)))) if len(obs_med) >= 2 else 0.0
            ewma_level = _ewma_log1p(obs_med, EWMA_LEVEL_ALPHA)
            ewma_pred = float(np.expm1(max(0.0, ewma_level)))
            q80_log, _ = _walk_forward_log1p_q80(obs_med, EWMA_LEVEL_ALPHA)
            band_low = float(np.expm1(max(0.0, ewma_level - q80_log)))
            band_high = float(np.expm1(max(0.0, ewma_level + q80_log)))
            band_rel_width = (band_high - band_low) / max(ewma_pred, 1.0)
            pred_v = {
                "trend_scout_ewma": ewma_pred,
                "naive_last": float(obs_med[-1]),
                "moving_avg_4w": float(np.mean(obs_med[-4:])),
                "moving_avg_8w": float(np.mean(obs_med[-8:])),
            }

            hist_vol = s_vol[: o_idx + 1]
            naive_scale_vol = float(np.mean(np.abs(np.diff(hist_vol)))) if len(hist_vol) >= 2 else 0.0
            pred_vol = {
                "trend_scout_ewma": float(np.expm1(max(0.0, _ewma_log1p(hist_vol, EWMA_LEVEL_ALPHA)))),
                "naive_last": float(hist_vol[-1]),
                "moving_avg_4w": float(np.mean(hist_vol[-4:])),
                "moving_avg_8w": float(np.mean(hist_vol[-8:])),
            }

            for h in range(1, horizon_weeks + 1):
                act_v = s_med[o_idx + h]
                if not np.isnan(act_v):
                    cats_evaluated_views.add(cat_key)
                    interval_records.append(
                        (h, is_sufficient, bool(band_low <= float(act_v) <= band_high), band_rel_width)
                    )
                    for m in models:
                        records_views[m].append((h, float(act_v), pred_v[m], naive_scale_v, is_sufficient))

                act_vol = s_vol[o_idx + h]
                for m in models:
                    records_vol[m].append((h, float(act_vol), pred_vol[m], naive_scale_vol))

    def _summarize_model(rows: list[tuple[int, float, float, float, bool]]) -> dict[str, Any]:
        arr_a = np.array([r[1] for r in rows], dtype=float)
        arr_p = np.array([r[2] for r in rows], dtype=float)
        arr_s = np.array([r[3] for r in rows], dtype=float)
        overall = _compute_forecast_metrics(arr_a, arr_p, arr_s)

        suff_rows = [r for r in rows if r[4]]
        suff_metrics = _compute_forecast_metrics(
            np.array([r[1] for r in suff_rows], dtype=float),
            np.array([r[2] for r in suff_rows], dtype=float),
            np.array([r[3] for r in suff_rows], dtype=float),
        )

        by_horizon: list[dict[str, Any]] = []
        for h in range(1, horizon_weeks + 1):
            hr = [r for r in rows if r[0] == h]
            hm = _compute_forecast_metrics(
                np.array([r[1] for r in hr], dtype=float),
                np.array([r[2] for r in hr], dtype=float),
                np.array([r[3] for r in hr], dtype=float),
            )
            by_horizon.append({"horizon_weeks": h, **hm})

        return {
            "overall": overall,
            "sufficient_cadence_subset": suff_metrics,
            "by_horizon": by_horizon,
        }

    model_summaries = {
        "Trend Scout (Log1p EWMA alpha=0.25)": _summarize_model(records_views["trend_scout_ewma"]),
        "Naive Baseline (Last Observed Week)": _summarize_model(records_views["naive_last"]),
        "4-Week Moving Average Baseline": _summarize_model(records_views["moving_avg_4w"]),
        "8-Week Moving Average Baseline": _summarize_model(records_views["moving_avg_8w"]),
    }

    vol_summaries = {}
    for label, key in (
        ("Trend Scout Volume (Log1p EWMA alpha=0.25)", "trend_scout_ewma"),
        ("Naive Volume (Last Observed Week)", "naive_last"),
        ("4-Week Moving Average Volume", "moving_avg_4w"),
        ("8-Week Moving Average Volume", "moving_avg_8w"),
    ):
        vrows = records_vol[key]
        vol_summaries[label] = _compute_forecast_metrics(
            np.array([r[1] for r in vrows], dtype=float),
            np.array([r[2] for r in vrows], dtype=float),
            np.array([r[3] for r in vrows], dtype=float),
        )

    ewma_mae = model_summaries["Trend Scout (Log1p EWMA alpha=0.25)"]["overall"]["mae"]
    naive_mae = model_summaries["Naive Baseline (Last Observed Week)"]["overall"]["mae"]
    ma4_mae = model_summaries["4-Week Moving Average Baseline"]["overall"]["mae"]
    mae_vs_naive_pct = (
        round(((ewma_mae - naive_mae) / naive_mae) * 100.0, 2) if naive_mae > 0 else 0.0
    )
    mae_vs_ma4_pct = round(((ewma_mae - ma4_mae) / ma4_mae) * 100.0, 2) if ma4_mae > 0 else 0.0

    cats_always_sufficient = sorted(cats_sufficient_views - cats_skipped_insufficient)
    cats_mixed = sorted(cats_sufficient_views & cats_skipped_insufficient)
    cats_always_sparse = sorted(cats_skipped_insufficient - cats_sufficient_views)
    mixed_details = {
        cat: {
            "sufficient_origins": cat_origin_status[cat]["sufficient"],
            "sparse_origins": cat_origin_status[cat]["sparse"],
        }
        for cat in cats_mixed
    }
    mixed_desc = (
        ", ".join(
            f"{c} ({cat_origin_status[c]['sufficient']}/{len(origins)} sufficient, "
            f"{cat_origin_status[c]['sparse']}/{len(origins)} sparse)"
            for c in cats_mixed
        )
        or "none"
    )
    always_sparse_desc = ", ".join(cats_always_sparse) or "none"
    breakdown_summary = (
        f"{len(cats_evaluated_views)} total categories across {len(origins)} origins: "
        f"{len(cats_always_sufficient)} always sufficient, "
        f"{len(cats_mixed)} mixed ({mixed_desc}), "
        f"{len(cats_always_sparse)} always sparse ({always_sparse_desc})."
    )

    total_all = len(interval_records)
    cov_all = sum(1 for r in interval_records if r[2])
    suff_int = [r for r in interval_records if r[1]]
    h1_int = [r for r in interval_records if r[0] == 1]
    cov_all_pct = round((cov_all / total_all) * 100.0, 2) if total_all > 0 else 0.0
    cov_suff_pct = (
        round((sum(1 for r in suff_int if r[2]) / len(suff_int)) * 100.0, 2) if suff_int else 0.0
    )
    cov_h1_pct = (
        round((sum(1 for r in h1_int if r[2]) / len(h1_int)) * 100.0, 2) if h1_int else 0.0
    )
    mean_rel_w = round(float(np.mean([r[3] for r in interval_records])), 3) if interval_records else 0.0

    return {
        "available": True,
        "target_series": "weekly category median_views (non-zero trending weeks) & unique_videos (zero-filled calendar grid)",
        "topic_granularity": "15 YouTube India Trending content categories (not open-ended semantic topics)",
        "method_name": f"Causal Log1p EWMA (alpha={EWMA_LEVEL_ALPHA}, fast/slow trajectory alpha={EWMA_FAST_ALPHA}/{EWMA_SLOW_ALPHA})",
        "forecast_horizon_weeks": horizon_weeks,
        "rolling_origins_count": len(origins),
        "origin_range_utc": {
            "first_origin": all_weeks[origins[0]].isoformat(),
            "last_origin": all_weeks[origins[-1]].isoformat(),
        },
        "categories_evaluated_count": len(cats_evaluated_views),
        "categories_sufficient_cadence_count": len(cats_sufficient_views),
        "categories_always_sufficient_count": len(cats_always_sufficient),
        "categories_mixed_cadence": cats_mixed,
        "mixed_category_origin_counts": mixed_details,
        "categories_always_sparse": cats_always_sparse,
        "categories_sparse_or_insufficient": sorted(cats_skipped_insufficient),
        "category_cadence_breakdown": breakdown_summary,
        "interval_evaluation": {
            "band_type": "uncalibrated_walk_forward_1step_residual_q80",
            "is_conformal_calibrated": False,
            "nominal_quantile_target_pct": 80.0,
            "covered_all": cov_all,
            "total_all": total_all,
            "empirical_coverage_all_pct": cov_all_pct,
            "covered_sufficient": sum(1 for r in suff_int if r[2]),
            "total_sufficient": len(suff_int),
            "empirical_coverage_sufficient_pct": cov_suff_pct,
            "covered_1w": sum(1 for r in h1_int if r[2]),
            "total_1w": len(h1_int),
            "empirical_coverage_1w_pct": cov_h1_pct,
            "mean_relative_width": mean_rel_w,
            "note": (
                f"Uncalibrated walk-forward 1-step residual q80 bands achieve {cov_all_pct:.2f}% "
                f"empirical coverage across N={total_all:,} out-of-time multi-step forecasts "
                f"({cov_h1_pct:.2f}% at +1w); unlike CatBoost's CQR intervals, these bands are NOT "
                "conformal-calibrated."
            ),
        },
        "model_comparisons": model_summaries,
        "volume_comparisons": vol_summaries,
        "mae_delta_vs_naive_pct": mae_vs_naive_pct,
        "mae_delta_vs_ma4_pct": mae_vs_ma4_pct,
        "limitations": [
            "Categories represent 15 YouTube India Trending content categories rather than granular product/keyword topics.",
            (
                "Missing weeks in sparse categories (Pets & Animals: 32/192 weeks, sparse at 39/39 origins; "
                "Category 29: 33/192 weeks, mixed—sufficient at 4/39 origins and sparse at 35/39) reflect "
                "zero trending videos and are flagged insufficient_evidence (neutral 1.00x multiplier) when <4 of the recent 12 weeks are observed."
            ),
            (
                f"Walk-forward q80_log dispersion bands are uncalibrated heuristics (measured out-of-time "
                f"coverage: {cov_all_pct:.2f}% across all +1w..+4w forecasts vs 80% 1-step residual quantile target), "
                "distinct from CatBoost's CQR-calibrated creator prediction intervals."
            ),
            "Rolling-origin weekly evaluation uses strictly completed weeks prior to each origin (no future observations or test-set tuning).",
        ],
    }

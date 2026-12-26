"""Reproducible evaluation script for Milestone 6 strict pre-publication v2 models.

Evaluates:
1. Strict pre-publication v2 model on primary 5-9 day chronological test split.
2. Side-by-side comparison against archived v1.0.0 snapshot (if present).
3. Creator recent-performance baseline (identical non-cold-start test rows).
4. Strict pre-publication LLM baseline (v2.0.0, pending if credentials absent).
5. Narrower 6-8 day target cohort sensitivity check (chronological 70/15/15).

Run:
    cd backend && uv run python -m scripts.evaluate_model
"""
from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import settings
from ml.calibration import (
    compute_empirical_coverage,
    compute_pinball_loss,
    compute_point_metrics,
    compute_quantile_crossing_rate,
)
from ml.creator_audit import evaluate_auditor_real_cohort
from ml.feature_engineering import (
    compute_creator_recent_average_baseline,
    split_chronologically,
)
from ml.llm_baseline import run_llm_baseline_evaluation, select_deterministic_llm_sample
from ml.predictor import QuantilePredictor
from ml.trend_forecasting import evaluate_trend_forecasting
from scripts.train_model import train_and_save_models


def _spearman_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.ptp(y_pred) == 0 or np.ptp(y_true) == 0:
        return 0.0
    corr = spearmanr(y_true, y_pred).statistic
    return round(float(0.0 if np.isnan(corr) else corr), 6)


def _age_band_label(age_days: float) -> str:
    if age_days < 6.0:
        return "5.0-6.0d"
    if age_days < 7.0:
        return "6.0-7.0d"
    return "7.0-9.0d"


def _history_segment_label(prior_posts: int) -> str:
    if prior_posts == 0:
        return "0_prior_posts (cold_start)"
    if prior_posts <= 4:
        return "1_to_4_prior_posts (limited)"
    return "5_plus_prior_posts (stronger)"


def _evaluate_narrower_6_to_8_cohort(full_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate identical strict v2 methodology on the narrower 6.0-8.0 day cohort."""
    sub = full_df.loc[
        (full_df["target_observation_age_days"] >= 6.0)
        & (full_df["target_observation_age_days"] <= 8.0)
    ].copy()
    sub = sub.drop(columns=["split"], errors="ignore")
    split = split_chronologically(sub, timestamp_col="published_at")
    combined = pd.concat([split.train, split.validation, split.test], ignore_index=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        csv_tmp = tmp_dir / "cohort_6_8.csv"
        art_tmp = tmp_dir / "art"
        combined.to_csv(csv_tmp, index=False)
        train_and_save_models(processed_csv=csv_tmp, artifacts_dir=art_tmp, archive_v1=False)

        pred = QuantilePredictor(art_tmp)
        test_preds = pred.predict_frame(split.test)
        y_true = split.test["target_views_7d"].to_numpy(dtype=float)
        p_med = test_preds["predicted_views_median"].to_numpy(dtype=float)
        p_low = test_preds["predicted_views_low"].to_numpy(dtype=float)
        p_high = test_preds["predicted_views_high"].to_numpy(dtype=float)
        pt = compute_point_metrics(y_true, p_med)
        cov = compute_empirical_coverage(y_true, p_low, p_high)

        return {
            "window": "6.0-8.0 days",
            "total_eligible_videos": len(combined),
            "unique_creators": int(combined["creator_id"].nunique()),
            "train_size": len(split.train),
            "validation_size": len(split.validation),
            "test_size": len(split.test),
            "mae": pt["mae"],
            "median_ae": pt["median_ae"],
            "rmse": pt["rmse"],
            "rmsle": pt["rmsle"],
            "r2_log": pt["r2_log"],
            "spearman_rho": _spearman_safe(y_true, p_med),
            "calibrated_coverage_80": round(cov, 4),
            "mean_interval_width_views": round(float(np.mean(p_high - p_low)), 1),
        }


def _load_baseline_snapshots(processed_csv: Path, full_df: pd.DataFrame) -> pd.DataFrame:
    """Load deduplicated historical snapshots for causal baseline evaluation."""
    hist_path = processed_csv.parent / "creator_history_snapshots.csv.gz"
    if hist_path.exists():
        return pd.read_csv(hist_path)
    return full_df.rename(
        columns={
            "target_observed_at": "observed_at",
            "target_views_7d": "view_count",
        }
    )[["video_id", "creator_id", "published_at", "observed_at", "view_count"]].copy()


def _build_recent_average_comparison(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    cat_test_pred: np.ndarray,
    snapshots_df: pd.DataFrame,
    cat_all_metrics: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute fair apples-to-apples CatBoost vs Creator Recent Average comparison."""
    recent_df = compute_creator_recent_average_baseline(
        snapshots_df=snapshots_df,
        targets_df=test_df,
        window_size=5,
        min_age_days=5.0,
        max_age_days=9.0,
        ideal_age_days=7.0,
    )
    avail_mask = recent_df["baseline_available"].to_numpy(dtype=bool)
    common_n = int(avail_mask.sum())
    total_n = len(test_df)
    unavail_n = int(total_n - common_n)
    no_snap_n = int((recent_df["baseline_exclusion_reason"] == "no_prior_observed_posts").sum())
    no_win_n = int(
        (recent_df["baseline_exclusion_reason"] == "prior_snapshots_lack_observable_5_to_9d_outcome").sum()
    )
    cov_pct = round((common_n / max(total_n, 1)) * 100.0, 2)

    y_common = y_test[avail_mask]
    base_preds = recent_df.loc[avail_mask, "baseline_predicted_views"].to_numpy(dtype=float)
    cat_common_preds = cat_test_pred[avail_mask]

    baseline_metrics = {
        **compute_point_metrics(y_common, base_preds),
        "spearman_rho": _spearman_safe(y_common, base_preds),
        "sample_size": common_n,
    }
    cat_common_metrics = {
        **compute_point_metrics(y_common, cat_common_preds),
        "spearman_rho": _spearman_safe(y_common, cat_common_preds),
        "sample_size": common_n,
    }

    mae_diff = round(float(cat_common_metrics["mae"] - baseline_metrics["mae"]), 2)
    med_ae_diff = round(float(cat_common_metrics["median_ae"] - baseline_metrics["median_ae"]), 2)
    rmsle_diff = round(float(cat_common_metrics["rmsle"] - baseline_metrics["rmsle"]), 6)
    r2_log_diff = round(float(cat_common_metrics["r2_log"] - baseline_metrics["r2_log"]), 6)
    spearman_diff = round(
        float(cat_common_metrics["spearman_rho"] - baseline_metrics["spearman_rho"]), 6
    )

    hist_dist = {
        str(k): int((recent_df["baseline_history_post_count"] == k).sum()) for k in range(6)
    }

    cat_better_metrics: list[str] = []
    base_better_metrics: list[str] = []
    if mae_diff < 0:
        cat_better_metrics.append("MAE")
    elif mae_diff > 0:
        base_better_metrics.append("MAE")
    if rmsle_diff < 0:
        cat_better_metrics.append("RMSLE")
    elif rmsle_diff > 0:
        base_better_metrics.append("RMSLE")
    if r2_log_diff > 0:
        cat_better_metrics.append("log R²")
    elif r2_log_diff < 0:
        base_better_metrics.append("log R²")
    if spearman_diff > 0:
        cat_better_metrics.append("Spearman ρ")
    elif spearman_diff < 0:
        base_better_metrics.append("Spearman ρ")

    cat_clause = (
        f"CatBoost leads on {', '.join(cat_better_metrics)}"
        if cat_better_metrics
        else f"CatBoost achieves a lower Median AE ({cat_common_metrics['median_ae']:,.0f} vs {baseline_metrics['median_ae']:,.0f})"
    )
    if cat_better_metrics and med_ae_diff < 0:
        cat_clause += f" and lower Median AE ({cat_common_metrics['median_ae']:,.0f} vs {baseline_metrics['median_ae']:,.0f})"

    honest_takeaway = (
        f"On the shared {common_n:,}-post evaluation subset ({cov_pct:.2f}% of the {total_n:,} test posts), "
        f"the non-ML Creator Recent Average outperforms CatBoost Strict v2 on "
        f"{', '.join(base_better_metrics) if base_better_metrics else 'no primary aggregate metrics'}, while "
        f"{cat_clause}. "
        f"Crucially, CatBoost also predicts across all {total_n:,} test posts (100% coverage, including "
        f"{unavail_n} posts without observable prior 5-9d outcomes) and outputs CQR-calibrated P10-P90 intervals."
    )

    payload = {
        "baseline_name": "Creator Recent 5-Post Average (5-9d Target Window)",
        "window_size": 5,
        "target_window_days": "5.0-9.0 days post-publication (closest observed snapshot to day 7.0)",
        "observability_cutoff_policy": (
            "Same creator only, target post excluded, both snapshot published_at and conservative "
            "effective_observed_at (date-only 00:00:00Z clamped to 23:59:59Z) <= target.published_at."
        ),
        "methodology_summary": (
            "Arithmetic mean of the same creator's up to 5 most recent eligible historical posts whose "
            "5-9 day post-publication view outcome was already observable on or before the target post's "
            "publication timestamp. Marked unavailable when 0 eligible prior outcomes exist (no global fill)."
        ),
        "total_test_samples": total_n,
        "common_sample_size": common_n,
        "unavailable_sample_size": unavail_n,
        "unavailable_cold_start_no_snapshots": no_snap_n,
        "unavailable_no_observable_5_to_9d_outcome": no_win_n,
        "baseline_coverage_pct": cov_pct,
        "covered_creators_count": int(test_df.loc[avail_mask, "creator_id"].nunique()),
        "total_test_creators_count": int(test_df["creator_id"].nunique()),
        "history_post_count_distribution": hist_dist,
        "catboost_all_test": {
            "mae": cat_all_metrics["mae"],
            "median_ae": cat_all_metrics["median_ae"],
            "rmse": cat_all_metrics["rmse"],
            "rmsle": cat_all_metrics["rmsle"],
            "r2": cat_all_metrics["r2"],
            "r2_log": cat_all_metrics["r2_log"],
            "mape_pct": cat_all_metrics["mape_pct"],
            "spearman_rho": cat_all_metrics["spearman_rho"],
            "sample_size": total_n,
        },
        "catboost_common_subset": cat_common_metrics,
        "recent_average_baseline": baseline_metrics,
        "metric_deltas_catboost_minus_baseline": {
            "mae_diff": mae_diff,
            "median_ae_diff": med_ae_diff,
            "rmsle_diff": rmsle_diff,
            "r2_log_diff": r2_log_diff,
            "spearman_diff": spearman_diff,
        },
        "honest_takeaway": honest_takeaway,
    }
    return payload, recent_df


def evaluate_models(
    processed_csv: Path | None = None,
    artifacts_dir: Path | None = None,
    docs_dir: Path | None = None,
    llm_max_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate trained strict CatBoost v2 quantile models and baselines."""
    processed_csv = processed_csv or (settings.data_dir / "processed" / "post_training_data.csv")
    artifacts_dir = artifacts_dir or settings.model_artifacts_dir
    docs_dir = docs_dir or (Path(__file__).resolve().parent.parent.parent / "docs")

    df = pd.read_csv(processed_csv)
    train_df = df.loc[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df.loc[df["split"] == "validation"].copy().reset_index(drop=True)
    test_df = df.loc[df["split"] == "test"].copy().reset_index(drop=True)

    predictor = QuantilePredictor(artifacts_dir)
    predictor.load()

    calibration_cfg = json.loads((artifacts_dir / "calibration_config.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((artifacts_dir / "model_config.json").read_text(encoding="utf-8"))
    feature_importance = json.loads((artifacts_dir / "feature_importance.json").read_text(encoding="utf-8"))

    val_preds = predictor.predict_frame(val_df)
    test_preds = predictor.predict_frame(test_df)

    y_test = test_df["target_views_7d"].to_numpy(dtype=float)
    y_test_log = np.log1p(y_test)

    pred_low = test_preds["predicted_views_low"].to_numpy(dtype=float)
    pred_med = test_preds["predicted_views_median"].to_numpy(dtype=float)
    pred_high = test_preds["predicted_views_high"].to_numpy(dtype=float)
    raw_low = test_preds["raw_views_low"].to_numpy(dtype=float)
    raw_high = test_preds["raw_views_high"].to_numpy(dtype=float)

    test_point = compute_point_metrics(y_test, pred_med)
    test_point["spearman_rho"] = _spearman_safe(y_test, pred_med)

    test_crossing_rate = compute_quantile_crossing_rate(
        test_preds["raw_p10_log"].to_numpy(),
        test_preds["raw_p50_log"].to_numpy(),
        test_preds["raw_p90_log"].to_numpy(),
    )
    raw_test_cov = compute_empirical_coverage(y_test, raw_low, raw_high)
    cal_test_cov = compute_empirical_coverage(y_test, pred_low, pred_high)
    cal_widths = pred_high - pred_low
    raw_widths = raw_high - raw_low

    pinball_views = {
        "p10": round(compute_pinball_loss(y_test, pred_low, 0.1), 2),
        "p50": round(compute_pinball_loss(y_test, pred_med, 0.5), 2),
        "p90": round(compute_pinball_loss(y_test, pred_high, 0.9), 2),
    }
    pinball_log = {
        "p10": round(compute_pinball_loss(y_test_log, test_preds["cal_p10_log"].to_numpy(), 0.1), 6),
        "p50": round(compute_pinball_loss(y_test_log, test_preds["cal_p50_log"].to_numpy(), 0.5), 6),
        "p90": round(compute_pinball_loss(y_test_log, test_preds["cal_p90_log"].to_numpy(), 0.9), 6),
    }

    # Baseline A: Causal Creator Recent 5-Post Average (respecting 5-9d target window)
    snapshots_df = _load_baseline_snapshots(processed_csv, df)
    recent_avg_comparison, _ = _build_recent_average_comparison(
        test_df=test_df,
        y_test=y_test,
        cat_test_pred=pred_med,
        snapshots_df=snapshots_df,
        cat_all_metrics=test_point,
    )
    catboost_on_common_metrics = recent_avg_comparison["catboost_common_subset"]
    recent_avg_metrics = recent_avg_comparison["recent_average_baseline"]

    # Reference baseline (any snapshot age prior median from feature kernel)
    hist_mask = test_df["prev_5_median_views"].notna().to_numpy()
    y_hist = y_test[hist_mask]
    recent_any_age_med_pred = test_df.loc[hist_mask, "prev_5_median_views"].to_numpy(dtype=float)
    recent_any_age_metrics = {
        **compute_point_metrics(y_hist, recent_any_age_med_pred),
        "spearman_rho": _spearman_safe(y_hist, recent_any_age_med_pred),
        "sample_size": int(hist_mask.sum()),
    }

    # Baseline B: Strict Pre-Publication LLM Baseline (defaults to full chronological test split N=1,207)
    llm_sample_df = select_deterministic_llm_sample(test_df, max_samples=llm_max_samples, seed=42)
    llm_sample_preds_cat = predictor.predict_frame(llm_sample_df)
    llm_cat_med_arr = llm_sample_preds_cat["predicted_views_median"].to_numpy(dtype=float)
    y_llm_sub = llm_sample_df["target_views_7d"].to_numpy(dtype=float)
    total_test_n = len(test_df)

    cat_llm_scope_metrics = {
        **compute_point_metrics(y_llm_sub, llm_cat_med_arr),
        "spearman_rho": _spearman_safe(y_llm_sub, llm_cat_med_arr),
        "sample_size": len(llm_sample_df),
        "coverage_pct": round((len(llm_sample_df) / max(total_test_n, 1)) * 100.0, 2),
    }

    llm_recent_df = compute_creator_recent_average_baseline(snapshots_df, llm_sample_df, window_size=5)
    llm_hist_mask = llm_recent_df["baseline_available"].to_numpy(dtype=bool)
    llm_recent_preds_all = llm_recent_df["baseline_predicted_views"].to_numpy(dtype=float)
    recent_llm_scope_metrics = (
        {
            **compute_point_metrics(y_llm_sub[llm_hist_mask], llm_recent_preds_all[llm_hist_mask]),
            "spearman_rho": _spearman_safe(y_llm_sub[llm_hist_mask], llm_recent_preds_all[llm_hist_mask]),
            "sample_size": int(llm_hist_mask.sum()),
            "coverage_pct": round((int(llm_hist_mask.sum()) / max(total_test_n, 1)) * 100.0, 2),
        }
        if np.any(llm_hist_mask)
        else {
            "mae": 0.0,
            "median_ae": 0.0,
            "rmse": 0.0,
            "rmsle": 0.0,
            "r2": 0.0,
            "r2_log": 0.0,
            "mape_pct": 0.0,
            "spearman_rho": 0.0,
            "sample_size": 0,
            "coverage_pct": 0.0,
        }
    )

    llm_record = run_llm_baseline_evaluation(
        llm_sample_df,
        settings=settings,
        cache_path=artifacts_dir / "llm_baseline_cache.json",
    )

    cat_all_test_ref = {
        **recent_avg_comparison["catboost_all_test"],
        "coverage_pct": 100.0,
    }
    recent_avg_ref = {
        **recent_avg_comparison["recent_average_baseline"],
        "coverage_pct": recent_avg_comparison["baseline_coverage_pct"],
    }

    common_all_three: dict[str, Any] | None = None
    if llm_record["status"] in {"completed", "partial"} and llm_record["predictions"]:
        pred_by_vid = {
            str(p["video_id"]): float(p["predicted_views"]) for p in llm_record["predictions"]
        }
        valid_mask = llm_sample_df["video_id"].astype(str).isin(pred_by_vid).to_numpy()
        valid_vids = llm_sample_df.loc[valid_mask, "video_id"].astype(str).tolist()
        llm_y_true = y_llm_sub[valid_mask]
        llm_y_pred = np.array([pred_by_vid[vid] for vid in valid_vids], dtype=float)
        valid_n = int(valid_mask.sum())
        valid_cov_pct = round((valid_n / max(total_test_n, 1)) * 100.0, 2)

        llm_record["metrics"] = {
            **compute_point_metrics(llm_y_true, llm_y_pred),
            "spearman_rho": _spearman_safe(llm_y_true, llm_y_pred),
            "sample_size": valid_n,
            "coverage_pct": valid_cov_pct,
        }
        cat_llm_sub_metrics = {
            **compute_point_metrics(llm_y_true, llm_cat_med_arr[valid_mask]),
            "spearman_rho": _spearman_safe(llm_y_true, llm_cat_med_arr[valid_mask]),
            "sample_size": valid_n,
            "coverage_pct": valid_cov_pct,
        }

        common_3_mask = valid_mask & llm_hist_mask
        common_3_n = int(common_3_mask.sum())
        if common_3_n > 0:
            common_3_cov_pct = round((common_3_n / max(total_test_n, 1)) * 100.0, 2)
            common_vids = llm_sample_df.loc[common_3_mask, "video_id"].astype(str).tolist()
            y_3 = y_llm_sub[common_3_mask]
            cat_3 = llm_cat_med_arr[common_3_mask]
            ra_3 = llm_recent_preds_all[common_3_mask]
            llm_3 = np.array([pred_by_vid[vid] for vid in common_vids], dtype=float)
            recent_llm_sub_metrics = {
                **compute_point_metrics(y_3, ra_3),
                "spearman_rho": _spearman_safe(y_3, ra_3),
                "sample_size": common_3_n,
                "coverage_pct": common_3_cov_pct,
            }
            common_all_three = {
                "sample_size": common_3_n,
                "coverage_pct": common_3_cov_pct,
                "catboost": {
                    **compute_point_metrics(y_3, cat_3),
                    "spearman_rho": _spearman_safe(y_3, cat_3),
                    "sample_size": common_3_n,
                    "coverage_pct": common_3_cov_pct,
                },
                "recent_average": recent_llm_sub_metrics,
                "llm": {
                    **compute_point_metrics(y_3, llm_3),
                    "spearman_rho": _spearman_safe(y_3, llm_3),
                    "sample_size": common_3_n,
                    "coverage_pct": common_3_cov_pct,
                },
            }
        else:
            recent_llm_sub_metrics = recent_llm_scope_metrics
    else:
        llm_record["metrics"] = None
        cat_llm_sub_metrics = cat_llm_scope_metrics
        recent_llm_sub_metrics = recent_llm_scope_metrics

    # Segment evaluations
    eval_frame = test_df.copy()
    eval_frame["pred_low"] = pred_low
    eval_frame["pred_med"] = pred_med
    eval_frame["pred_high"] = pred_high
    eval_frame["covered"] = (eval_frame["target_views_7d"] >= pred_low) & (eval_frame["target_views_7d"] <= pred_high)
    eval_frame["age_band"] = eval_frame["target_observation_age_days"].map(_age_band_label)
    eval_frame["history_segment"] = eval_frame["prior_post_count"].map(_history_segment_label)

    coverage_by_age: list[dict[str, Any]] = []
    for band, grp in eval_frame.groupby("age_band", sort=True):
        pt = compute_point_metrics(grp["target_views_7d"].to_numpy(), grp["pred_med"].to_numpy())
        coverage_by_age.append(
            {
                "age_band": band,
                "sample_size": len(grp),
                "empirical_coverage": round(float(grp["covered"].mean()), 4),
                "mean_interval_width": round(float((grp["pred_high"] - grp["pred_low"]).mean()), 1),
                "mae": pt["mae"],
                "rmsle": pt["rmsle"],
            }
        )

    segment_by_history: list[dict[str, Any]] = []
    for seg, grp in eval_frame.groupby("history_segment", sort=True):
        pt = compute_point_metrics(grp["target_views_7d"].to_numpy(), grp["pred_med"].to_numpy())
        segment_by_history.append(
            {
                "segment": seg,
                "sample_size": len(grp),
                "empirical_coverage": round(float(grp["covered"].mean()), 4),
                "mae": pt["mae"],
                "median_ae": pt["median_ae"],
                "rmsle": pt["rmsle"],
                "spearman_rho": _spearman_safe(grp["target_views_7d"].to_numpy(), grp["pred_med"].to_numpy()),
            }
        )

    segment_by_category: list[dict[str, Any]] = []
    for cat_name, grp in eval_frame.groupby("category_name", sort=True):
        if len(grp) < 15:
            continue
        pt = compute_point_metrics(grp["target_views_7d"].to_numpy(), grp["pred_med"].to_numpy())
        segment_by_category.append(
            {
                "category_name": cat_name,
                "sample_size": len(grp),
                "empirical_coverage": round(float(grp["covered"].mean()), 4),
                "mae": pt["mae"],
                "median_ae": pt["median_ae"],
                "rmsle": pt["rmsle"],
            }
        )
    segment_by_category.sort(key=lambda x: -x["sample_size"])

    val_pt = compute_point_metrics(
        val_df["target_views_7d"].to_numpy(dtype=float),
        val_preds["predicted_views_median"].to_numpy(dtype=float),
    )

    model_comparisons = [
        {
            "model_name": "CatBoost Strict v2 (P50, All Test)",
            "split": "chronological_test",
            "mae": test_point["mae"],
            "rmse": test_point["rmse"],
            "mape_pct": test_point["mape_pct"],
            "median_ae": test_point["median_ae"],
            "rmsle": test_point["rmsle"],
            "r2": test_point["r2"],
            "r2_log": test_point["r2_log"],
            "spearman_rho": test_point["spearman_rho"],
            "sample_size": len(test_df),
            "notes": "Strict pre-publication 25 features only (no target title/tags/hour/category).",
        },
        {
            "model_name": "CatBoost Strict v2 (P50, Common Subset)",
            "split": "chronological_test",
            "mae": catboost_on_common_metrics["mae"],
            "rmse": catboost_on_common_metrics["rmse"],
            "mape_pct": catboost_on_common_metrics["mape_pct"],
            "median_ae": catboost_on_common_metrics["median_ae"],
            "rmsle": catboost_on_common_metrics["rmsle"],
            "r2": catboost_on_common_metrics["r2"],
            "r2_log": catboost_on_common_metrics["r2_log"],
            "spearman_rho": catboost_on_common_metrics["spearman_rho"],
            "sample_size": catboost_on_common_metrics["sample_size"],
            "notes": f"Evaluated on identical {recent_avg_comparison['common_sample_size']:,} test rows with >=1 observable prior 5-9d post outcome.",
        },
        {
            "model_name": "Baseline A: Creator Recent 5-Post Average (5-9d Target Window)",
            "split": "chronological_test",
            "mae": recent_avg_metrics["mae"],
            "rmse": recent_avg_metrics["rmse"],
            "mape_pct": recent_avg_metrics["mape_pct"],
            "median_ae": recent_avg_metrics["median_ae"],
            "rmsle": recent_avg_metrics["rmsle"],
            "r2": recent_avg_metrics["r2"],
            "r2_log": recent_avg_metrics["r2_log"],
            "spearman_rho": recent_avg_metrics["spearman_rho"],
            "sample_size": recent_avg_metrics["sample_size"],
            "notes": (
                f"Coverage {recent_avg_comparison['baseline_coverage_pct']:.2f}% ({recent_avg_comparison['common_sample_size']:,}/{recent_avg_comparison['total_test_samples']:,}); "
                f"excludes {recent_avg_comparison['unavailable_sample_size']} rows ({recent_avg_comparison['unavailable_cold_start_no_snapshots']} cold-start, "
                f"{recent_avg_comparison['unavailable_no_observable_5_to_9d_outcome']} lacking observable 5-9d prior outcome)."
            ),
        },
        {
            "model_name": "Reference: Creator Prior 5-Post Median (Any Snapshot Age)",
            "split": "chronological_test",
            "mae": recent_any_age_metrics["mae"],
            "rmse": recent_any_age_metrics["rmse"],
            "mape_pct": recent_any_age_metrics["mape_pct"],
            "median_ae": recent_any_age_metrics["median_ae"],
            "rmsle": recent_any_age_metrics["rmsle"],
            "r2": recent_any_age_metrics["r2"],
            "r2_log": recent_any_age_metrics["r2_log"],
            "spearman_rho": recent_any_age_metrics["spearman_rho"],
            "sample_size": recent_any_age_metrics["sample_size"],
            "notes": "Non-window-filtered snapshot median (mixes early day 0-4 snapshots with 5-9d outcomes; kept for continuity).",
        },
        {
            "model_name": "CatBoost Strict v2 (P50, Validation)",
            "split": "validation",
            "mae": val_pt["mae"],
            "rmse": val_pt["rmse"],
            "mape_pct": val_pt["mape_pct"],
            "median_ae": val_pt["median_ae"],
            "rmsle": val_pt["rmsle"],
            "r2": val_pt["r2"],
            "r2_log": val_pt["r2_log"],
            "spearman_rho": _spearman_safe(
                val_df["target_views_7d"].to_numpy(dtype=float),
                val_preds["predicted_views_median"].to_numpy(dtype=float),
            ),
            "sample_size": len(val_df),
            "notes": "Calibration split (not used for training).",
        },
    ]

    if llm_record.get("metrics"):
        lm = llm_record["metrics"]
        model_comparisons.append(
            {
                "model_name": f"Baseline B: LLM Zero-Shot ({llm_record['provider']}:{llm_record['model_id']})",
                "split": "chronological_test",
                "mae": lm["mae"],
                "rmse": lm["rmse"],
                "mape_pct": lm["mape_pct"],
                "median_ae": lm["median_ae"],
                "rmsle": lm["rmsle"],
                "r2": lm["r2"],
                "r2_log": lm["r2_log"],
                "spearman_rho": lm["spearman_rho"],
                "sample_size": lm["sample_size"],
                "notes": (
                    f"Coverage {llm_record['coverage_pct']:.2f}% ({llm_record['valid_prediction_count']:,}/"
                    f"{llm_record['total_test_samples']:,}); prompt={llm_record['prompt_version']}."
                ),
            }
        )

    v1_snap_path = artifacts_dir / "v1_evaluation_snapshot.json"
    v1_comparison: dict[str, Any] | None = None
    if v1_snap_path.exists():
        v1_data = json.loads(v1_snap_path.read_text(encoding="utf-8"))
        v1_all = next((m for m in v1_data.get("model_comparisons", []) if "All Test" in m["model_name"]), None)
        v1_cal = v1_data.get("calibration")
        if v1_all:
            v1_comparison = {
                "v1_model_version": v1_data.get("model_version", "catboost_quantile_cqr_v1.0.0"),
                "v1_all_test": v1_all,
                "v1_calibration": v1_cal,
                "delta_v2_minus_v1": {
                    "mae_diff": round(test_point["mae"] - float(v1_all["mae"]), 2),
                    "rmsle_diff": round(test_point["rmsle"] - float(v1_all["rmsle"]), 6),
                    "r2_log_diff": round(test_point["r2_log"] - float(v1_all["r2_log"]), 6),
                    "spearman_diff": round(test_point["spearman_rho"] - float(v1_all["spearman_rho"]), 6),
                },
            }

    trend_eval = evaluate_trend_forecasting(processed_csv.parent / "weekly_topic_data.csv")
    auditor_eval = evaluate_auditor_real_cohort(processed_csv.parent)
    cohort_6_8 = _evaluate_narrower_6_to_8_cohort(df)

    evaluation_payload = {
        "available": True,
        "status": "trained",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "model_version": model_cfg["model_version"],
        "target_definition": "near-seven-day observed views (5.0-9.0 days post-publication; median age 5.77d)",
        "dataset_period": "2020-08-12 to 2024-04-15 UTC (India YouTube Trending Cohort)",
        "train_size": len(train_df),
        "validation_size": len(val_df),
        "test_size": len(test_df),
        "model_comparisons": model_comparisons,
        "recent_average_comparison": recent_avg_comparison,
        "v1_vs_v2_comparison": v1_comparison,
        "cohort_sensitivity_6_to_8d": cohort_6_8,
        "calibration": {
            "nominal_coverage": calibration_cfg["nominal_coverage"],
            "empirical_coverage": round(cal_test_cov, 6),
            "raw_empirical_coverage": round(raw_test_cov, 6),
            "val_raw_coverage": calibration_cfg["raw_val_coverage"],
            "val_calibrated_coverage": calibration_cfg["calibrated_val_coverage"],
            "q_hat_log": calibration_cfg["q_hat_log"],
            "mean_interval_width_views": round(float(np.mean(cal_widths)), 2),
            "median_interval_width_views": round(float(np.median(cal_widths)), 2),
            "raw_mean_interval_width_views": round(float(np.mean(raw_widths)), 2),
            "quantile_crossing_rate_test": round(test_crossing_rate, 6),
            "quantile_crossing_rate_val": calibration_cfg["val_quantile_crossing_rate"],
            "pinball_loss_lower": pinball_views["p10"],
            "pinball_loss_median": pinball_views["p50"],
            "pinball_loss_upper": pinball_views["p90"],
            "pinball_loss_log": pinball_log,
            "sample_size": len(test_df),
        },
        "llm_baseline": {
            **{k: v for k, v in llm_record.items() if k != "predictions"},
            "catboost_all_test": cat_all_test_ref,
            "recent_average_reference": recent_avg_ref,
            "catboost_on_llm_subset": cat_llm_sub_metrics,
            "recent_baseline_on_llm_subset": recent_llm_sub_metrics,
            "common_all_three": common_all_three,
            "prediction_count": len(llm_record.get("predictions", [])),
        },
        "trend_evaluation": trend_eval,
        "auditor_evaluation": auditor_eval,
        "segment_evaluation": {
            "by_target_age_band": coverage_by_age,
            "by_history_sufficiency": segment_by_history,
            "by_category_top": segment_by_category,
        },
        "portfolio_backtest": [],
        "feature_importance": feature_importance,
        "limitations": [
            "Strict pre-publication constraint: v2 removes all target-post title, tag, description, assigned category, and publish-hour features (retained only in archived v1 comparison), which can reduce point accuracy while guaranteeing valid pre-publication forecasting.",
            "Trending-list selection bias: dataset only observes videos that appeared on YouTube India trending lists.",
            "Near-seven-day age spread: eligible snapshots span 5.0–9.0 days (median 5.77 days) rather than an exact 168-hour mark.",
            "Temporal shift caveat: conformalized quantile calibration is fit on 2022–2023 validation data and evaluated on 2023–2024 test data; coverage under future regime shifts is empirical, not guaranteed.",
            "Cold-start uncertainty: 51 test videos (4.2%) have 0 prior observed posts in the cohort and rely on global priors.",
        ],
        "message": "Evaluated strict pre-publication CatBoost v2 P10/P50/P90 CQR models on untouched chronological test split.",
    }

    (artifacts_dir / "evaluation.json").write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")
    (artifacts_dir / "llm_baseline_sample_ids.json").write_text(
        json.dumps(llm_record["test_sample_ids"], indent=2), encoding="utf-8"
    )
    if docs_dir is not None:
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "EVALUATION.md").write_text(
            render_evaluation_markdown(evaluation_payload), encoding="utf-8"
        )
        (docs_dir / "STRICT_MODEL_EVALUATION.md").write_text(
            render_strict_evaluation_markdown(evaluation_payload), encoding="utf-8"
        )
        (docs_dir / "LLM_BASELINE.md").write_text(
            render_llm_baseline_markdown(evaluation_payload["llm_baseline"]), encoding="utf-8"
        )
    return evaluation_payload


def render_evaluation_markdown(ev: dict[str, Any]) -> str:
    cal = ev["calibration"]
    rac = ev.get("recent_average_comparison", {})
    comp_rows = "\n".join(
        f"| {m['model_name']} | {m['split']} | {m['sample_size']:,} | {m['mae']:,.0f} | {m['median_ae']:,.0f} | {m['rmse']:,.0f} | {m['rmsle']:.4f} | {m['r2_log']:.4f} | {m['spearman_rho']:.4f} |"
        for m in ev["model_comparisons"]
    )
    fi_rows = "\n".join(
        f"| {f['feature_name']} | {f['importance']:.4f} |" for f in ev["feature_importance"][:12]
    )
    rac_section = ""
    if rac:
        cb_all = rac["catboost_all_test"]
        cb_sub = rac["catboost_common_subset"]
        ra = rac["recent_average_baseline"]
        rac_section = f"""
## 1b. Does AI Outperform a Creator's Own Recent Average?
- **Baseline Definition**: {rac['baseline_name']} — {rac['methodology_summary']}
- **Observability Cutoff**: {rac['observability_cutoff_policy']}
- **Coverage**: `{rac['common_sample_size']:,} / {rac['total_test_samples']:,}` (`{rac['baseline_coverage_pct']:.2f}%`) across `{rac['covered_creators_count']}` of `{rac['total_test_creators_count']}` unique test creators (`{rac['unavailable_sample_size']}` unavailable: `{rac['unavailable_cold_start_no_snapshots']}` with 0 prior trending snapshots, `{rac['unavailable_no_observable_5_to_9d_outcome']}` with prior snapshots lacking an observable 5-9d outcome at prediction cutoff).

| Population & Model | N | Coverage | MAE (views) | Median AE | RMSLE | R² (log) | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost Strict v2 (All Test) | {cb_all['sample_size']:,} | 100.00% | {cb_all['mae']:,.0f} | {cb_all['median_ae']:,.0f} | {cb_all['rmsle']:.4f} | {cb_all['r2_log']:.4f} | {cb_all['spearman_rho']:.4f} |
| CatBoost Strict v2 (Common Subset) | {cb_sub['sample_size']:,} | {rac['baseline_coverage_pct']:.2f}% | {cb_sub['mae']:,.0f} | {cb_sub['median_ae']:,.0f} | {cb_sub['rmsle']:.4f} | {cb_sub['r2_log']:.4f} | {cb_sub['spearman_rho']:.4f} |
| Creator Recent 5-Post Average (5-9d) | {ra['sample_size']:,} | {rac['baseline_coverage_pct']:.2f}% | {ra['mae']:,.0f} | {ra['median_ae']:,.0f} | {ra['rmsle']:.4f} | {ra['r2_log']:.4f} | {ra['spearman_rho']:.4f} |

- **Interpretation**: {rac['honest_takeaway']}
"""
    return f"""# Model Evaluation Report — SPEND IT RIGHT ({ev["model_version"]})

- **Model Version**: `{ev["model_version"]}`
- **Target**: {ev["target_definition"]}
- **Cohort**: {ev["dataset_period"]}
- **Chronological Split Counts**: Train `{ev["train_size"]:,}` / Validation `{ev["validation_size"]:,}` / Test `{ev["test_size"]:,}`

## 1. Strict Model & Baseline Comparison
| Model | Split | N | MAE (views) | Median AE | RMSE (views) | RMSLE | R² (log) | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{comp_rows}
{rac_section}
## 2. Prediction Interval Calibration (Target Nominal 80% via CQR)
- **Raw Test Coverage**: `{cal["raw_empirical_coverage"]*100:.2f}%` → **Calibrated Test Coverage**: `{cal["empirical_coverage"]*100:.2f}%` (`q_hat_log = {cal["q_hat_log"]:.6f}`)
- **Mean / Median Width**: `{cal["mean_interval_width_views"]:,.0f}` / `{cal["median_interval_width_views"]:,.0f}` views
- **Quantile Crossing Rate**: Test `{cal["quantile_crossing_rate_test"]*100:.2f}%`, Validation `{cal["quantile_crossing_rate_val"]*100:.2f}%`
- **Test Pinball Loss (views)**: P10 `{cal["pinball_loss_lower"]:,.1f}` | P50 `{cal["pinball_loss_median"]:,.1f}` | P90 `{cal["pinball_loss_upper"]:,.1f}`

## 3. Top Feature Importances (P50 Strict v2)
| Feature | Importance |
|---|---:|
{fi_rows}

## 4. Limitations
""" + "\n".join(f"- {lim}" for lim in ev["limitations"]) + """

## 5. Portfolio Comparison Baseline: Reach Proxy vs. Most-Followed Creators
- **Subscriber Baseline Status**: `subscriber_baseline_available = false` (`IN_youtube_trending_data.csv` contains zero subscriber/follower columns across all snapshots; fixing gzip decompression recovered `34/36` (`94.4%`) pilot Wayback counts in `subscriber_recovery_audit.json`, but `41.7%–50.0%` `>180d` staleness on random active Indian channels in late-2023/Feb-2024 cutoffs, `Spearman(subs, views)=0.6557`, and Archive.org `[Errno 61]` sequential rate limits prevent unbiased `2,072`-creator recovery).
- **Retained Comparison Baseline**: **`Top Historical Reach (Proxy)`** — ranks eligible creators (`>= 3` prior posts, `<= 180d` lookback, constrained by `50%` single-creator cap and simulated INR CPM fees) strictly by pre-cutoff historical median views (`prev_all_median_views <= t_cut`). Never mislabeled as *Most Followed Creators*.
- **Exploratory 6-Window Outcomes (`portfolio_backtest.json`)**: Production Knapsack achieves `25,390.2` vs. `61,030.8` V/₹1K (`-58.40%`) at `₹10,00,000` (`11/107` observed vs. `5/18` proxy) and `26,395.7` vs. `48,611.5` V/₹1K (`-45.70%`) at `₹6,00,000` (`9/68` vs. `5/16`). Both metrics reflect sparse trending-list observation coverage rather than non-trending uploads.
""" + _render_trend_eval_section(ev.get("trend_evaluation")) + _render_auditor_eval_section(ev.get("auditor_evaluation"))


def _render_auditor_eval_section(ae: dict[str, Any] | None) -> str:
    if not ae or not ae.get("available"):
        return ""
    trust_rows = "\n".join(
        f"| {k} | {v:,} |" for k, v in ae.get("trust_classification_counts", {}).items()
    )
    sig_rows = "\n".join(
        f"| {k} | {v:,} |" for k, v in ae.get("review_signal_counts", {}).items()
    )
    return f"""
## 7. Campaign Auditor Real-Cohort Descriptive Audit (No Ground-Truth Fraud Labels)
- **Methodology**: Deterministic, strictly pre-cutoff statistical trust checks (peer-group MAD modified Z-scores with minimum peer `N >= {ae['min_peer_group_size']}` and global cohort fallback, creator-relative 5-post vs all-history view shifts, dispersion/skew, and record consistency) paired with metadata-based category/constraint suitability. **`used_trained_ml_classifier = false`**.
- **Ground-Truth Limitation**: `ground_truth_labels_available = false`. No supervised fraud/manipulation or brand-safety labels exist in `IN_youtube_trending_data.csv`; precision/recall/F1 are intentionally NOT fabricated.
- **Evaluated Active Cohort (`<= {ae['cutoff_utc'][:10]}`)**: `{ae['cohort_evaluated_count']:,}` creators (`>= 1` prior post in 240d); `review_recommended` rate `{ae['review_recommended_rate_pct']:.2f}%`, `insufficient_evidence` rate `{ae['insufficient_evidence_rate_pct']:.2f}%`, global fallback used for `{ae['peer_fallback_creator_count']}` creator(s).

| Trust Classification | Creators |
|---|---:|
{trust_rows}

| Review Signal Triggered | Creators Flagged |
|---|---:|
{sig_rows}
"""


def _render_trend_eval_section(te: dict[str, Any] | None) -> str:
    if not te or not te.get("available"):
        return ""
    rows = "\n".join(
        f"| {name} | {m['overall']['sample_size']:,} | {m['overall']['mae']:,.1f} | {m['overall']['rmse']:,.1f} | {m['overall']['smape_pct']:.2f}% | {m['overall']['mase']:.4f} |"
        for name, m in te["model_comparisons"].items()
    )
    h_rows = "\n".join(
        f"| +{h['horizon_weeks']}w | {h['sample_size']:,} | {h['mae']:,.1f} | {h['rmse']:,.1f} | {h['smape_pct']:.2f}% | {h['mase']:.4f} |"
        for h in te["model_comparisons"]["Trend Scout (Log1p EWMA alpha=0.25)"]["by_horizon"]
    )
    ie = te.get("interval_evaluation") or {}
    cov_line = (
        f"`{ie.get('empirical_coverage_all_pct', 0.0):.2f}%` overall (`{ie.get('covered_all', 0):,}/{ie.get('total_all', 0):,}`), "
        f"`{ie.get('empirical_coverage_sufficient_pct', 0.0):.2f}%` sufficient-cadence (`{ie.get('covered_sufficient', 0):,}/{ie.get('total_sufficient', 0):,}`), "
        f"`{ie.get('empirical_coverage_1w_pct', 0.0):.2f}%` at +1w (**uncalibrated heuristic residual band**, not conformal-calibrated)"
        if ie
        else "Uncalibrated walk-forward residual band"
    )
    return f"""
## 6. Trend Scout Rolling-Origin Forecast Evaluation (`+1w..+4w`)
- **Granularity & Method**: {te['topic_granularity']} · {te['method_name']}
- **Rolling Evaluation Scope**: `{te['rolling_origins_count']}` chronological origins (`{te['origin_range_utc']['first_origin'][:10]}` → `{te['origin_range_utc']['last_origin'][:10]}`), identical common population across all 4 models (`N={te['model_comparisons']['Trend Scout (Log1p EWMA alpha=0.25)']['overall']['sample_size']:,}` all, `N={te['model_comparisons']['Trend Scout (Log1p EWMA alpha=0.25)']['sufficient_cadence_subset']['sample_size']:,}` sufficient cadence).
- **Category Cadence Breakdown**: {te.get('category_cadence_breakdown', f"{te['categories_evaluated_count']} evaluated")}
- **MAE Improvement**: `{te['mae_delta_vs_naive_pct']:+.2f}%` vs. Naive Last Observed; `{te['mae_delta_vs_ma4_pct']:+.2f}%` vs. 4-Week Moving Average.
- **Walk-Forward Residual Band Coverage (`q80_log`)**: {cov_line}.

| Forecaster (Weekly Category Median Views) | N | MAE | RMSE | sMAPE | MASE |
|---|---:|---:|---:|---:|---:|
{rows}

### Trend Scout Error by Forecast Horizon
| Horizon | N | MAE | RMSE | sMAPE | MASE |
|---|---:|---:|---:|---:|---:|
{h_rows}
"""


def render_strict_evaluation_markdown(ev: dict[str, Any]) -> str:
    v1c = ev.get("v1_vs_v2_comparison")
    c68 = ev["cohort_sensitivity_6_to_8d"]
    v2_all = ev["model_comparisons"][0]
    cal = ev["calibration"]
    age_rows = "\n".join(
        f"| {r['age_band']} | {r['sample_size']:,} | {r['empirical_coverage']*100:.1f}% | {r['mean_interval_width']:,.0f} | {r['mae']:,.0f} | {r['rmsle']:.4f} |"
        for r in ev["segment_evaluation"]["by_target_age_band"]
    )
    hist_rows = "\n".join(
        f"| {r['segment']} | {r['sample_size']:,} | {r['empirical_coverage']*100:.1f}% | {r['mae']:,.0f} | {r['median_ae']:,.0f} | {r['rmsle']:.4f} | {r['spearman_rho']:.4f} |"
        for r in ev["segment_evaluation"]["by_history_sufficiency"]
    )

    v1_block = "No archived v1.0.0 snapshot present."
    if v1c:
        v1a = v1c["v1_all_test"]
        d = v1c["delta_v2_minus_v1"]
        v1_block = f"""| Metric (All Test, N=1,207) | Original `v1.0.0` (with target metadata) | Strict `v2` (pre-publication only) | Delta (`v2 - v1`) |
|---|---:|---:|---:|
| MAE (views) | {v1a['mae']:,.0f} | {v2_all['mae']:,.0f} | {d['mae_diff']:+,.0f} |
| RMSLE (log1p) | {v1a['rmsle']:.4f} | {v2_all['rmsle']:.4f} | {d['rmsle_diff']:+.4f} |
| R² (log1p) | {v1a['r2_log']:.4f} | {v2_all['r2_log']:.4f} | {d['r2_log_diff']:+.4f} |
| Spearman ρ | {v1a['spearman_rho']:.4f} | {v2_all['spearman_rho']:.4f} | {d['spearman_diff']:+.4f} |"""

    return f"""# Strict Pre-Publication Model Evaluation (`catboost_strict_prepublication_v2`)

## 1. Original `v1.0.0` vs. Strict Pre-Publication `v2`
{v1_block}

## 2. Target Window Sensitivity (`5–9d` Primary vs. `6–8d` Narrower Cohort)
| Cohort Window | Total Eligible | Unique Creators | Train / Val / Test | MAE | RMSLE | R² (log) | Spearman ρ | Calibrated 80% Cov |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **5.0–9.0 days (Primary)** | {ev['train_size']+ev['validation_size']+ev['test_size']:,} | 1,931 | {ev['train_size']:,} / {ev['validation_size']:,} / {ev['test_size']:,} | {v2_all['mae']:,.0f} | {v2_all['rmsle']:.4f} | {v2_all['r2_log']:.4f} | {v2_all['spearman_rho']:.4f} | {cal['empirical_coverage']*100:.2f}% |
| **6.0–8.0 days (Narrower)** | {c68['total_eligible_videos']:,} | {c68['unique_creators']:,} | {c68['train_size']:,} / {c68['validation_size']:,} / {c68['test_size']:,} | {c68['mae']:,.0f} | {c68['rmsle']:.4f} | {c68['r2_log']:.4f} | {c68['spearman_rho']:.4f} | {c68['calibrated_coverage_80']*100:.2f}% |

*Decision*: Retained `5.0–9.0 days` as the primary cohort (nearly 2x creator coverage: 1,931 vs. {c68['unique_creators']:,}), while explicitly documenting the observation-age spread.

## 3. Segment Breakdown (`v2` Chronological Test)
### By Target Observation Age Band
| Age Band | N | Coverage | Mean Width | MAE | RMSLE |
|---|---:|---:|---:|---:|---:|
{age_rows}

### By Historical Evidence Depth
| History Segment | N | Coverage | MAE | Median AE | RMSLE | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
{hist_rows}
"""


def render_llm_baseline_markdown(llm: dict[str, Any]) -> str:
    cb_ref = llm.get("catboost_all_test") or llm["catboost_on_llm_subset"]
    ra_ref = llm.get("recent_average_reference") or llm["recent_baseline_on_llm_subset"]
    llm_m = llm.get("metrics")
    if llm_m:
        llm_row = (
            f"| LLM Baseline (`{llm['provider']}:{llm['model_id']}`) | {llm_m['sample_size']:,} | "
            f"{llm['coverage_pct']:.2f}% | {llm_m['mae']:,.0f} | {llm_m['median_ae']:,.0f} | "
            f"{llm_m['rmse']:,.0f} | {llm_m['rmsle']:.4f} | {llm_m['r2_log']:.4f} | {llm_m['spearman_rho']:.4f} |"
        )
    else:
        llm_row = (
            f"| LLM Baseline (`{llm['provider']}`) | 0 | 0.00% | *Pending* | *Pending* | "
            f"*Pending* | *Pending* | *Pending* | *Pending* |"
        )
    missing_str = ", ".join(llm.get("missing_env_vars", [])) or "None"
    return f"""# LLM Zero-Shot Baseline Report — SPEND IT RIGHT

- **Status**: `{llm['status']}`
- **Provider**: `{llm['provider']}`
- **Model Identifier**: `{llm['model_id']}`
- **Prompt Version**: `{llm['prompt_version']}` (Temperature `{llm['temperature']}`)
- **Prompt Hash (SHA-256)**: `{llm.get('prompt_hash', 'N/A')}`
- **Evaluation Scope**: `N = {llm['sample_size']:,}` chronological test posts (`valid = {llm.get('valid_prediction_count', 0):,}`, `failed = {llm.get('failed_prediction_count', 0):,}`, `coverage = {llm.get('coverage_pct', 0.0):.2f}%`)
- **Missing Environment Variables (if pending)**: `{missing_str}`

## Evaluation Methodology
{llm.get('methodology_summary', '')}

## Input Feature Manifest (Strict Pre-Publication Only; Zero Target/Raw Video ID)
{", ".join(f"`{f}`" for f in llm['input_feature_manifest'])}

## Three-Way Benchmark (`CatBoost Strict v2` vs. `Creator Recent Average` vs. `LLM Baseline`)
| Model | N | Coverage | MAE | Median AE | RMSE | RMSLE | R² (log) | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost Strict `v2` (Complete Test) | {cb_ref['sample_size']:,} | {cb_ref.get('coverage_pct', 100.0):.2f}% | {cb_ref['mae']:,.0f} | {cb_ref['median_ae']:,.0f} | {cb_ref.get('rmse', 0):,.0f} | {cb_ref['rmsle']:.4f} | {cb_ref.get('r2_log', 0):.4f} | {cb_ref['spearman_rho']:.4f} |
| Creator Recent 5-Post Avg (5-9d Window) | {ra_ref['sample_size']:,} | {ra_ref.get('coverage_pct', 86.41):.2f}% | {ra_ref['mae']:,.0f} | {ra_ref['median_ae']:,.0f} | {ra_ref.get('rmse', 0):,.0f} | {ra_ref['rmsle']:.4f} | {ra_ref.get('r2_log', 0):.4f} | {ra_ref['spearman_rho']:.4f} |
{llm_row}

- **Status Note**: {llm.get('message', 'See evaluation.json')}
"""


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate SPEND IT RIGHT models and baselines.")
    parser.add_argument("--llm-max-samples", type=int, default=None, help="Optional cap on chronological test rows for LLM evaluation.")
    args = parser.parse_args()
    ev_out = evaluate_models(llm_max_samples=args.llm_max_samples)
    print(json.dumps({
        "model_version": ev_out["model_version"],
        "comparisons": ev_out["model_comparisons"],
        "v1_vs_v2": ev_out["v1_vs_v2_comparison"],
        "cohort_6_8": ev_out["cohort_sensitivity_6_to_8d"],
        "calibration": ev_out["calibration"],
        "llm_status": ev_out["llm_baseline"]["status"],
    }, indent=2))

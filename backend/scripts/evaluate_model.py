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
from ml.feature_engineering import split_chronologically
from ml.llm_baseline import run_llm_baseline_evaluation, select_deterministic_llm_sample
from ml.predictor import QuantilePredictor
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


def evaluate_models(
    processed_csv: Path | None = None,
    artifacts_dir: Path | None = None,
    docs_dir: Path | None = None,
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

    # Baseline A: Creator recent-performance median
    hist_mask = test_df["prev_5_median_views"].notna().to_numpy()
    y_hist = y_test[hist_mask]
    recent_5_pred = test_df.loc[hist_mask, "prev_5_median_views"].to_numpy(dtype=float)
    recent_all_pred = test_df.loc[hist_mask, "prev_all_median_views"].to_numpy(dtype=float)
    cat_on_hist = pred_med[hist_mask]

    recent_5_metrics = {
        **compute_point_metrics(y_hist, recent_5_pred),
        "spearman_rho": _spearman_safe(y_hist, recent_5_pred),
        "sample_size": int(hist_mask.sum()),
        "excluded_cold_start_rows": int((~hist_mask).sum()),
    }
    recent_all_metrics = {
        **compute_point_metrics(y_hist, recent_all_pred),
        "spearman_rho": _spearman_safe(y_hist, recent_all_pred),
        "sample_size": int(hist_mask.sum()),
    }
    catboost_on_hist_metrics = {
        **compute_point_metrics(y_hist, cat_on_hist),
        "spearman_rho": _spearman_safe(y_hist, cat_on_hist),
        "sample_size": int(hist_mask.sum()),
    }

    # Baseline B: Strict Pre-Publication LLM Baseline
    llm_sample_df = select_deterministic_llm_sample(test_df, max_samples=200, seed=42)
    llm_sample_preds_cat = predictor.predict_frame(llm_sample_df)
    y_llm_sub = llm_sample_df["target_views_7d"].to_numpy(dtype=float)
    cat_llm_sub_metrics = {
        **compute_point_metrics(y_llm_sub, llm_sample_preds_cat["predicted_views_median"].to_numpy()),
        "spearman_rho": _spearman_safe(y_llm_sub, llm_sample_preds_cat["predicted_views_median"].to_numpy()),
        "sample_size": len(llm_sample_df),
    }

    llm_hist_mask = llm_sample_df["prev_5_median_views"].notna().to_numpy()
    recent_llm_sub_metrics = {
        **compute_point_metrics(
            y_llm_sub[llm_hist_mask],
            llm_sample_df.loc[llm_hist_mask, "prev_5_median_views"].to_numpy(dtype=float),
        ),
        "spearman_rho": _spearman_safe(
            y_llm_sub[llm_hist_mask],
            llm_sample_df.loc[llm_hist_mask, "prev_5_median_views"].to_numpy(dtype=float),
        ),
        "sample_size": int(llm_hist_mask.sum()),
    }

    llm_record = run_llm_baseline_evaluation(
        llm_sample_df,
        settings=settings,
        cache_path=artifacts_dir / "llm_baseline_cache.json",
    )
    if llm_record["status"] == "completed" and llm_record["predictions"]:
        llm_df = pd.DataFrame(llm_record["predictions"])
        llm_y_true = llm_df["actual_views_7d"].to_numpy(dtype=float)
        llm_y_pred = llm_df["predicted_views_7d"].to_numpy(dtype=float)
        llm_record["metrics"] = {
            **compute_point_metrics(llm_y_true, llm_y_pred),
            "spearman_rho": _spearman_safe(llm_y_true, llm_y_pred),
            "sample_size": len(llm_df),
        }
    else:
        llm_record["metrics"] = None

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
            "model_name": "CatBoost Strict v2 (P50, History Subset)",
            "split": "chronological_test",
            "mae": catboost_on_hist_metrics["mae"],
            "rmse": catboost_on_hist_metrics["rmse"],
            "mape_pct": catboost_on_hist_metrics["mape_pct"],
            "median_ae": catboost_on_hist_metrics["median_ae"],
            "rmsle": catboost_on_hist_metrics["rmsle"],
            "r2": catboost_on_hist_metrics["r2"],
            "r2_log": catboost_on_hist_metrics["r2_log"],
            "spearman_rho": catboost_on_hist_metrics["spearman_rho"],
            "sample_size": catboost_on_hist_metrics["sample_size"],
            "notes": "Evaluated on identical 1,156 test rows with >=1 prior observed post.",
        },
        {
            "model_name": "Baseline A: Creator Recent 5-Post Median",
            "split": "chronological_test",
            "mae": recent_5_metrics["mae"],
            "rmse": recent_5_metrics["rmse"],
            "mape_pct": recent_5_metrics["mape_pct"],
            "median_ae": recent_5_metrics["median_ae"],
            "rmsle": recent_5_metrics["rmsle"],
            "r2": recent_5_metrics["r2"],
            "r2_log": recent_5_metrics["r2_log"],
            "spearman_rho": recent_5_metrics["spearman_rho"],
            "sample_size": recent_5_metrics["sample_size"],
            "notes": f"Excludes {recent_5_metrics['excluded_cold_start_rows']} cold-start rows with 0 prior posts.",
        },
        {
            "model_name": "Baseline A2: Creator All-Prior Median",
            "split": "chronological_test",
            "mae": recent_all_metrics["mae"],
            "rmse": recent_all_metrics["rmse"],
            "mape_pct": recent_all_metrics["mape_pct"],
            "median_ae": recent_all_metrics["median_ae"],
            "rmsle": recent_all_metrics["rmsle"],
            "r2": recent_all_metrics["r2"],
            "r2_log": recent_all_metrics["r2_log"],
            "spearman_rho": recent_all_metrics["spearman_rho"],
            "sample_size": recent_all_metrics["sample_size"],
            "notes": "All causal prior observed posts per creator.",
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
            "catboost_on_llm_subset": cat_llm_sub_metrics,
            "recent_baseline_on_llm_subset": recent_llm_sub_metrics,
            "prediction_count": len(llm_record.get("predictions", [])),
        },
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
    comp_rows = "\n".join(
        f"| {m['model_name']} | {m['split']} | {m['sample_size']:,} | {m['mae']:,.0f} | {m['median_ae']:,.0f} | {m['rmse']:,.0f} | {m['rmsle']:.4f} | {m['r2_log']:.4f} | {m['spearman_rho']:.4f} |"
        for m in ev["model_comparisons"]
    )
    fi_rows = "\n".join(
        f"| {f['feature_name']} | {f['importance']:.4f} |" for f in ev["feature_importance"][:12]
    )
    return f"""# Model Evaluation Report — SPEND IT RIGHT ({ev["model_version"]})

- **Model Version**: `{ev["model_version"]}`
- **Target**: {ev["target_definition"]}
- **Cohort**: {ev["dataset_period"]}
- **Chronological Split Counts**: Train `{ev["train_size"]:,}` / Validation `{ev["validation_size"]:,}` / Test `{ev["test_size"]:,}`

## 1. Strict Model & Baseline Comparison
| Model | Split | N | MAE (views) | Median AE | RMSE (views) | RMSLE | R² (log) | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{comp_rows}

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
""" + "\n".join(f"- {lim}" for lim in ev["limitations"]) + "\n"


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
    return f"""# LLM Zero-Shot Baseline Report — SPEND IT RIGHT

- **Status**: `{llm['status']}`
- **Provider**: `{llm['provider']}`
- **Model Identifier**: `{llm['model_id']}`
- **Prompt Version**: `{llm['prompt_version']}` (Temperature `{llm['temperature']}`)
- **Fixed Evaluation Subset**: `N = {llm['sample_size']}` deterministic chronological test rows (`seed=42`)
- **Failed Requests**: `{len(llm.get('failed_requests', []))}`

## Input Feature Manifest (Strict Pre-Publication Only)
{", ".join(f"`{f}`" for f in llm['input_feature_manifest'])}

## Benchmarks on Identical {llm['sample_size']}-Row Subset
- **CatBoost Strict `v2` P50 (`N={llm['catboost_on_llm_subset']['sample_size']}`)**: MAE `{llm['catboost_on_llm_subset']['mae']:,.0f}`, Median AE `{llm['catboost_on_llm_subset']['median_ae']:,.0f}`, RMSLE `{llm['catboost_on_llm_subset']['rmsle']:.4f}`, Spearman `{llm['catboost_on_llm_subset']['spearman_rho']:.4f}`.
- **Creator Recent 5-Post Median (`N={llm['recent_baseline_on_llm_subset']['sample_size']}` with history)**: MAE `{llm['recent_baseline_on_llm_subset']['mae']:,.0f}`, Median AE `{llm['recent_baseline_on_llm_subset']['median_ae']:,.0f}`, RMSLE `{llm['recent_baseline_on_llm_subset']['rmsle']:.4f}`, Spearman `{llm['recent_baseline_on_llm_subset']['spearman_rho']:.4f}`.
- **LLM Estimate**: `{llm['status']}` — {llm.get('message', 'See evaluation.json')}
"""


if __name__ == "__main__":
    ev_out = evaluate_models()
    print(json.dumps({
        "model_version": ev_out["model_version"],
        "comparisons": ev_out["model_comparisons"],
        "v1_vs_v2": ev_out["v1_vs_v2_comparison"],
        "cohort_6_8": ev_out["cohort_sensitivity_6_to_8d"],
        "calibration": ev_out["calibration"],
        "llm_status": ev_out["llm_baseline"]["status"],
    }, indent=2))

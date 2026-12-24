"""Reproducible training script for Milestone 6 strict pre-publication v2 models.

Run:
    cd backend && uv run python -m scripts.train_model
"""
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from config import settings
from ml.calibration import fit_cqr_log_calibrator
from ml.feature_engineering import FEATURE_DEFINITIONS, STRICT_FEATURE_COLUMNS

RANDOM_SEED = 42
MODEL_VERSION = "catboost_strict_prepublication_v2"

FIXED_CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": 1200,
    "learning_rate": 0.04,
    "depth": 6,
    "l2_leaf_reg": 6.0,
    "random_seed": RANDOM_SEED,
    "verbose": 0,
    "allow_writing_files": False,
}


def _archive_v1_if_present(artifacts_dir: Path) -> None:
    """Preserve prior v1.0.0 artifacts in v1_legacy/ for transparent comparison."""
    cfg_path = artifacts_dir / "model_config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("model_version") != "catboost_quantile_cqr_v1.0.0":
        return

    legacy_dir = artifacts_dir / "v1_legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "model_p10.cbm",
        "model_p50.cbm",
        "model_p90.cbm",
        "model_config.json",
        "calibration_config.json",
        "feature_names.json",
        "feature_importance.json",
        "evaluation.json",
        "text_pipeline.joblib",
    ):
        src = artifacts_dir / fname
        if src.exists():
            shutil.copy2(src, legacy_dir / fname)

    eval_src = artifacts_dir / "evaluation.json"
    if eval_src.exists():
        shutil.copy2(eval_src, artifacts_dir / "v1_evaluation_snapshot.json")

    text_pipe = artifacts_dir / "text_pipeline.joblib"
    if text_pipe.exists():
        text_pipe.unlink()


def _build_feature_manifest(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for fname in feature_names:
        definition, availability = FEATURE_DEFINITIONS[fname]
        manifest.append(
            {
                "feature_name": fname,
                "definition": definition,
                "availability_time": availability,
                "missingness": {
                    "train_missing_count": int(train_df[fname].isna().sum()),
                    "train_missing_pct": round(float(train_df[fname].isna().mean() * 100.0), 2),
                    "validation_missing_count": int(val_df[fname].isna().sum()),
                    "test_missing_count": int(test_df[fname].isna().sum()),
                },
            }
        )
    return manifest


def train_and_save_models(
    processed_csv: Path | None = None,
    artifacts_dir: Path | None = None,
    archive_v1: bool = True,
) -> dict[str, Any]:
    """Train strict pre-publication CatBoost P10/P50/P90 models and CQR calibration."""
    processed_csv = processed_csv or (settings.data_dir / "processed" / "post_training_data.csv")
    artifacts_dir = artifacts_dir or settings.model_artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if archive_v1:
        _archive_v1_if_present(artifacts_dir)

    df = pd.read_csv(processed_csv)
    train_df = df.loc[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df.loc[df["split"] == "validation"].copy().reset_index(drop=True)
    test_df = df.loc[df["split"] == "test"].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise RuntimeError("Train, validation, and test splits must all be non-empty.")

    feature_names = list(STRICT_FEATURE_COLUMNS)
    for part in (train_df, val_df, test_df):
        part["hist_primary_category_id"] = (
            pd.to_numeric(part["hist_primary_category_id"], errors="coerce")
            .fillna(-1)
            .astype("int64")
        )

    X_train = train_df[feature_names]
    y_train_log = np.log1p(train_df["target_views_7d"].to_numpy(dtype=float))
    X_val = val_df[feature_names]
    y_val_log = np.log1p(val_df["target_views_7d"].to_numpy(dtype=float))

    # Chronological early-stopping subset strictly inside training period
    es_cut = max(1, int(len(train_df) * 0.85))
    X_tr_fit, y_tr_fit = X_train.iloc[:es_cut], y_train_log[:es_cut]
    X_tr_es, y_tr_es = X_train.iloc[es_cut:], y_train_log[es_cut:]

    quantiles = [("p10", 0.1), ("p50", 0.5), ("p90", 0.9)]
    best_iters: dict[str, int] = {}
    trained_models: dict[str, CatBoostRegressor] = {}

    for label, alpha in quantiles:
        es_model = CatBoostRegressor(
            loss_function=f"Quantile:alpha={alpha}",
            cat_features=["hist_primary_category_id"],
            **FIXED_CATBOOST_PARAMS,
        )
        es_model.fit(
            X_tr_fit,
            y_tr_fit,
            eval_set=(X_tr_es, y_tr_es),
            early_stopping_rounds=60,
            verbose=False,
        )
        best_iter = max(100, int(es_model.get_best_iteration() or 400) + 1)
        best_iters[label] = best_iter

    shared_iters = round(float(np.median(list(best_iters.values()))))
    for label, alpha in quantiles:
        final_params = {**FIXED_CATBOOST_PARAMS, "iterations": shared_iters}
        model = CatBoostRegressor(
            loss_function=f"Quantile:alpha={alpha}",
            cat_features=["hist_primary_category_id"],
            **final_params,
        )
        model.fit(X_train, y_train_log, verbose=False)
        model.save_model(str(artifacts_dir / f"model_{label}.cbm"))
        trained_models[label] = model

    # Validation-only Conformalized Quantile Regression (CQR)
    raw_val_p10 = np.asarray(trained_models["p10"].predict(X_val), dtype=float)
    raw_val_p50 = np.asarray(trained_models["p50"].predict(X_val), dtype=float)
    raw_val_p90 = np.asarray(trained_models["p90"].predict(X_val), dtype=float)
    cqr = fit_cqr_log_calibrator(
        y_val_log=y_val_log,
        raw_low_log=raw_val_p10,
        raw_med_log=raw_val_p50,
        raw_high_log=raw_val_p90,
        alpha=0.20,
    )

    calibration_config = {
        "method": "conformalized_quantile_regression_log1p",
        "nominal_coverage": cqr.nominal_coverage,
        "alpha": cqr.alpha,
        "finite_sample_level": cqr.finite_sample_level,
        "q_hat_log": cqr.q_hat_log,
        "calibration_split": "validation",
        "calibration_size": cqr.calibration_size,
        "raw_val_coverage": cqr.raw_val_coverage,
        "calibrated_val_coverage": cqr.calibrated_val_coverage,
        "val_quantile_crossing_rate": cqr.val_quantile_crossing_rate,
        "temporal_shift_caveat": (
            "Distribution shift across time means finite-sample conformal guarantees are "
            "approximate; empirical coverage is measured separately on the chronological test split."
        ),
    }

    importances = trained_models["p50"].get_feature_importance()
    fi_rows = sorted(
        [
            {"feature_name": fname, "importance": round(float(imp), 4)}
            for fname, imp in zip(feature_names, importances, strict=True)
        ],
        key=lambda x: -x["importance"],
    )

    model_config = {
        "model_version": MODEL_VERSION,
        "catboost_version": catboost.__version__,
        "target_name": "near-seven-day observed views",
        "target_transform": "log1p",
        "inverse_transform": "expm1_clipped_non_negative",
        "quantiles": {"lower": 0.1, "median": 0.5, "upper": 0.9},
        "hyperparameters": {**FIXED_CATBOOST_PARAMS, "iterations": shared_iters},
        "early_stopping_best_iterations_by_quantile": best_iters,
        "early_stopping_subset": "last 15% of chronological training split",
        "cat_features": ["hist_primary_category_id"],
        "strict_prepublication_only": True,
        "excluded_target_metadata": [
            "title",
            "tags",
            "description",
            "category_id",
            "pub_hour_utc",
            "pub_dayofweek_utc",
            "pub_month_utc",
            "text_svd_0..7",
        ],
    }

    date_ranges = {
        "train": {
            "count": len(train_df),
            "min_published_at": str(train_df["published_at"].min()),
            "max_published_at": str(train_df["published_at"].max()),
        },
        "validation": {
            "count": len(val_df),
            "min_published_at": str(val_df["published_at"].min()),
            "max_published_at": str(val_df["published_at"].max()),
        },
        "test": {
            "count": len(test_df),
            "min_published_at": str(test_df["published_at"].min()),
            "max_published_at": str(test_df["published_at"].max()),
        },
    }

    training_metadata = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "model_version": MODEL_VERSION,
        "catboost_version": catboost.__version__,
        "train_samples": len(train_df),
        "validation_samples": len(val_df),
        "test_samples": len(test_df),
        "feature_count": len(feature_names),
        "shared_iterations": shared_iters,
        "random_seed": RANDOM_SEED,
    }

    manifest = _build_feature_manifest(train_df, val_df, test_df, feature_names)

    (artifacts_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    (artifacts_dir / "feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (artifacts_dir / "feature_importance.json").write_text(json.dumps(fi_rows, indent=2), encoding="utf-8")
    (artifacts_dir / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    (artifacts_dir / "calibration_config.json").write_text(json.dumps(calibration_config, indent=2), encoding="utf-8")
    (artifacts_dir / "training_metadata.json").write_text(json.dumps(training_metadata, indent=2), encoding="utf-8")
    (artifacts_dir / "training_date_ranges.json").write_text(json.dumps(date_ranges, indent=2), encoding="utf-8")

    return {
        "training_metadata": training_metadata,
        "calibration": calibration_config,
        "top_features": fi_rows[:10],
    }


if __name__ == "__main__":
    summary = train_and_save_models()
    print(json.dumps(summary, indent=2))

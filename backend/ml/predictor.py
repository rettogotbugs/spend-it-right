"""CatBoost quantile predictor (P10, P50, P90 near-seven-day post views).

Loads trained CatBoost model artifacts and CQR calibration parameters from disk.
Validates strictly against saved feature_names.json and model_config.json, and
refuses to fabricate predictions when artifacts are absent or incompatible.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from ml.calibration import apply_cqr_log_bounds, compute_quantile_crossing_rate

REQUIRED_MODEL_FILES = (
    "model_p10.cbm",
    "model_p50.cbm",
    "model_p90.cbm",
)

REQUIRED_METADATA_FILES = (
    "calibration_config.json",
    "feature_names.json",
    "model_config.json",
)


class ModelNotReadyError(RuntimeError):
    """Raised when trained CatBoost quantile model artifacts are missing."""


class InvalidPredictionInputError(ValueError):
    """Raised when prediction inputs fail schema or feature validation."""


DISALLOWED_TARGET_METADATA_FEATURES = frozenset(
    {
        "title_length_chars",
        "title_word_count",
        "title_caps_ratio",
        "title_has_question_or_exclaim",
        "tag_count",
        "has_description",
        "description_length_chars",
        "category_id",
        "category_match_prior_share",
        "pub_hour_utc",
        "pub_dayofweek_utc",
        "pub_month_utc",
    }
)


class QuantilePredictor:
    """Loads and runs the three calibrated CatBoost quantile models."""

    def __init__(
        self,
        artifacts_dir: Path,
        enforce_strict_prepublication: bool = True,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.enforce_strict_prepublication = enforce_strict_prepublication
        self._models: dict[str, CatBoostRegressor] | None = None
        self._calibration: dict[str, Any] | None = None
        self._feature_names: list[str] | None = None
        self._model_config: dict[str, Any] | None = None
        self._text_pipeline: Any | None = None

    def missing_artifacts(self) -> list[str]:
        required = list(REQUIRED_MODEL_FILES) + list(REQUIRED_METADATA_FILES)
        return [
            filename
            for filename in required
            if not (self.artifacts_dir / filename).exists()
        ]

    def is_ready(self) -> bool:
        return len(self.missing_artifacts()) == 0

    def load(self) -> None:
        missing = self.missing_artifacts()
        if missing:
            raise ModelNotReadyError(
                f"Trained CatBoost model artifacts missing: {', '.join(missing)}"
            )
        if self._models is not None:
            return

        calibration = json.loads(
            (self.artifacts_dir / "calibration_config.json").read_text(encoding="utf-8")
        )
        feature_names = json.loads(
            (self.artifacts_dir / "feature_names.json").read_text(encoding="utf-8")
        )
        model_config = json.loads(
            (self.artifacts_dir / "model_config.json").read_text(encoding="utf-8")
        )

        if self.enforce_strict_prepublication:
            version = str(model_config.get("model_version", ""))
            bad_feats = [
                f
                for f in feature_names
                if f in DISALLOWED_TARGET_METADATA_FEATURES or str(f).startswith("text_svd_")
            ]
            if (
                not model_config.get("strict_prepublication_only")
                or version == "catboost_quantile_cqr_v1.0.0"
                or bad_feats
            ):
                raise ModelNotReadyError(
                    "Legacy v1 or non-strict pre-publication model artifacts are blocked in production "
                    f"(version={version!r}, disallowed_features={bad_feats})."
                )

        models: dict[str, CatBoostRegressor] = {}
        for key, filename in zip(
            ("p10", "p50", "p90"), REQUIRED_MODEL_FILES, strict=True
        ):
            reg = CatBoostRegressor()
            reg.load_model(str(self.artifacts_dir / filename))
            models[key] = reg

        self._calibration = calibration
        self._feature_names = feature_names
        self._model_config = model_config
        text_pipe_path = self.artifacts_dir / "text_pipeline.joblib"
        if text_pipe_path.exists():
            self._text_pipeline = joblib.load(text_pipe_path)
        self._models = models

    @property
    def model_version(self) -> str:
        self.load()
        assert self._model_config is not None
        return str(self._model_config.get("model_version", "catboost_quantile_unknown"))

    @property
    def feature_names(self) -> list[str]:
        self.load()
        assert self._feature_names is not None
        return list(self._feature_names)

    def prepare_feature_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align input DataFrame strictly to saved feature_names without fabricating history."""
        self.load()
        assert self._feature_names is not None
        assert self._model_config is not None

        work = df.copy()
        svd_cols = [c for c in self._feature_names if c.startswith("text_svd_")]
        non_svd_required = [c for c in self._feature_names if not c.startswith("text_svd_")]
        missing_cols = [c for c in non_svd_required if c not in work.columns]
        if missing_cols:
            raise InvalidPredictionInputError(
                f"Missing required pre-publication features: {', '.join(missing_cols)}"
            )

        if svd_cols:
            if self._text_pipeline is None:
                raise ModelNotReadyError("Expected text_pipeline.joblib artifact is missing.")
            titles = work["title"].fillna("").astype(str) if "title" in work.columns else pd.Series("", index=work.index)
            tags = work["tags"].fillna("").astype(str) if "tags" in work.columns else pd.Series("", index=work.index)
            combined = (titles + " " + tags.str.replace("|", " ", regex=False)).str.strip()
            svd_mat = self._text_pipeline.transform(combined)
            for idx, col in enumerate(svd_cols):
                work[col] = svd_mat[:, idx]

        for cat_col in self._model_config.get("cat_features", []):
            if cat_col in work.columns:
                work[cat_col] = pd.to_numeric(work[cat_col], errors="raise").fillna(-1).astype("int64")

        return work[self._feature_names]

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run calibrated quantile predictions on a feature DataFrame."""
        if df.empty:
            raise InvalidPredictionInputError("Cannot predict on an empty DataFrame.")
        self.load()
        assert self._models is not None
        assert self._calibration is not None

        X = self.prepare_feature_matrix(df)
        raw_p10_log = np.asarray(self._models["p10"].predict(X), dtype=float)
        raw_p50_log = np.asarray(self._models["p50"].predict(X), dtype=float)
        raw_p90_log = np.asarray(self._models["p90"].predict(X), dtype=float)

        crossing_rate = compute_quantile_crossing_rate(raw_p10_log, raw_p50_log, raw_p90_log)
        q_hat_log = float(self._calibration["q_hat_log"])
        cal_low_log, cal_med_log, cal_high_log = apply_cqr_log_bounds(
            raw_p10_log, raw_p50_log, raw_p90_log, q_hat_log=q_hat_log
        )

        raw_low_views = np.maximum(0.0, np.expm1(np.minimum(raw_p10_log, raw_p50_log)))
        raw_med_views = np.maximum(0.0, np.expm1(raw_p50_log))
        raw_high_views = np.maximum(0.0, np.expm1(np.maximum(raw_p90_log, raw_p50_log)))

        cal_low_views = np.maximum(0.0, np.expm1(cal_low_log))
        cal_med_views = np.maximum(0.0, np.expm1(cal_med_log))
        cal_high_views = np.maximum(0.0, np.expm1(cal_high_log))

        return pd.DataFrame(
            {
                "raw_views_low": raw_low_views,
                "raw_views_median": raw_med_views,
                "raw_views_high": raw_high_views,
                "predicted_views_low": cal_low_views,
                "predicted_views_median": cal_med_views,
                "predicted_views_high": cal_high_views,
                "raw_p10_log": raw_p10_log,
                "raw_p50_log": raw_p50_log,
                "raw_p90_log": raw_p90_log,
                "cal_p10_log": cal_low_log,
                "cal_p50_log": cal_med_log,
                "cal_p90_log": cal_high_log,
                "batch_crossing_rate": crossing_rate,
            },
            index=df.index,
        )

    def predict(self, features: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Predict near-7-day view intervals from a list of pre-publication feature dicts."""
        if not features:
            raise InvalidPredictionInputError("Input feature list must not be empty.")
        df = pd.DataFrame(features)
        preds = self.predict_frame(df)

        results: list[dict[str, Any]] = []
        for idx, row in df.iterrows():
            p = preds.loc[idx]
            prior_posts = int(row["prior_post_count"]) if pd.notna(row.get("prior_post_count")) else 0
            hist_med = (
                float(row["prev_5_median_views"])
                if pd.notna(row.get("prev_5_median_views"))
                else None
            )
            results.append(
                {
                    "creator_id": str(row.get("creator_id", "")),
                    "predicted_views_low": round(float(p["predicted_views_low"]), 1),
                    "predicted_views_median": round(float(p["predicted_views_median"]), 1),
                    "predicted_views_high": round(float(p["predicted_views_high"]), 1),
                    "historical_baseline": hist_med,
                    "prior_post_count": prior_posts,
                    "target_definition": "near-seven-day observed views (5-9 days post-publication)",
                    "model_version": self.model_version,
                }
            )
        return results

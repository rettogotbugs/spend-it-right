import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.influencer_intel import InfluencerIntelAgent
from config import settings
from ml.calibration import (
    apply_cqr_log_bounds,
    compute_quantile_crossing_rate,
    fit_cqr_log_calibrator,
)
from ml.feature_engineering import FEATURE_COLUMNS, STRICT_FEATURE_COLUMNS
from ml.llm_baseline import build_llm_feature_payload, select_deterministic_llm_sample
from ml.predictor import (
    InvalidPredictionInputError,
    ModelNotReadyError,
    QuantilePredictor,
)
from schemas import ParsedBrief
from scripts.train_model import train_and_save_models


def _make_synthetic_post_row(
    idx: int,
    split: str,
    prior_posts: int = 4,
    prev_views: float = 500_000.0,
) -> dict:
    return {
        "video_id": f"vid_{split}_{idx}",
        "creator_id": f"CR-{100 + (idx % 10):03d}",
        "published_at": f"2023-{(idx % 9) + 1:02d}-{(idx % 20) + 1:02d}T10:00:00+00:00",
        "target_observed_at": f"2023-{(idx % 9) + 1:02d}-{(idx % 20) + 7:02d}T00:00:00+00:00",
        "target_observation_age_days": 6.0,
        "target_views_7d": int(prev_views * (1.1 + 0.05 * (idx % 5))),
        "category_id": 28,
        "category_name": "Science & Technology",
        "prior_post_count": prior_posts,
        "prior_snapshot_count": prior_posts * 2,
        "has_prior_history": int(prior_posts > 0),
        "prev_5_median_views": prev_views if prior_posts > 0 else np.nan,
        "prev_5_mean_views": prev_views * 1.05 if prior_posts > 0 else np.nan,
        "prev_all_median_views": prev_views * 0.95 if prior_posts > 0 else np.nan,
        "prev_5_std_views": prev_views * 0.2 if prior_posts >= 2 else np.nan,
        "prev_5_cv_views": 0.2 if prior_posts >= 2 else np.nan,
        "prev_5_median_likes": prev_views * 0.04 if prior_posts > 0 else np.nan,
        "prev_5_median_comments": prev_views * 0.003 if prior_posts > 0 else np.nan,
        "hist_like_to_view_ratio": 0.04 if prior_posts > 0 else np.nan,
        "hist_comment_to_view_ratio": 0.003 if prior_posts > 0 else np.nan,
        "days_since_last_prior_post": 4.0 if prior_posts > 0 else np.nan,
        "prior_posts_30d": min(prior_posts, 3),
        "prior_posts_90d": prior_posts,
        "prev_mean_title_len": 35.0 if prior_posts > 0 else np.nan,
        "prev_mean_tag_count": 4.0 if prior_posts > 0 else np.nan,
        "prev_has_description_rate": 1.0 if prior_posts > 0 else np.nan,
        "hist_primary_category_id": 28 if prior_posts > 0 else -1,
        "hist_primary_category_share": 0.85 if prior_posts > 0 else np.nan,
        "hist_unique_categories_count": 2 if prior_posts > 0 else 0,
        "hist_mean_pub_hour_utc": 11.5 if prior_posts > 0 else np.nan,
        "hist_std_pub_hour_utc": 2.0 if prior_posts >= 2 else np.nan,
        "hist_mode_pub_dayofweek_utc": float(idx % 7) if prior_posts > 0 else np.nan,
        "hist_mean_posting_interval_days": 5.0 if prior_posts >= 2 else np.nan,
        "split": split,
    }


def test_end_to_end_training_and_reproducibility_in_tmp(tmp_path: Path) -> None:
    rows = (
        [_make_synthetic_post_row(i, "train", prior_posts=(i % 6), prev_views=200_000 + i * 15_000) for i in range(60)]
        + [_make_synthetic_post_row(i, "validation", prior_posts=3, prev_views=350_000 + i * 20_000) for i in range(20)]
        + [_make_synthetic_post_row(i, "test", prior_posts=4, prev_views=400_000 + i * 25_000) for i in range(20)]
    )
    csv_path = tmp_path / "post_training_data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    art1 = tmp_path / "art1"
    art2 = tmp_path / "art2"
    res1 = train_and_save_models(processed_csv=csv_path, artifacts_dir=art1, archive_v1=False)
    res2 = train_and_save_models(processed_csv=csv_path, artifacts_dir=art2, archive_v1=False)

    assert (art1 / "model_p10.cbm").exists()
    assert (art1 / "model_p50.cbm").exists()
    assert (art1 / "model_p90.cbm").exists()
    assert (art1 / "calibration_config.json").exists()
    assert (art1 / "feature_manifest.json").exists()
    assert res1["calibration"]["q_hat_log"] == pytest.approx(res2["calibration"]["q_hat_log"])

    pred1 = QuantilePredictor(art1)
    pred2 = QuantilePredictor(art2)
    test_df = pd.DataFrame([_make_synthetic_post_row(0, "test", prior_posts=4, prev_views=500_000)])
    out1 = pred1.predict_frame(test_df)
    out2 = pred2.predict_frame(test_df)
    assert out1["predicted_views_median"].iloc[0] == pytest.approx(out2["predicted_views_median"].iloc[0])


def test_cqr_calibration_and_quantile_ordering() -> None:
    y_val = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    low = np.array([10.5, 10.8, 11.5, 12.0, 13.0])
    med = np.array([10.2, 11.0, 12.0, 12.8, 13.5])
    high = np.array([11.0, 11.5, 12.2, 12.9, 13.8])

    assert compute_quantile_crossing_rate(low, med, high) == pytest.approx(0.2)
    cqr = fit_cqr_log_calibrator(y_val, low, med, high, alpha=0.20)
    cal_low, cal_med, cal_high = apply_cqr_log_bounds(low, med, high, cqr.q_hat_log)
    assert np.all(cal_low <= cal_med)
    assert np.all(cal_med <= cal_high)
    assert cqr.calibrated_val_coverage >= 0.8


def test_predictor_missing_artifacts_and_invalid_input(tmp_path: Path) -> None:
    predictor = QuantilePredictor(tmp_path)
    assert predictor.is_ready() is False
    with pytest.raises(ModelNotReadyError):
        predictor.predict([{"creator_id": "CR-001"}])


def test_real_trained_artifacts_load_predict_and_handle_cold_start() -> None:
    artifacts_dir = settings.model_artifacts_dir
    if not (artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Real trained artifacts not present.")

    predictor = QuantilePredictor(artifacts_dir)
    assert predictor.is_ready() is True
    assert predictor.model_version == "catboost_strict_prepublication_v2"

    with pytest.raises(InvalidPredictionInputError):
        predictor.predict([{"creator_id": "CR-001"}])

    cold_start_row = _make_synthetic_post_row(1, "test", prior_posts=0)
    supported_row = _make_synthetic_post_row(2, "test", prior_posts=5, prev_views=1_200_000.0)
    preds = predictor.predict([cold_start_row, supported_row])
    for p in preds:
        assert p["predicted_views_low"] >= 0.0
        assert p["predicted_views_low"] <= p["predicted_views_median"] <= p["predicted_views_high"]

    agent = InfluencerIntelAgent(artifacts_dir)
    brief = ParsedBrief(
        raw_brief="Test brief ₹10,00,000",
        objective="Test objective",
        budget_inr=1_000_000.0,
    )
    report = agent.analyze(brief, [cold_start_row, supported_row])
    assert report.agent_name == "Influencer Intel"
    assert len(report.findings) == 1
    finding = report.findings[0]
    for required_key in (
        "creator_id",
        "predicted_views_low",
        "predicted_views_median",
        "predicted_views_high",
        "historical_baseline",
        "prior_post_count",
        "target_definition",
        "model_version",
        "prediction_evidence",
        "uncertainty_notes",
    ):
        assert required_key in finding


def test_real_evaluation_verifies_split_separation_and_llm_manifest() -> None:
    artifacts_dir = settings.model_artifacts_dir
    eval_path = artifacts_dir / "evaluation.json"
    ranges_path = artifacts_dir / "training_date_ranges.json"
    if not eval_path.exists():
        pytest.skip("Evaluation JSON not generated yet.")

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    ranges = json.loads(ranges_path.read_text(encoding="utf-8"))
    assert pd.Timestamp(ranges["train"]["max_published_at"]) < pd.Timestamp(ranges["validation"]["min_published_at"])
    assert pd.Timestamp(ranges["validation"]["max_published_at"]) < pd.Timestamp(ranges["test"]["min_published_at"])
    assert ev["train_size"] == 5630
    assert ev["validation_size"] == 1206
    assert ev["test_size"] == 1207
    assert ev["calibration"]["empirical_coverage"] >= 0.75

    test_row = pd.Series(_make_synthetic_post_row(0, "test"))
    llm_payload = build_llm_feature_payload(test_row)
    for forbidden in (
        "target_views_7d",
        "target_observed_at",
        "target_observation_age_days",
        "view_count",
        "likes",
        "comment_count",
        "title_length_chars",
        "pub_hour_utc",
        "category_name",
        "tag_count",
    ):
        assert forbidden not in llm_payload

    df_sample = pd.DataFrame([_make_synthetic_post_row(i, "test") for i in range(250)])
    s1 = select_deterministic_llm_sample(df_sample, max_samples=200, seed=42)
    s2 = select_deterministic_llm_sample(df_sample, max_samples=200, seed=42)
    assert len(s1) == 200
    assert s1["video_id"].tolist() == s2["video_id"].tolist()
    assert len(STRICT_FEATURE_COLUMNS) == 25
    assert FEATURE_COLUMNS == STRICT_FEATURE_COLUMNS

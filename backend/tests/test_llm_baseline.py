import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from config import Settings, settings
from ml.feature_engineering import STRICT_FEATURE_COLUMNS
from ml.llm_baseline import (
    FORBIDDEN_LLM_FIELDS,
    LLM_INPUT_FEATURES,
    PROMPT_VERSION,
    build_llm_feature_payload,
    build_llm_prompt,
    compute_input_hash,
    compute_prompt_hash,
    inspect_llm_configuration,
    parse_and_validate_llm_output,
    run_llm_baseline_evaluation,
    select_deterministic_llm_sample,
)
from scripts.evaluate_model import evaluate_models


def _sample_rows(n: int = 4) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "video_id": f"vid_test_{i}",
                "creator_id": f"CR-{100 + i:03d}",
                "published_at": f"2023-08-0{i + 1}T10:00:00+00:00",
                "target_observed_at": f"2023-08-0{i + 8}T00:00:00+00:00",
                "target_observation_age_days": 6.5,
                "target_views_7d": 999_000_000 + i,  # sentinel target value that must never enter prompt
                "category_id": 24,
                "category_name": "Entertainment",
                "title": "SENSITIVE POST-UPLOAD TITLE",
                "tags": "secret|leak",
                "description": "secret post description",
                "pub_hour_utc": 17,
                "view_count": 777_000_000,
                "likes": 88_000_000,
                "comment_count": 9_000_000,
                "prior_post_count": 5,
                "prior_snapshot_count": 12,
                "has_prior_history": 1,
                "prev_5_median_views": 400_000.0 + i * 10_000.0,
                "prev_5_mean_views": 420_000.0 + i * 10_000.0,
                "prev_all_median_views": 380_000.0,
                "prev_5_std_views": 45_000.0,
                "prev_5_cv_views": 0.107,
                "prev_5_median_likes": 18_000.0,
                "prev_5_median_comments": 950.0,
                "hist_like_to_view_ratio": 0.042,
                "hist_comment_to_view_ratio": 0.0022,
                "days_since_last_prior_post": 4.5,
                "prior_posts_30d": 3,
                "prior_posts_90d": 5,
                "prev_mean_title_len": 48.0,
                "prev_mean_tag_count": 6.0,
                "prev_has_description_rate": 1.0,
                "hist_primary_category_id": 24,
                "hist_primary_category_share": 0.8,
                "hist_unique_categories_count": 2,
                "hist_mean_pub_hour_utc": 12.0,
                "hist_std_pub_hour_utc": 1.5,
                "hist_mode_pub_dayofweek_utc": 2.0,
                "hist_mean_posting_interval_days": 5.0,
            }
        )
    return pd.DataFrame(rows)


def test_llm_payload_and_prompt_contain_no_target_or_future_leakage() -> None:
    df = _sample_rows(2)
    payload = build_llm_feature_payload(df.iloc[0])

    assert list(payload.keys()) == list(LLM_INPUT_FEATURES)
    assert set(payload.keys()) == {"creator_id", *STRICT_FEATURE_COLUMNS}
    assert FORBIDDEN_LLM_FIELDS.isdisjoint(set(payload.keys()))

    prompt = build_llm_prompt(payload)
    for forbidden_value in (
        "vid_test_0",
        "999000000",
        "777000000",
        "88000000",
        "SENSITIVE POST-UPLOAD TITLE",
        "secret post description",
        "2023-08-01T10:00:00",
        "2023-08-08T00:00:00",
    ):
        assert forbidden_value not in prompt

    assert "5.0 to 9.0 day" in prompt
    assert '"predicted_views"' in prompt


def test_llm_deterministic_hashing_and_input_construction() -> None:
    df = _sample_rows(2)
    p1 = build_llm_feature_payload(df.iloc[0])
    p2 = build_llm_feature_payload(df.iloc[0])
    assert p1 == p2
    assert compute_input_hash(p1) == compute_input_hash(p2)
    assert compute_input_hash(p1) != compute_input_hash(build_llm_feature_payload(df.iloc[1]))
    assert len(compute_prompt_hash()) == 64

    # Full split preserved when max_samples is None; ordered chronologically
    full = select_deterministic_llm_sample(df.iloc[::-1].reset_index(drop=True), max_samples=None)
    assert full["video_id"].tolist() == ["vid_test_0", "vid_test_1"]


def test_structured_output_validation_and_rejection_of_negative_or_nonfinite() -> None:
    val, reason = parse_and_validate_llm_output('{"predicted_views": 125000, "reason": "Prior 5-post mean"}')
    assert val == pytest.approx(125_000.0)
    assert reason == "Prior 5-post mean"

    val_fence, _ = parse_and_validate_llm_output('```json\n{"predicted_views": 0, "reason": "zero edge"}\n```')
    assert val_fence == 0.0

    for bad in (
        "",
        "not json",
        "[123]",
        '{"reason": "missing prediction"}',
        '{"predicted_views": -10, "reason": "negative"}',
        '{"predicted_views": true, "reason": "boolean"}',
        '{"predicted_views": null, "reason": "null"}',
        '{"predicted_views": NaN, "reason": "nan"}',
        '{"predicted_views": Infinity, "reason": "inf"}',
        '{"predicted_views": "abc", "reason": "non-numeric"}',
    ):
        with pytest.raises((ValueError, TypeError)):
            parse_and_validate_llm_output(bad)


def test_missing_credentials_preserves_pending_status_and_reports_env_vars(tmp_path: Path) -> None:
    cfg_none = Settings(llm_provider="none", reports_dir=tmp_path)
    info = inspect_llm_configuration(cfg_none)
    assert info["configured"] is False
    assert any("LLM_PROVIDER" in item for item in info["missing_env_vars"])

    cfg_openai_nokey = Settings(llm_provider="openai", openai_api_key="", reports_dir=tmp_path)
    assert inspect_llm_configuration(cfg_openai_nokey)["missing_env_vars"] == ["OPENAI_API_KEY"]

    res = run_llm_baseline_evaluation(_sample_rows(3), settings=cfg_none, cache_path=tmp_path / "cache.json")
    assert res["status"] == "pending_credentials"
    assert res["valid_prediction_count"] == 0
    assert res["failed_prediction_count"] == 0
    assert res["coverage_pct"] == 0.0
    assert res["predictions"] == []


def test_rate_limit_retries_partial_coverage_and_cache_reuse(tmp_path: Path, monkeypatch) -> None:
    import ml.llm_baseline as lb

    df = _sample_rows(3)
    cache_path = tmp_path / "llm_cache.json"
    cfg = Settings(llm_provider="openai", llm_model="gpt-4o-mini", openai_api_key="dummy-test-key")

    call_log: list[str] = []
    sleeps: list[float] = []
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def fake_raw(prompt: str, _settings: Settings, _provider: str) -> str:
        if "420000.0" in prompt:
            call_log.append("row0")
            # First call simulates HTTP 429 rate limit with Retry-After, second succeeds
            if call_log.count("row0") == 1:
                resp429 = httpx.Response(429, headers={"Retry-After": "0.5"}, request=req)
                raise httpx.HTTPStatusError("rate limited", request=req, response=resp429)
            return json.dumps({"predicted_views": 430000, "reason": "Based on 420k mean"})
        if "430000.0" in prompt:
            call_log.append("row1")
            # Invalid negative output -> must be rejected as failed, NOT clipped to 0
            return json.dumps({"predicted_views": -50, "reason": "invalid negative"})
        call_log.append("row2")
        return json.dumps({"predicted_views": 450000, "reason": "Based on prior history"})

    monkeypatch.setattr(lb, "_call_llm_provider_raw", fake_raw)

    res1 = run_llm_baseline_evaluation(
        df,
        settings=cfg,
        cache_path=cache_path,
        max_retries=2,
        base_delay_seconds=0.1,
        flush_every=1,
        sleep_fn=sleeps.append,
    )
    assert sleeps == [0.5]
    assert res1["status"] == "partial"
    assert res1["valid_prediction_count"] == 2
    assert res1["failed_prediction_count"] == 1
    assert res1["coverage_pct"] == pytest.approx(66.67, abs=0.01)
    assert res1["failed_requests"][0]["video_id"] == "vid_test_1"
    assert res1["cache_hits"] == 0
    assert cache_path.exists()

    # Second run reuses cached valid entries for vid_test_0 and vid_test_2 (2 cache hits)
    calls_before = len(call_log)
    res2 = run_llm_baseline_evaluation(
        df,
        settings=cfg,
        cache_path=cache_path,
        max_retries=0,
        sleep_fn=sleeps.append,
    )
    assert res2["cache_hits"] == 2
    assert res2["valid_prediction_count"] == 2
    # Only the previously failed row (vid_test_1) attempted a network call on resume
    assert len(call_log) - calls_before == 1


def test_evaluate_models_partial_llm_aligns_catboost_and_recent_avg_fairly(
    tmp_path: Path, monkeypatch
) -> None:
    import ml.llm_baseline as lb

    post_path = settings.data_dir / "processed" / "post_training_data.csv"
    df = pd.read_csv(post_path)
    test_sub = df.loc[df["split"] == "test"].head(8).copy()
    subset_df = pd.concat(
        [
            df.loc[df["split"] == "train"].head(20),
            df.loc[df["split"] == "validation"].head(10),
            test_sub,
        ],
        ignore_index=True,
    )
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    proc_dir.mkdir(parents=True)
    art_dir.mkdir(parents=True)
    subset_csv = proc_dir / "post_training_data.csv"
    subset_df.to_csv(subset_csv, index=False)
    for fname in (
        "model_p10.cbm",
        "model_p50.cbm",
        "model_p90.cbm",
        "model_config.json",
        "calibration_config.json",
        "feature_names.json",
        "feature_importance.json",
    ):
        Path(art_dir / fname).write_bytes((settings.model_artifacts_dir / fname).read_bytes())

    # Configure fake OpenAI key and return valid outputs for first 6 of 8 test rows
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "llm_model", "gpt-4o-mini")
    monkeypatch.setattr(settings, "openai_api_key", "dummy-key")
    monkeypatch.setattr(
        "scripts.evaluate_model._evaluate_narrower_6_to_8_cohort",
        lambda _df: {
            "window": "6.0-8.0 days",
            "total_eligible_videos": 0,
            "unique_creators": 0,
            "train_size": 0,
            "validation_size": 0,
            "test_size": 0,
            "mae": 0.0,
            "median_ae": 0.0,
            "rmse": 0.0,
            "rmsle": 0.0,
            "r2_log": 0.0,
            "spearman_rho": 0.0,
            "calibrated_coverage_80": 0.0,
            "mean_interval_width_views": 0.0,
        },
    )

    counter = {"n": 0}

    def fake_raw(_prompt: str, _settings: Settings, _provider: str) -> str:
        idx = counter["n"]
        counter["n"] += 1
        if idx < 6:
            return json.dumps({"predicted_views": 1_000_000 + idx * 50_000, "reason": "ok"})
        return "invalid json failure"

    monkeypatch.setattr(lb, "_call_llm_provider_raw", fake_raw)

    ev = evaluate_models(processed_csv=subset_csv, artifacts_dir=art_dir, docs_dir=tmp_path / "docs")
    llm = ev["llm_baseline"]
    assert llm["status"] == "partial"
    assert llm["total_test_samples"] == 8
    assert llm["valid_prediction_count"] == 6
    assert llm["failed_prediction_count"] == 2
    assert llm["coverage_pct"] == 75.0
    assert llm["metrics"]["sample_size"] == 6
    assert llm["catboost_on_llm_subset"]["sample_size"] == 6
    assert llm["catboost_all_test"]["sample_size"] == 8
    assert np.isfinite(llm["metrics"]["r2_log"])
    assert any(m["model_name"].startswith("Baseline B: LLM Zero-Shot") for m in ev["model_comparisons"])


def test_real_evaluation_artifact_keeps_complete_1207_llm_scope_and_pending_status() -> None:
    eval_path = settings.model_artifacts_dir / "evaluation.json"
    if not eval_path.exists():
        pytest.skip("Real evaluation.json not present.")

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    llm = ev["llm_baseline"]
    assert llm["prompt_version"] == PROMPT_VERSION
    assert len(llm["prompt_hash"]) == 64
    assert llm["total_test_samples"] == 1207
    assert llm["sample_size"] == 1207
    assert len(llm["test_sample_ids"]) == 1207
    assert set(llm["input_feature_manifest"]) == {"creator_id", *STRICT_FEATURE_COLUMNS}
    assert "video_id" not in llm["input_feature_manifest"]
    if llm["status"] == "pending_credentials":
        assert llm["metrics"] is None
        assert llm["valid_prediction_count"] == 0
        assert llm["coverage_pct"] == 0.0
        assert llm["missing_env_vars"]

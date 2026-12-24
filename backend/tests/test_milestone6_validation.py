import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from config import Settings, settings
from main import app
from services.orchestrator import CampaignOrchestrator

client = TestClient(app)


def test_strict_v2_artifacts_exclude_target_metadata_features() -> None:
    feat_path = settings.model_artifacts_dir / "feature_names.json"
    cfg_path = settings.model_artifacts_dir / "model_config.json"
    assert feat_path.exists()
    assert cfg_path.exists()

    feature_names = json.loads(feat_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_version"] == "catboost_strict_prepublication_v2"
    assert cfg["strict_prepublication_only"] is True

    disallowed = {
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
    assert disallowed.isdisjoint(set(feature_names))
    assert not any(f.startswith("text_svd_") for f in feature_names)


def test_creators_endpoint_caching_and_invalidation(tmp_path: Path, monkeypatch) -> None:
    import main as main_module

    # Copy processed files and trained artifacts into isolated temp workspace
    data_proc = tmp_path / "data" / "processed"
    art_dir = tmp_path / "artifacts"
    data_proc.mkdir(parents=True)
    art_dir.mkdir(parents=True)

    for fname in ("creator_catalog.csv", "post_training_data.csv"):
        shutil.copy2(settings.data_dir / "processed" / fname, data_proc / fname)
    for fname in (
        "model_p10.cbm",
        "model_p50.cbm",
        "model_p90.cbm",
        "model_config.json",
        "calibration_config.json",
        "feature_names.json",
    ):
        shutil.copy2(settings.model_artifacts_dir / fname, art_dir / fname)

    iso = CampaignOrchestrator(
        Settings(
            data_dir=tmp_path / "data",
            model_artifacts_dir=art_dir,
            reports_dir=art_dir,
        )
    )
    monkeypatch.setattr(main_module, "orchestrator", iso)

    # First call -> MISS
    r1 = client.get("/api/creators?limit=15")
    assert r1.status_code == 200
    assert r1.headers.get("X-Cache") == "MISS"
    assert r1.json()["available"] is True

    # Second call -> HIT
    r2 = client.get("/api/creators?limit=15")
    assert r2.status_code == 200
    assert r2.headers.get("X-Cache") == "HIT"
    assert iso.creators_cache_hits == 1

    # Model version change invalidates cache
    cfg = json.loads((art_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg["model_version"] = "catboost_strict_prepublication_v2_bump"
    (art_dir / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    r3 = client.get("/api/creators?limit=15")
    assert r3.status_code == 200
    assert r3.headers.get("X-Cache") == "MISS"


def test_missing_artifacts_are_never_cached(tmp_path: Path) -> None:
    iso = CampaignOrchestrator(
        Settings(
            data_dir=tmp_path / "empty_data",
            model_artifacts_dir=tmp_path / "empty_art",
            reports_dir=tmp_path / "empty_art",
        )
    )
    resp, hit = iso.get_creators(limit=10)
    assert hit is False
    assert resp.available is False
    assert len(iso._creators_cache) == 0


def test_unhandled_exception_does_not_leak_stack_trace(monkeypatch) -> None:
    import main as main_module

    def boom(_req):
        raise RuntimeError("sensitive internal trace details")

    monkeypatch.setattr(main_module.orchestrator, "plan_campaign", boom)
    tc = TestClient(app, raise_server_exceptions=False)
    res = tc.post(
        "/api/campaign/plan",
        json={"brief": "Valid test campaign brief with ₹10 lakh budget.", "budget_inr": 1_000_000},
    )
    assert res.status_code == 500
    body = res.json()
    assert body["detail"]["code"] == "INTERNAL_ERROR"
    assert "sensitive internal trace details" not in res.text


def test_non_overlapping_backtest_has_zero_repeated_videos() -> None:
    bt_path = settings.reports_dir / "portfolio_backtest.json"
    assert bt_path.exists()
    bts = json.loads(bt_path.read_text(encoding="utf-8"))
    assert len(bts) == 2
    for bt in bts:
        assert bt["regime_label"] == "non_overlapping_primary"
        assert bt["aggregate_summary"]["optimized"]["repeated_observed_videos"] == 0
        assert bt["aggregate_summary"]["baseline_proxy"]["repeated_observed_videos"] == 0


def test_legacy_v1_artifacts_are_blocked_by_production_predictor() -> None:
    import pytest

    from ml.predictor import ModelNotReadyError, QuantilePredictor

    legacy_dir = settings.model_artifacts_dir / "v1_legacy"
    if not (legacy_dir / "model_p50.cbm").exists():
        pytest.skip("Archived v1_legacy directory not present.")

    blocked = QuantilePredictor(legacy_dir)
    with pytest.raises(ModelNotReadyError, match="Legacy v1 or non-strict"):
        blocked.load()


def test_strict_v2_reproducible_inference_across_real_creators() -> None:
    import pandas as pd

    from ml.predictor import QuantilePredictor

    post_path = settings.data_dir / "processed" / "post_training_data.csv"
    predictor = QuantilePredictor(settings.model_artifacts_dir)
    assert predictor.model_version == "catboost_strict_prepublication_v2"
    assert len(predictor.feature_names) == 25

    df = pd.read_csv(post_path)
    sample = (
        df.loc[(df["split"] == "test") & (df["prior_post_count"] >= 3)]
        .drop_duplicates(subset=["creator_id"])
        .head(5)
        .to_dict(orient="records")
    )
    first = predictor.predict(sample)
    second = predictor.predict(sample)
    assert len(first) == 5
    for a, b in zip(first, second, strict=True):
        assert a == b
        assert a["model_version"] == "catboost_strict_prepublication_v2"
        assert 0.0 <= a["predicted_views_low"] <= a["predicted_views_median"] <= a["predicted_views_high"]

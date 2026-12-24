import json
import shutil
from pathlib import Path

import pytest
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


def test_train_serving_parity_exact_across_eligibility_groups() -> None:
    import numpy as np
    import pandas as pd

    from ml.feature_engineering import (
        STRICT_FEATURE_COLUMNS,
        compute_creator_features_from_prior_snapshots,
        compute_effective_observation_time,
    )
    from ml.portfolio_backtest import load_serving_history_and_categories
    from ml.predictor import QuantilePredictor

    processed_dir = settings.data_dir / "processed"
    hist_path = processed_dir / "creator_history_snapshots.csv.gz"
    if not hist_path.exists():
        pytest.skip("creator_history_snapshots.csv.gz not present.")

    post_df = pd.read_csv(processed_dir / "post_training_data.csv")
    hist_df, _, _ = load_serving_history_and_categories(processed_dir)
    hist_df["effective_observed_at"] = compute_effective_observation_time(hist_df["observed_at"])
    hist_df["_pub_ts"] = pd.to_datetime(hist_df["published_at"], utc=True)

    by_cid = {
        str(cid): grp.sort_values(["effective_observed_at", "_pub_ts", "video_id"])
        for cid, grp in hist_df.groupby("creator_id", sort=False)
    }

    test_df = post_df.loc[post_df["split"] == "test"].copy()
    groups = [
        test_df.loc[test_df["prior_post_count"] == 0].head(10),
        test_df.loc[test_df["prior_post_count"] == 1].head(10),
        test_df.loc[test_df["prior_post_count"] == 2].head(10),
        test_df.loc[test_df["prior_post_count"] >= 3].head(25),
    ]
    sample_df = pd.concat(groups, ignore_index=True)

    srv_rows = []
    for row in sample_df.itertuples(index=False):
        cid = str(row.creator_id)
        t_pub = pd.Timestamp(row.published_at)
        grp = by_cid.get(cid)
        if grp is not None:
            prior_snaps = grp.loc[
                (grp["video_id"] != str(row.video_id)) & (grp["effective_observed_at"] <= t_pub)
            ]
        else:
            prior_snaps = pd.DataFrame()

        serving = compute_creator_features_from_prior_snapshots(prior_snaps, t_pub)
        srv_rows.append(serving)
        for feat in STRICT_FEATURE_COLUMNS:
            v_off = getattr(row, feat)
            v_srv = serving[feat]
            if pd.isna(v_off) and pd.isna(v_srv):
                continue
            assert not (pd.isna(v_off) or pd.isna(v_srv)), f"NaN mismatch for {cid} {feat}"
            assert float(v_srv) == pytest.approx(float(v_off), abs=1e-9)

    predictor = QuantilePredictor(settings.model_artifacts_dir)
    p_off = predictor.predict_frame(sample_df)
    p_srv = predictor.predict_frame(pd.DataFrame(srv_rows))
    for col in ("predicted_views_low", "predicted_views_median", "predicted_views_high"):
        assert np.allclose(p_off[col].to_numpy(), p_srv[col].to_numpy(), rtol=0.0, atol=1e-6)


def test_missing_value_behavior_and_eligibility_across_history_depths() -> None:
    import pandas as pd

    from agents.campaign_auditor import CampaignAuditorAgent
    from agents.influencer_intel import InfluencerIntelAgent
    from ml.feature_engineering import STRICT_FEATURE_COLUMNS
    from ml.predictor import QuantilePredictor
    from schemas import ParsedBrief

    post_df = pd.read_csv(settings.data_dir / "processed" / "post_training_data.csv")
    test_df = post_df.loc[post_df["split"] == "test"].copy()
    predictor = QuantilePredictor(settings.model_artifacts_dir)
    intel = InfluencerIntelAgent(settings.model_artifacts_dir)
    auditor = CampaignAuditorAgent()
    brief = ParsedBrief(raw_brief="Test India ₹10 lakh", objective="Test", budget_inr=1_000_000.0)

    rep_rows = []
    for k in (0, 1, 2, 3):
        sub = (
            test_df.loc[test_df["prior_post_count"] == k]
            if k < 3
            else test_df.loc[test_df["prior_post_count"] >= 3]
        )
        assert not sub.empty
        row_dict = sub.iloc[0].to_dict()
        row_dict["primary_category"] = str(row_dict.get("category_name", "Education"))
        row_dict["available_categories"] = row_dict["primary_category"]
        rep_rows.append((k, row_dict))

        # CatBoost handles native NaN preservation across all 4 history depths
        p = predictor.predict([row_dict])[0]
        assert 0.0 <= p["predicted_views_low"] <= p["predicted_views_median"] <= p["predicted_views_high"]

    # Check exact missing-feature preservation for k=0 (18 NaN) and k=1 (4 dispersion/cadence NaN)
    row_0 = dict(rep_rows[0][1])
    row_1 = dict(rep_rows[1][1])
    assert sum(pd.isna(row_0[f]) for f in STRICT_FEATURE_COLUMNS) == 18
    assert pd.isna(row_1["prev_5_std_views"])
    assert pd.isna(row_1["prev_5_cv_views"])
    assert pd.isna(row_1["hist_std_pub_hour_utc"])
    assert pd.isna(row_1["hist_mean_posting_interval_days"])

    # Eligibility rules: k=0 rejected by Intel & Auditor, k=1 marked insufficient_evidence, k>=2 eligible
    intel_rep = intel.analyze(brief, [r for _, r in rep_rows])
    scored_ids = {f["creator_id"] for f in intel_rep.findings}
    assert row_0["creator_id"] not in scored_ids or row_0["creator_id"] in {
        r["creator_id"] for _, r in rep_rows[1:]
    }
    audit_rep = auditor.analyze(brief, [r for _, r in rep_rows])
    statuses = [f["eligibility_status"] for f in audit_rep.findings]
    assert statuses[0] == "ineligible"
    assert statuses[1] == "insufficient_evidence"
    assert statuses[2] in {"eligible", "review_required"}
    assert statuses[3] in {"eligible", "review_required"}


def test_compact_history_artifact_no_pii_and_zero_future_leakage() -> None:
    import pandas as pd

    from ml.feature_engineering import STRICT_FEATURE_COLUMNS
    from ml.portfolio_backtest import (
        build_as_of_creator_features,
        load_serving_history_and_categories,
    )

    processed_dir = settings.data_dir / "processed"
    hist_path = processed_dir / "creator_history_snapshots.csv.gz"
    if not hist_path.exists():
        pytest.skip("creator_history_snapshots.csv.gz not present.")

    hist_df, cat_names, _ = load_serving_history_and_categories(processed_dir)
    forbidden_cols = {"channelId", "channelTitle", "channel_id", "channel_title", "title", "description", "tags"}
    assert forbidden_cols.isdisjoint(set(hist_df.columns))
    assert pd.to_datetime(hist_df["observed_at"], utc=True).max() <= pd.Timestamp("2024-04-15T23:59:59Z")

    # Verify same-day midnight ceiling prevents future leakage into midday forecast
    sample_vid = hist_df.iloc[0].copy()
    sample_vid["creator_id"] = "CR-LEAKTEST"
    sample_vid["video_id"] = "vid_day0"
    sample_vid["published_at"] = "2023-08-01T08:00:00Z"
    sample_vid["observed_at"] = "2023-08-01T00:00:00Z"  # midnight date -> 23:59:59Z ceiling
    future_vid = sample_vid.copy()
    future_vid["video_id"] = "vid_future"
    future_vid["published_at"] = "2023-08-02T08:00:00Z"
    future_vid["observed_at"] = "2023-08-03T00:00:00Z"
    mini = pd.DataFrame([sample_vid, future_vid])

    # Before 23:59:59Z on Aug 1 -> midnight snapshot must NOT be included
    midday = build_as_of_creator_features(
        mini, as_of_ts=pd.Timestamp("2023-08-01T12:00:00Z"), lookback_days=30, min_prior_posts=1
    )
    assert midday == []

    # At 2023-08-02T00:00:00Z -> Aug 1 post included, Aug 3 future post excluded
    after = build_as_of_creator_features(
        mini, as_of_ts=pd.Timestamp("2023-08-02T00:00:00Z"), lookback_days=30, min_prior_posts=1, category_names=cat_names
    )
    assert len(after) == 1
    assert after[0]["prior_post_count"] == 1
    assert set(STRICT_FEATURE_COLUMNS).issubset(set(after[0].keys()))


def test_deployment_packaging_relative_paths_and_dockerignore(monkeypatch) -> None:
    from schemas import CampaignPlanRequest

    backend_root = Path(__file__).resolve().parent.parent
    dockerignore_path = backend_root / ".dockerignore"
    assert dockerignore_path.exists()
    di_text = dockerignore_path.read_text(encoding="utf-8")
    for required_rule in ("data/raw/", "data/internal/", ".venv/", "!data/processed/creator_history_snapshots.csv.gz", "!artifacts/"):
        assert required_rule in di_text

    snap_path = backend_root / "data" / "processed" / "creator_history_snapshots.csv.gz"
    if not snap_path.exists():
        pytest.skip("creator_history_snapshots.csv.gz not present.")

    # Simulate Render/Docker runtime with relative paths from backend root
    monkeypatch.chdir(backend_root)
    rel_orch = CampaignOrchestrator(
        Settings(
            data_dir=Path("data"),
            model_artifacts_dir=Path("artifacts"),
            reports_dir=Path("artifacts"),
        )
    )
    h = rel_orch.health()
    assert h.dataset_ready is True
    assert h.model_ready is True

    _, hit1 = rel_orch.get_creators(limit=5)
    _, hit2 = rel_orch.get_creators(limit=5)
    assert hit1 is False
    assert hit2 is True
    assert len(rel_orch._history_cache) == 1

    plan = rel_orch.plan_campaign(
        CampaignPlanRequest(
            brief="Launching an affordable sunscreen for college students in India.",
            budget_inr=600_000.0,
        )
    )
    assert plan.total_allocated_inr <= 600_000.0
    assert plan.total_creators_selected >= 1


def test_backtest_robustness_contains_reversal_and_controlled_experiments() -> None:
    rob_path = settings.reports_dir / "backtest_robustness.json"
    if not rob_path.exists():
        pytest.skip("backtest_robustness.json not present.")
    rob = json.loads(rob_path.read_text(encoding="utf-8"))
    assert "reversal_decomposition" in rob
    assert "controlled_experiments" in rob
    assert len(rob["reversal_decomposition"]) == 2
    assert len(rob["controlled_experiments"]) == 2

    for block in rob["controlled_experiments"]:
        assert block["num_cutoffs"] == 6
        variants = block["variants"]
        assert len(variants) >= 6
        for v in variants:
            assert v["total_unobserved_slots"] == v["total_selected_slots"] - v["total_observed_posts"]
            assert v["total_simulated_spend_inr"] <= block["budget_inr"] * block["num_cutoffs"] + 1e-6

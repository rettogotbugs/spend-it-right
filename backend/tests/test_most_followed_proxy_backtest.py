import json

import pandas as pd
import pytest

from config import settings
from ml.portfolio_backtest import (
    _evaluate_selected_on_future_window,
    _select_top_historical_reach_baseline,
    build_as_of_creator_features,
    check_historical_subscriber_availability,
    run_rolling_portfolio_backtest,
)
from optimizer.pricing import load_pricing_config, simulate_creator_price_inr
from optimizer.scoring import score_creator_candidate


def test_real_dataset_has_no_historical_subscriber_fields_and_labels_proxy_honestly() -> None:
    proc = settings.data_dir / "processed"
    post_df = pd.read_csv(proc / "post_training_data.csv")
    cat_df = pd.read_csv(proc / "creator_catalog.csv")
    hist_df = pd.read_csv(proc / "creator_history_snapshots.csv.gz", nrows=5)

    for df in (post_df, cat_df, hist_df):
        sub_cols = [c for c in df.columns if any(k in c.lower() for k in ("sub", "follow", "fan"))]
        assert sub_cols == []

    status = check_historical_subscriber_availability(post_df, cat_df)
    assert status["subscriber_baseline_available"] is False
    assert status["proxy_strategy_name"] == "Top Historical Reach (Proxy)"
    assert "no historical subscriber counts" in status["reason"]
    assert status["missing_data_requirement"]

    bt_path = settings.reports_dir / "portfolio_backtest.json"
    if bt_path.exists():
        bts = json.loads(bt_path.read_text(encoding="utf-8"))
        for bt in bts:
            assert bt["subscriber_baseline_status"]["subscriber_baseline_available"] is False
            assert bt["aggregate_summary"]["baseline_proxy"]["strategy_name"] == "Top Historical Reach (Proxy)"
            assert "Most-Followed" not in bt["aggregate_summary"]["baseline_proxy"]["strategy_name"]


def test_future_follower_count_only_without_catalog_support_is_rejected() -> None:
    # Even if an ad-hoc frame carries an undocumented subscriber column in only one table,
    # baseline availability must remain False unless verified in both post history and catalog.
    post_only = pd.DataFrame([{"creator_id": "CR-001", "subscriber_count": 1_000_000}])
    catalog_no_sub = pd.DataFrame([{"creator_id": "CR-001", "primary_category": "Education"}])
    res = check_historical_subscriber_availability(post_only, catalog_no_sub)
    assert res["subscriber_baseline_available"] is False


def test_proxy_selection_ignores_future_performance_and_enforces_cutoff() -> None:
    t_cut = pd.Timestamp("2023-07-15T00:00:00Z")
    history_df = pd.DataFrame(
        [
            # CR-A: modest history before cutoff, massive post AFTER cutoff (must not leak)
            {
                "video_id": "a1",
                "creator_id": "CR-A",
                "published_at": "2023-06-01T10:00:00Z",
                "observed_at": "2023-06-07T00:00:00Z",
                "category_id": 27,
                "view_count": 300_000,
                "likes": 12_000,
                "comment_count": 600,
            },
            {
                "video_id": "a2",
                "creator_id": "CR-A",
                "published_at": "2023-06-15T10:00:00Z",
                "observed_at": "2023-06-21T00:00:00Z",
                "category_id": 27,
                "view_count": 300_000,
                "likes": 12_000,
                "comment_count": 600,
            },
            {
                "video_id": "a3_future",
                "creator_id": "CR-A",
                "published_at": "2023-07-20T10:00:00Z",
                "observed_at": "2023-07-27T00:00:00Z",
                "category_id": 27,
                "view_count": 90_000_000,
                "likes": 3_000_000,
                "comment_count": 100_000,
            },
            # CR-B: consistently higher historical reach before cutoff
            {
                "video_id": "b1",
                "creator_id": "CR-B",
                "published_at": "2023-06-05T10:00:00Z",
                "observed_at": "2023-06-11T00:00:00Z",
                "category_id": 27,
                "view_count": 2_000_000,
                "likes": 80_000,
                "comment_count": 3_000,
            },
            {
                "video_id": "b2",
                "creator_id": "CR-B",
                "published_at": "2023-06-20T10:00:00Z",
                "observed_at": "2023-06-26T00:00:00Z",
                "category_id": 27,
                "view_count": 2_200_000,
                "likes": 90_000,
                "comment_count": 3_500,
            },
        ]
    )

    feats = build_as_of_creator_features(history_df, as_of_ts=t_cut, lookback_days=180, min_prior_posts=2)
    by_id = {r["creator_id"]: r for r in feats}
    assert by_id["CR-A"]["prior_post_count"] == 2
    assert by_id["CR-A"]["prev_all_median_views"] == pytest.approx(300_000.0)
    assert by_id["CR-B"]["prev_all_median_views"] == pytest.approx(2_100_000.0)

    cfg = load_pricing_config()
    pool = []
    for cid, row in by_id.items():
        price = simulate_creator_price_inr(
            creator_id=cid,
            historical_median_views=row["prev_all_median_views"],
            recent_median_views=row["prev_5_median_views"],
            historical_post_count=int(row["prior_post_count"]),
            config=cfg,
        )
        pool.append(
            score_creator_candidate(
                creator_id=cid,
                primary_category="Education",
                predicted_views_low=row["prev_all_median_views"] * 0.8,
                predicted_views_median=row["prev_all_median_views"],
                predicted_views_high=row["prev_all_median_views"] * 1.4,
                historical_baseline_views=row["prev_all_median_views"],
                estimated_fee_inr=price.estimated_fee_inr,
                campaign_fit_score=1.0,
                trend_score=0.5,
                reliability_score=0.9,
                evidence_count=int(row["prior_post_count"]),
            )
        )

    sel, spent, unalloc = _select_top_historical_reach_baseline(
        pool, budget_inr=100_000.0, max_spend_share_per_creator=0.95, min_evidence_count=2
    )
    assert [c.creator_id for c in sel] == ["CR-B"]
    assert spent <= 100_000.0
    assert spent + unalloc == pytest.approx(100_000.0)


def test_proxy_selector_budget_integrity_no_duplicates_and_evidence_floor() -> None:
    dup_low_ev = [
        score_creator_candidate("CR-1", "Education", 400_000, 600_000, 900_000, 8_000_000, 100_000.33, 1.0, 0.5, 0.9, 5),
        score_creator_candidate("CR-1", "Education", 400_000, 600_000, 900_000, 8_000_000, 100_000.33, 1.0, 0.5, 0.9, 5),
        score_creator_candidate("CR-2", "Education", 400_000, 600_000, 900_000, 10_000_000, 150_000.0, 1.0, 0.5, 0.9, 1),  # below min_evidence=3
        score_creator_candidate("CR-3", "Education", 400_000, 600_000, 900_000, 5_000_000, 200_000.0, 1.0, 0.5, 0.9, 4),  # 100000.33 + 200000.0 exceeds 300k
        score_creator_candidate("CR-4", "Education", 400_000, 600_000, 900_000, 4_000_000, 199_999.50, 1.0, 0.5, 0.9, 4),
    ]
    sel, spent, unalloc = _select_top_historical_reach_baseline(
        dup_low_ev,
        budget_inr=300_000.0,
        max_spend_share_per_creator=0.75,
        min_evidence_count=3,
    )
    ids = [c.creator_id for c in sel]
    assert len(ids) == len(set(ids))
    assert "CR-2" not in ids
    assert "CR-3" not in ids
    assert set(ids) == {"CR-1", "CR-4"}
    assert spent <= 300_000.0
    assert spent + unalloc == pytest.approx(300_000.0)


def test_real_rolling_backtest_consistent_windows_budget_pricing_and_reproducibility() -> None:
    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Trained models not available.")

    post_df = pd.read_csv(settings.data_dir / "processed" / "post_training_data.csv")
    assert post_df["target_observation_age_days"].between(5.0, 9.0).all()

    cutoffs = ("2023-06-25T00:00:00Z", "2023-12-22T00:00:00Z")
    run1 = run_rolling_portfolio_backtest(
        budget_inr=1_000_000.0,
        eval_window_days=45,
        cutoff_dates_utc=cutoffs,
    )
    run2 = run_rolling_portfolio_backtest(
        budget_inr=1_000_000.0,
        eval_window_days=45,
        cutoff_dates_utc=cutoffs,
    )
    assert run1 == run2
    assert run1["budget_inr"] == 1_000_000.0
    assert run1["pricing_model_version"] == load_pricing_config()["pricing_model_version"]
    assert run1["pricing_is_simulated"] is True
    assert run1["subscriber_baseline_status"]["subscriber_baseline_available"] is False

    for c in run1["cutoffs"]:
        assert c["optimized"]["allocated_inr"] <= 1_000_000.0
        assert c["baseline_proxy"]["allocated_inr"] <= 1_000_000.0
        assert c["optimized"]["allocated_inr"] + c["optimized"]["unallocated_inr"] == pytest.approx(1_000_000.0)
        assert c["baseline_proxy"]["allocated_inr"] + c["baseline_proxy"]["unallocated_inr"] == pytest.approx(1_000_000.0)


def test_future_window_evaluation_uses_first_post_in_window_only() -> None:
    c1 = score_creator_candidate("CR-1", "Education", 1, 2, 3, 2, 100_000.0, 1.0, 0.5, 0.9, 5)
    future_df = pd.DataFrame(
        [
            {"creator_id": "CR-1", "video_id": "v_early", "published_at": "2023-07-02T00:00:00Z", "target_views_7d": 500_000},
            {"creator_id": "CR-1", "video_id": "v_later", "published_at": "2023-07-10T00:00:00Z", "target_views_7d": 9_000_000},
        ]
    )
    ev = _evaluate_selected_on_future_window([c1], future_df)
    assert ev["observed_video_ids"] == ["v_early"]
    assert ev["realized_gross_views"] == pytest.approx(500_000.0)

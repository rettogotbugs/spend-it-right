import json

import numpy as np
import pandas as pd
import pytest

from config import settings
from ml.feature_engineering import compute_creator_recent_average_baseline


def _snap(
    video_id: str,
    creator_id: str,
    published_at: str,
    observed_at: str,
    view_count: int,
) -> dict[str, object]:
    return {
        "video_id": video_id,
        "creator_id": creator_id,
        "published_at": published_at,
        "observed_at": observed_at,
        "view_count": view_count,
    }


def _tgt(video_id: str, creator_id: str, published_at: str) -> dict[str, object]:
    return {
        "video_id": video_id,
        "creator_id": creator_id,
        "published_at": published_at,
    }


def test_excludes_target_post_and_future_posts() -> None:
    snaps = pd.DataFrame(
        [
            _snap("v_past", "CR-001", "2023-01-01T10:00:00Z", "2023-01-07T00:00:00Z", 100_000),
            # Target post itself has a 7-day snapshot in snapshots_df
            _snap("v_target", "CR-001", "2023-02-01T10:00:00Z", "2023-02-08T00:00:00Z", 999_999),
            # Future post
            _snap("v_future", "CR-001", "2023-03-01T10:00:00Z", "2023-03-08T00:00:00Z", 888_888),
        ]
    )
    targets = pd.DataFrame([_tgt("v_target", "CR-001", "2023-02-01T10:00:00Z")])

    res = compute_creator_recent_average_baseline(snaps, targets)
    assert len(res) == 1
    assert bool(res.loc[0, "baseline_available"]) is True
    assert int(res.loc[0, "baseline_history_post_count"]) == 1
    assert float(res.loc[0, "baseline_predicted_views"]) == pytest.approx(100_000.0)


def test_excludes_unobservable_outcomes_and_same_day_midnight_cutoff() -> None:
    snaps = pd.DataFrame(
        [
            # Published Jan 1, observed Jan 7 00:00Z (eff Jan 7 23:59:59Z) -> observable by Feb 10
            _snap("v_obs", "CR-001", "2023-01-01T10:00:00Z", "2023-01-07T00:00:00Z", 200_000),
            # Published Feb 4, observed Feb 10 00:00Z (eff Feb 10 23:59:59Z) -> NOT observable at Feb 10 12:00Z!
            _snap("v_sameday", "CR-001", "2023-02-04T10:00:00Z", "2023-02-10T00:00:00Z", 9_000_000),
            # Published Feb 5, observed Feb 12 00:00Z -> NOT yet observable at Feb 10 12:00Z!
            _snap("v_unobs", "CR-001", "2023-02-05T10:00:00Z", "2023-02-12T00:00:00Z", 8_000_000),
        ]
    )
    targets = pd.DataFrame([_tgt("v_tgt", "CR-001", "2023-02-10T12:00:00Z")])

    res = compute_creator_recent_average_baseline(snaps, targets)
    assert bool(res.loc[0, "baseline_available"]) is True
    assert int(res.loc[0, "baseline_history_post_count"]) == 1
    assert float(res.loc[0, "baseline_predicted_views"]) == pytest.approx(200_000.0)


def test_respects_5_to_9_day_window_without_future_snapshot_selection() -> None:
    snaps = pd.DataFrame(
        [
            # Out-of-window day-2 snapshot (must NOT be used in target-window baseline)
            _snap("v_early_only", "CR-002", "2023-01-01T10:00:00Z", "2023-01-03T00:00:00Z", 50_000),
            # Prior video with 5.4d snapshot observable before cutoff AND 6.4d snapshot after cutoff
            _snap("v_split", "CR-002", "2023-01-10T10:00:00Z", "2023-01-16T00:00:00Z", 400_000),
            _snap("v_split", "CR-002", "2023-01-10T10:00:00Z", "2023-01-17T00:00:00Z", 700_000),
        ]
    )
    # Target published Jan 17 midday -> Jan 17 00:00Z snapshot (eff Jan 17 23:59:59Z) is unobservable,
    # so only the already-observed 5.4d (Jan 16) outcome (400,000) may be used.
    targets = pd.DataFrame([_tgt("v_tgt", "CR-002", "2023-01-17T12:00:00Z")])

    res = compute_creator_recent_average_baseline(snaps, targets)
    assert bool(res.loc[0, "baseline_available"]) is True
    assert int(res.loc[0, "baseline_history_post_count"]) == 1
    assert float(res.loc[0, "baseline_predicted_views"]) == pytest.approx(400_000.0)


def test_averages_latest_five_and_handles_fewer_than_five() -> None:
    snaps = pd.DataFrame(
        [
            _snap("v1", "CR-003", "2023-01-01T10:00:00Z", "2023-01-07T00:00:00Z", 9_999_999),  # oldest (dropped when 6 available)
            _snap("v2", "CR-003", "2023-01-10T10:00:00Z", "2023-01-16T00:00:00Z", 100_000),
            _snap("v3", "CR-003", "2023-01-20T10:00:00Z", "2023-01-26T00:00:00Z", 200_000),
            _snap("v4", "CR-003", "2023-02-01T10:00:00Z", "2023-02-07T00:00:00Z", 300_000),
            _snap("v5", "CR-003", "2023-02-10T10:00:00Z", "2023-02-16T00:00:00Z", 400_000),
            _snap("v6", "CR-003", "2023-02-20T10:00:00Z", "2023-02-26T00:00:00Z", 500_000),
            # Second creator with only 3 eligible posts
            _snap("c4_1", "CR-004", "2023-01-01T10:00:00Z", "2023-01-07T00:00:00Z", 100_000),
            _snap("c4_2", "CR-004", "2023-01-15T10:00:00Z", "2023-01-21T00:00:00Z", 200_000),
            _snap("c4_3", "CR-004", "2023-02-01T10:00:00Z", "2023-02-07T00:00:00Z", 600_000),
        ]
    )
    targets = pd.DataFrame(
        [
            _tgt("tgt_cr3", "CR-003", "2023-03-01T10:00:00Z"),
            _tgt("tgt_cr4", "CR-004", "2023-03-01T10:00:00Z"),
        ]
    )

    res = compute_creator_recent_average_baseline(snaps, targets)
    assert int(res.loc[0, "baseline_history_post_count"]) == 5
    assert float(res.loc[0, "baseline_predicted_views"]) == pytest.approx(300_000.0)
    assert int(res.loc[1, "baseline_history_post_count"]) == 3
    assert float(res.loc[1, "baseline_predicted_views"]) == pytest.approx(300_000.0)


def test_unavailable_history_not_imputed_and_creators_never_mixed() -> None:
    snaps = pd.DataFrame(
        [
            # CR-OTHER has huge history that must NEVER leak into CR-COLD or CR-EARLY
            _snap("o1", "CR-OTHER", "2023-01-01T10:00:00Z", "2023-01-07T00:00:00Z", 5_000_000),
            # CR-EARLY only has an early day-2 trending snapshot, no 5-9d outcome yet
            _snap("e1", "CR-EARLY", "2023-01-05T10:00:00Z", "2023-01-07T00:00:00Z", 450_000),
        ]
    )
    targets = pd.DataFrame(
        [
            _tgt("t_cold", "CR-COLD", "2023-02-01T10:00:00Z"),
            _tgt("t_early", "CR-EARLY", "2023-02-01T10:00:00Z"),
        ]
    )

    res = compute_creator_recent_average_baseline(snaps, targets)
    for idx in (0, 1):
        assert bool(res.loc[idx, "baseline_available"]) is False
        assert np.isnan(res.loc[idx, "baseline_predicted_views"])
        assert int(res.loc[idx, "baseline_history_post_count"]) == 0
    assert res.loc[0, "baseline_exclusion_reason"] == "no_prior_observed_posts"
    assert res.loc[1, "baseline_exclusion_reason"] == "prior_snapshots_lack_observable_5_to_9d_outcome"


def test_baseline_is_deterministic_across_input_ordering() -> None:
    snaps = pd.DataFrame(
        [
            _snap("v1", "CR-005", "2023-01-01T10:00:00Z", "2023-01-07T00:00:00Z", 120_000),
            _snap("v2", "CR-005", "2023-01-10T10:00:00Z", "2023-01-16T00:00:00Z", 240_000),
            _snap("v2", "CR-005", "2023-01-10T10:00:00Z", "2023-01-17T00:00:00Z", 280_000),
            _snap("v3", "CR-005", "2023-01-20T10:00:00Z", "2023-01-27T00:00:00Z", 360_000),
        ]
    )
    targets = pd.DataFrame([_tgt("t_det", "CR-005", "2023-02-01T10:00:00Z")])

    res_a = compute_creator_recent_average_baseline(snaps, targets)
    res_b = compute_creator_recent_average_baseline(snaps.iloc[::-1].reset_index(drop=True), targets)
    assert float(res_a.loc[0, "baseline_predicted_views"]) == pytest.approx(
        float(res_b.loc[0, "baseline_predicted_views"])
    )


def test_real_evaluation_report_aligns_catboost_and_recent_average_common_subset() -> None:
    eval_path = settings.model_artifacts_dir / "evaluation.json"
    if not eval_path.exists():
        pytest.skip("Real evaluation.json not present.")

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    rac = ev["recent_average_comparison"]
    assert rac["total_test_samples"] == 1207
    assert rac["common_sample_size"] == 1043
    assert rac["unavailable_sample_size"] == 164
    assert (
        rac["unavailable_cold_start_no_snapshots"] + rac["unavailable_no_observable_5_to_9d_outcome"]
        == rac["unavailable_sample_size"]
    )
    assert rac["baseline_coverage_pct"] == pytest.approx(86.41, abs=0.01)
    assert rac["catboost_all_test"]["sample_size"] == 1207
    assert rac["catboost_common_subset"]["sample_size"] == rac["recent_average_baseline"]["sample_size"]

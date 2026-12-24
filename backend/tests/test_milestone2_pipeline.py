from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data_pipeline import (
    anonymize_creators,
    build_creator_catalog,
    deduplicate_snapshots,
    normalize_raw_dataframe,
    parse_utc_timestamp,
    select_eligible_seven_day_targets,
)
from ml.feature_engineering import (
    build_historical_features,
    compute_effective_observation_time,
    split_chronologically,
)


def test_date_parsing_supports_iso_and_legacy_formats() -> None:
    iso_ts = parse_utc_timestamp("2023-08-14T10:15:30Z")
    legacy_ts = parse_utc_timestamp("20.12.08")
    assert iso_ts == pd.Timestamp("2023-08-14T10:15:30Z")
    assert legacy_ts == pd.Timestamp("2020-08-12T00:00:00Z")
    assert pd.isna(parse_utc_timestamp(""))


def test_duplicate_handling_keeps_highest_engagement_snapshot() -> None:
    df = pd.DataFrame(
        [
            {
                "video_id": "v1",
                "observed_at": pd.Timestamp("2023-01-05T00:00:00Z"),
                "view_count": 1000,
                "likes": 50,
                "comment_count": 5,
            },
            {
                "video_id": "v1",
                "observed_at": pd.Timestamp("2023-01-05T00:00:00Z"),
                "view_count": 1450,
                "likes": 75,
                "comment_count": 9,
            },
            {
                "video_id": "v1",
                "observed_at": pd.Timestamp("2023-01-05T00:00:00Z"),
                "view_count": 1450,
                "likes": 75,
                "comment_count": 9,
            },
        ]
    )
    dedup, exact_dups, removed = deduplicate_snapshots(df)
    assert exact_dups == 1
    assert removed == 2
    assert len(dedup) == 1
    assert dedup.iloc[0]["view_count"] == 1450


def test_creator_anonymization_strips_identifying_columns() -> None:
    df = pd.DataFrame(
        [
            {"video_id": "v1", "channel_id": "UC_Z", "channel_title": "Z Channel"},
            {"video_id": "v2", "channel_id": "UC_A", "channel_title": "A Channel"},
            {"video_id": "v3", "channel_id": "UC_Z", "channel_title": "Z Channel"},
        ]
    )
    anon_df, mapping = anonymize_creators(df)
    assert "channel_id" not in anon_df.columns
    assert "channel_title" not in anon_df.columns
    assert anon_df["creator_id"].tolist() == ["CR-002", "CR-001", "CR-002"]
    assert mapping["CR-001"]["source_channel_id"] == "UC_A"
    assert mapping["CR-002"]["source_channel_title"] == "Z Channel"


def test_cohort_cutoff_excludes_dec_2026_and_seven_day_eligibility() -> None:
    raw = pd.DataFrame(
        [
            # Pre-cutoff video with 3 snapshots: day 2, day 6.8 (closest to 7), day 8.8
            {
                "video_id": "v_elig",
                "channelId": "UC1",
                "channelTitle": "Chan 1",
                "publishedAt": "2024-03-01T04:00:00Z",
                "trending_date": "2024-03-03T00:00:00Z",
                "view_count": 10_000,
                "likes": 500,
                "comment_count": 20,
                "categoryId": 28,
                "title": "Test 1",
            },
            {
                "video_id": "v_elig",
                "channelId": "UC1",
                "channelTitle": "Chan 1",
                "publishedAt": "2024-03-01T04:00:00Z",
                "trending_date": "2024-03-08T00:00:00Z",
                "view_count": 52_000,
                "likes": 2500,
                "comment_count": 110,
                "categoryId": 28,
                "title": "Test 1",
            },
            {
                "video_id": "v_elig",
                "channelId": "UC1",
                "channelTitle": "Chan 1",
                "publishedAt": "2024-03-01T04:00:00Z",
                "trending_date": "2024-03-10T00:00:00Z",
                "view_count": 61_000,
                "likes": 2800,
                "comment_count": 120,
                "categoryId": 28,
                "title": "Test 1",
            },
            # Excluded video: only observed at day 2 (< 5 days)
            {
                "video_id": "v_short",
                "channelId": "UC1",
                "channelTitle": "Chan 1",
                "publishedAt": "2024-03-15T00:00:00Z",
                "trending_date": "2024-03-17T00:00:00Z",
                "view_count": 20_000,
                "likes": 900,
                "comment_count": 40,
                "categoryId": 28,
                "title": "Short window",
            },
            # Post-cutoff Dec 2026 record that MUST be excluded
            {
                "video_id": "v_2026",
                "channelId": "UC1",
                "channelTitle": "Chan 1",
                "publishedAt": "2026-12-06T00:00:00Z",
                "trending_date": "2026-12-13T00:00:00Z",
                "view_count": 99_000,
                "likes": 4000,
                "comment_count": 200,
                "categoryId": 28,
                "title": "Future regime",
            },
        ]
    )
    norm_df, stats, _ = normalize_raw_dataframe(raw, category_map={28: "Science & Technology"})
    assert stats["excluded_dec_2026_onward_rows"] == 1
    assert "v_2026" not in set(norm_df["video_id"])

    targets, report = select_eligible_seven_day_targets(norm_df)
    assert report["total_candidate_videos"] == 2
    assert report["eligible_videos"] == 1
    assert report["excluded_videos"] == 1
    assert targets.iloc[0]["video_id"] == "v_elig"
    assert targets.iloc[0]["target_views_7d"] == 52_000
    assert targets.iloc[0]["target_observation_age_days"] == pytest.approx(6.833333, rel=1e-4)


def test_point_in_time_features_prevent_same_day_midnight_and_future_leakage() -> None:
    # Check effective observation ceiling for midnight vs exact timestamp
    eff = compute_effective_observation_time(
        pd.Series(["2024-02-10T00:00:00Z", "2024-02-10T09:30:00Z"])
    )
    assert eff.iloc[0] == pd.Timestamp("2024-02-10T23:59:59Z")
    assert eff.iloc[1] == pd.Timestamp("2024-02-10T09:30:00Z")

    snapshots = pd.DataFrame(
        [
            # Prior video v0 with two snapshots strictly before v_target publication (2024-02-10T12:00Z)
            {
                "video_id": "v0",
                "creator_id": "CR-001",
                "published_at": "2024-02-01T10:00:00Z",
                "observed_at": "2024-02-03T00:00:00Z",
                "category_id": 28,
                "category_name": "Tech",
                "view_count": 10_000,
                "likes": 500,
                "comment_count": 20,
                "title": "Prior vid",
                "tags": "ai|ml",
                "description": "desc",
            },
            {
                "video_id": "v0",
                "creator_id": "CR-001",
                "published_at": "2024-02-01T10:00:00Z",
                "observed_at": "2024-02-07T00:00:00Z",
                "category_id": 28,
                "category_name": "Tech",
                "view_count": 25_000,
                "likes": 1250,
                "comment_count": 50,
                "title": "Prior vid",
                "tags": "ai|ml",
                "description": "desc",
            },
            # v0 snapshot on same calendar day as target (midnight 2024-02-10T00:00:00Z -> ceiling 23:59:59Z > 12:00Z)
            # MUST NOT LEAK into v_target features!
            {
                "video_id": "v0",
                "creator_id": "CR-001",
                "published_at": "2024-02-01T10:00:00Z",
                "observed_at": "2024-02-10T00:00:00Z",
                "category_id": 28,
                "category_name": "Tech",
                "view_count": 999_999,
                "likes": 99_999,
                "comment_count": 9999,
                "title": "Prior vid",
                "tags": "ai|ml",
                "description": "desc",
            },
            # Target video's own snapshot MUST NOT leak into its own features
            {
                "video_id": "v_target",
                "creator_id": "CR-001",
                "published_at": "2024-02-10T12:00:00Z",
                "observed_at": "2024-02-17T00:00:00Z",
                "category_id": 28,
                "category_name": "Tech",
                "view_count": 888_888,
                "likes": 40_000,
                "comment_count": 1000,
                "title": "Target post!",
                "tags": "python",
                "description": "",
            },
            # Future video published AFTER target MUST NOT leak
            {
                "video_id": "v_future",
                "creator_id": "CR-001",
                "published_at": "2024-02-20T10:00:00Z",
                "observed_at": "2024-02-27T00:00:00Z",
                "category_id": 28,
                "category_name": "Tech",
                "view_count": 777_777,
                "likes": 30_000,
                "comment_count": 500,
                "title": "Future",
                "tags": "[none]",
                "description": "",
            },
        ]
    )
    targets = pd.DataFrame(
        [
            # Cold-start target (v0 itself has 0 prior posts)
            {
                "video_id": "v0",
                "creator_id": "CR-001",
                "published_at": "2024-02-01T10:00:00Z",
                "observed_at": "2024-02-07T00:00:00Z",
                "target_observation_age_days": 5.58,
                "target_views_7d": 25_000,
                "category_id": 28,
                "category_name": "Tech",
                "title": "Prior vid",
                "tags": "ai|ml",
                "description": "desc",
            },
            {
                "video_id": "v_target",
                "creator_id": "CR-001",
                "published_at": "2024-02-10T12:00:00Z",
                "observed_at": "2024-02-17T00:00:00Z",
                "target_observation_age_days": 6.5,
                "target_views_7d": 888_888,
                "category_id": 28,
                "category_name": "Tech",
                "title": "Target post!",
                "tags": "python",
                "description": "",
            },
        ]
    )

    feats = build_historical_features(snapshots, targets)
    row_v0 = feats.loc[feats["video_id"] == "v0"].iloc[0]
    assert row_v0["prior_post_count"] == 0
    assert row_v0["has_prior_history"] == 0
    assert np.isnan(row_v0["prev_5_median_views"])
    assert np.isnan(row_v0["hist_like_to_view_ratio"])

    row_tgt = feats.loc[feats["video_id"] == "v_target"].iloc[0]
    # Only v0's Feb 3 & Feb 7 snapshots are strictly causal (2 snapshots collapsed to 1 prior post)
    assert row_tgt["prior_snapshot_count"] == 2
    assert row_tgt["prior_post_count"] == 1
    assert row_tgt["prev_5_median_views"] == 25_000.0
    assert np.isnan(row_tgt["prev_5_std_views"])  # Only 1 prior post -> std preserved as NaN


def test_chronological_split_strictly_orders_timestamps_and_respects_ties() -> None:
    df = pd.DataFrame(
        [
            {"video_id": f"v{i}", "published_at": ts, "val": i}
            for i, ts in enumerate(
                [
                    "2024-01-01T00:00:00Z",
                    "2024-01-02T00:00:00Z",
                    "2024-01-03T00:00:00Z",
                    "2024-01-04T00:00:00Z",
                    "2024-01-04T00:00:00Z",  # tie at boundary
                    "2024-01-05T00:00:00Z",
                    "2024-01-06T00:00:00Z",
                    "2024-01-07T00:00:00Z",
                    "2024-01-08T00:00:00Z",
                    "2024-01-09T00:00:00Z",
                ]
            )
        ]
    )
    split = split_chronologically(df, train_frac=0.40, val_frac=0.30)
    max_train = pd.to_datetime(split.train["published_at"], utc=True).max()
    min_val = pd.to_datetime(split.validation["published_at"], utc=True).min()
    max_val = pd.to_datetime(split.validation["published_at"], utc=True).max()
    min_test = pd.to_datetime(split.test["published_at"], utc=True).min()
    assert max_train < min_val
    assert max_val < min_test


def test_creator_catalog_marks_insufficient_history() -> None:
    snapshots = pd.DataFrame(
        [
            {
                "video_id": f"v{i}",
                "creator_id": "CR-001",
                "published_at": f"2024-01-{i + 1:02d}T00:00:00Z",
                "observed_at": f"2024-01-{i + 8:02d}T00:00:00Z",
                "category_id": 28,
                "category_name": "Tech",
                "view_count": 1000 * (i + 1),
                "likes": 50,
                "comment_count": 5,
            }
            for i in range(5)
        ]
        + [
            {
                "video_id": "vs1",
                "creator_id": "CR-002",
                "published_at": "2024-01-01T00:00:00Z",
                "observed_at": "2024-01-02T00:00:00Z",
                "category_id": 10,
                "category_name": "Music",
                "view_count": 5000,
                "likes": 100,
                "comment_count": 10,
            }
        ]
    )
    post_training = pd.DataFrame(
        [
            {"video_id": "v0", "creator_id": "CR-001", "split": "train"},
            {"video_id": "v1", "creator_id": "CR-001", "split": "test"},
        ]
    )
    catalog = build_creator_catalog(snapshots, post_training)
    c1 = catalog.loc[catalog["creator_id"] == "CR-001"].iloc[0]
    c2 = catalog.loc[catalog["creator_id"] == "CR-002"].iloc[0]
    assert c1["evidence_sufficiency"] == "sufficient"
    assert c2["evidence_sufficiency"] == "insufficient"


def test_real_processed_artifacts_pass_leakage_audit_if_present() -> None:
    processed_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    train_csv = processed_dir / "post_training_data.csv"
    catalog_csv = processed_dir / "creator_catalog.csv"
    if not train_csv.exists():
        pytest.skip("Processed dataset not generated in this environment.")

    df = pd.read_csv(train_csv)
    assert (df["target_observation_age_days"] >= 5.0).all()
    assert (df["target_observation_age_days"] <= 9.0).all()
    assert (pd.to_datetime(df["target_observed_at"], utc=True) <= pd.Timestamp("2024-04-15T23:59:59Z")).all()

    # Verify missing history stays NaN (not 0)
    no_hist = df.loc[df["prior_post_count"] == 0]
    assert not no_hist.empty
    assert no_hist["prev_5_median_views"].isna().all()
    assert no_hist["hist_like_to_view_ratio"].isna().all()

    # Verify strict chronological partition ordering
    tr_max = pd.to_datetime(df.loc[df["split"] == "train", "published_at"], utc=True).max()
    va_min = pd.to_datetime(df.loc[df["split"] == "validation", "published_at"], utc=True).min()
    va_max = pd.to_datetime(df.loc[df["split"] == "validation", "published_at"], utc=True).max()
    te_min = pd.to_datetime(df.loc[df["split"] == "test", "published_at"], utc=True).min()
    assert tr_max < va_min
    assert va_max < te_min

    # Verify anonymization in both tables
    assert df["creator_id"].str.match(r"^CR-\d{3,}$").all()
    catalog = pd.read_csv(catalog_csv)
    assert "channelId" not in catalog.columns
    assert "channelTitle" not in catalog.columns
    assert catalog["creator_id"].str.match(r"^CR-\d{3,}$").all()

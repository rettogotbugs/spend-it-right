import gzip
import json
import re

from config import settings
from ml.subscriber_recovery import (
    decode_http_payload,
    extract_channel_subscriber_snapshot,
    parse_subscriber_count_text,
    select_latest_valid_subscriber_snapshot,
)


def test_gzip_wayback_payload_decodes_cleanly_for_c4_tabbed_header() -> None:
    payload = {
        "metadata": {"channelMetadataRenderer": {"externalId": "UC_TEST_123456789012345"}},
        "header": {
            "c4TabbedHeaderRenderer": {
                "channelId": "UC_TEST_123456789012345",
                "subscriberCountText": {"simpleText": "13.9M subscribers"},
            }
        },
    }
    html = (
        "<html><body><script>var ytInitialData = "
        + json.dumps(payload)
        + ';</script><div>Featured: 99.9M subscribers</div></body></html>'
    )
    gz = gzip.compress(html.encode("utf-8"))

    # Confirm uncompressed UTF-8 decode fails just like legacy urllib read
    assert "ytInitialData" not in gz.decode("utf-8", errors="replace")

    decoded = decode_http_payload(gz, content_encoding="gzip")
    parsed = extract_channel_subscriber_snapshot(decoded, expected_channel_id="UC_TEST_123456789012345")
    assert parsed.quality_status == "ok"
    assert parsed.subscriber_count == 13_900_000
    assert parsed.channel_id_matched is True
    assert parsed.source_path == "c4TabbedHeaderRenderer"


def test_modern_page_header_view_model_and_hidden_count_and_mismatch() -> None:
    modern_payload = {
        "metadata": {"channelMetadataRenderer": {"externalId": "UC_MODERN_1234567890123"}},
        "header": {
            "pageHeaderRenderer": {
                "content": {
                    "pageHeaderViewModel": {
                        "metadata": {
                            "contentMetadataViewModel": {
                                "metadataRows": [
                                    {"metadataParts": [{"text": {"content": "@testhandle"}}]},
                                    {"metadataParts": [{"text": {"content": "480K subscribers"}}]},
                                ]
                            }
                        }
                    }
                }
            }
        },
    }
    html_modern = f"<script>var ytInitialData = {json.dumps(modern_payload)};</script>"
    res_modern = extract_channel_subscriber_snapshot(html_modern, expected_channel_id="UC_MODERN_1234567890123")
    assert res_modern.quality_status == "ok"
    assert res_modern.subscriber_count == 480_000
    assert res_modern.source_path == "pageHeaderViewModel"

    # Sidebar subscriber string must never contaminate header-omitted channels
    hidden_payload = {
        "metadata": {"channelMetadataRenderer": {"externalId": "UC_VEVO_123456789012345"}},
        "header": {"c4TabbedHeaderRenderer": {"channelId": "UC_VEVO_123456789012345"}},
    }
    html_hidden = (
        f"<script>var ytInitialData = {json.dumps(hidden_payload)};</script>"
        '<span>"subscriberCountText":{"simpleText":"89.5K subscribers"}</span>'
    )
    res_hidden = extract_channel_subscriber_snapshot(html_hidden, expected_channel_id="UC_VEVO_123456789012345")
    assert res_hidden.quality_status == "hidden_or_omitted_sub_count"
    assert res_hidden.subscriber_count is None

    # Channel ID mismatch must reject cleanly
    res_mismatch = extract_channel_subscriber_snapshot(html_modern, expected_channel_id="UC_DIFFERENT_CHANNEL_99")
    assert res_mismatch.quality_status == "channel_id_mismatch"
    assert res_mismatch.channel_id_matched is False
    assert res_mismatch.subscriber_count is None


def test_parse_subscriber_count_variants_and_bounds() -> None:
    assert parse_subscriber_count_text("37.6M subscribers") == 37_600_000
    assert parse_subscriber_count_text("209K subscribers") == 209_000
    assert parse_subscriber_count_text("1,450,200 subscribers") == 1_450_200
    assert parse_subscriber_count_text("1.2B subscribers") == 1_200_000_000
    assert parse_subscriber_count_text("0 subscribers") is None
    assert parse_subscriber_count_text("9.9B subscribers") is None
    assert parse_subscriber_count_text(None) is None


def test_point_in_time_snapshot_selection_blocks_future_and_stale_data() -> None:
    cutoff = "2024-02-05T00:00:00Z"
    snaps = [
        {"snapshot_utc": "2023-03-31T04:29:48Z", "subscriber_count": 1_000_000, "quality_status": "ok"},
        {"snapshot_utc": "2023-12-15T14:36:26Z", "subscriber_count": 1_400_000, "quality_status": "ok"},
        # Future observation after cutoff — MUST be ignored
        {"snapshot_utc": "2024-02-06T00:00:00Z", "subscriber_count": 99_000_000, "quality_status": "ok"},
    ]
    chosen = select_latest_valid_subscriber_snapshot(snaps, cutoff_utc=cutoff, max_age_days=180)
    assert chosen is not None
    assert chosen["subscriber_count"] == 1_400_000
    assert 0 <= chosen["snapshot_age_days"] <= 180

    # When only >180d stale or post-cutoff snapshots exist, return None
    stale_only = [snaps[0], snaps[2]]
    assert select_latest_valid_subscriber_snapshot(stale_only, cutoff_utc=cutoff, max_age_days=180) is None


def test_subscriber_recovery_audit_artifact_is_anonymized_and_consistent() -> None:
    audit_path = settings.model_artifacts_dir / "subscriber_recovery_audit.json"
    assert audit_path.exists()
    raw = audit_path.read_text(encoding="utf-8")
    assert not re.search(r"UC[A-Za-z0-9_-]{22}", raw)
    assert "youtube.com" not in raw.lower()

    data = json.loads(raw)
    assert data["decision"]["subscriber_baseline_available"] is False
    assert data["decision"]["retained_comparison_baseline"] == "Top Historical Reach (Proxy)"
    pilot = data["anonymized_pilot_observations"]
    assert len(pilot) == 36
    assert sum(1 for r in pilot if r["quality_status"] == "ok") == 34
    assert all(str(r["creator_id"]).startswith("CR-") for r in pilot)


def test_orchestrator_backtest_reuses_canonical_artifact_without_oom() -> None:
    from fastapi.testclient import TestClient

    from main import app

    client = TestClient(app)
    resp = client.post("/api/campaign/backtest", json={"budget_inr": 1_000_000, "eval_window_days": 45})
    assert resp.status_code == 200
    body = resp.json()
    sub = body["subscriber_baseline_status"]
    assert sub["subscriber_baseline_available"] is False
    assert sub["pilot_audit_summary"]["pilot_html_parsed"] == 34

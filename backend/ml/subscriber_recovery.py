"""Point-in-time historical YouTube subscriber recovery, parsing, and leakage controls.

Supports gzip/deflate HTTP response decoding, strict header-only `ytInitialData`
JSON extraction (`c4TabbedHeaderRenderer` and modern `pageHeaderViewModel`),
channel-ID verification, strict pre-cutoff snapshot selection (`<= cutoff_utc`),
maximum snapshot age enforcement, and anonymized coverage/staleness auditing.
"""

from __future__ import annotations

import gzip
import json
import re
import zlib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

MAX_PLAUSIBLE_SUBSCRIBERS = 2_000_000_000
DEFAULT_MAX_SNAPSHOT_AGE_DAYS = 180

_SUBSCRIBER_COUNT_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*([kmb])?\s*subscriber",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedSubscriberSnapshot:
    quality_status: str
    subscriber_count: int | None
    subscriber_text: str | None
    found_channel_id: str | None
    channel_id_matched: bool | None
    source_path: str | None
    matching_method: str = "channel_id_exact_match"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decode_http_payload(raw_bytes: bytes, content_encoding: str | None = None) -> str:
    """Decode potentially gzip- or deflate-compressed HTTP HTML bytes into UTF-8 text.

    Archive.org replay URLs (`/web/<ts>id_/...`) preserve origin `Content-Encoding: gzip`
    headers. Naive `urllib.request` reads fail to decompress those payloads, yielding
    garbled binary that lacks `ytInitialData`.
    """
    ce = (content_encoding or "").strip().lower()
    payload = raw_bytes
    if raw_bytes[:2] == b"\x1f\x8b" or "gzip" in ce:
        try:
            payload = gzip.decompress(raw_bytes)
        except OSError:
            payload = raw_bytes
    elif "deflate" in ce:
        try:
            payload = zlib.decompress(raw_bytes)
        except zlib.error:
            try:
                payload = zlib.decompress(raw_bytes, -zlib.MAX_WBITS)
            except zlib.error:
                payload = raw_bytes
    return payload.decode("utf-8", errors="replace")


def parse_subscriber_count_text(text: str | None) -> int | None:
    """Convert YouTube subscriber display strings (e.g. '37.6M subscribers') to integers."""
    if not text or not isinstance(text, str):
        return None
    cleaned = text.strip().replace(",", "")
    match = _SUBSCRIBER_COUNT_RE.search(cleaned)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    suffix = (match.group(2) or "").lower()
    multiplier = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(suffix)
    if multiplier is None:
        return None
    parsed = round(value * multiplier)
    if parsed <= 0 or parsed > MAX_PLAUSIBLE_SUBSCRIBERS:
        return None
    return parsed


def _extract_yt_initial_data(html: str) -> dict[str, Any] | None:
    idx = html.find("ytInitialData")
    if idx == -1:
        return None
    brace_start = html.find("{", idx)
    if brace_start == -1:
        return None
    decoder = json.JSONDecoder()
    try:
        data, _ = decoder.raw_decode(html[brace_start:])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def extract_channel_subscriber_snapshot(
    html: str,
    expected_channel_id: str | None = None,
) -> ParsedSubscriberSnapshot:
    """Extract subscriber count strictly from the target channel header in `ytInitialData`.

    Never performs unscoped whole-HTML regex matching (which falsely captures featured
    or sidebar channel subscriber counts).
    """
    if ("consent.youtube.com" in html or "Before you continue to YouTube" in html) and "ytInitialData" not in html:
        return ParsedSubscriberSnapshot(
            quality_status="consent_wall",
            subscriber_count=None,
            subscriber_text=None,
            found_channel_id=None,
            channel_id_matched=None,
            source_path=None,
        )

    data = _extract_yt_initial_data(html)
    if data is None:
        return ParsedSubscriberSnapshot(
            quality_status="no_ytInitialData",
            subscriber_count=None,
            subscriber_text=None,
            found_channel_id=None,
            channel_id_matched=None,
            source_path=None,
        )

    meta = data.get("metadata", {}).get("channelMetadataRenderer", {})
    found_chid = meta.get("externalId")
    header = data.get("header", {})

    sub_text: str | None = None
    source_path: str | None = None

    if "c4TabbedHeaderRenderer" in header and isinstance(header["c4TabbedHeaderRenderer"], dict):
        c4 = header["c4TabbedHeaderRenderer"]
        found_chid = found_chid or c4.get("channelId")
        sct = c4.get("subscriberCountText") or {}
        if isinstance(sct, dict):
            sub_text = sct.get("simpleText") or (
                sct.get("accessibility", {}).get("accessibilityData", {}).get("label")
            )
        source_path = "c4TabbedHeaderRenderer"
    elif "pageHeaderRenderer" in header and isinstance(header["pageHeaderRenderer"], dict):
        phr = header["pageHeaderRenderer"]
        vm = phr.get("content", {}).get("pageHeaderViewModel", {})
        rows = vm.get("metadata", {}).get("contentMetadataViewModel", {}).get("metadataRows", [])
        for row in rows:
            for part in row.get("metadataParts", []):
                content = part.get("text", {}).get("content", "")
                if "subscriber" in content.lower():
                    sub_text = content
                    source_path = "pageHeaderViewModel"
                    break
            if sub_text:
                break
        if source_path is None:
            source_path = "pageHeaderViewModel"

    chid_matched: bool | None = None
    if expected_channel_id and found_chid:
        chid_matched = str(found_chid) == str(expected_channel_id)
        if not chid_matched:
            return ParsedSubscriberSnapshot(
                quality_status="channel_id_mismatch",
                subscriber_count=None,
                subscriber_text=sub_text,
                found_channel_id=str(found_chid),
                channel_id_matched=False,
                source_path=source_path,
            )

    if not sub_text:
        return ParsedSubscriberSnapshot(
            quality_status="hidden_or_omitted_sub_count",
            subscriber_count=None,
            subscriber_text=None,
            found_channel_id=str(found_chid) if found_chid else None,
            channel_id_matched=chid_matched,
            source_path=source_path,
        )

    parsed_count = parse_subscriber_count_text(sub_text)
    if parsed_count is None:
        return ParsedSubscriberSnapshot(
            quality_status="invalid_or_implausible_count",
            subscriber_count=None,
            subscriber_text=sub_text,
            found_channel_id=str(found_chid) if found_chid else None,
            channel_id_matched=chid_matched,
            source_path=source_path,
        )

    return ParsedSubscriberSnapshot(
        quality_status="ok",
        subscriber_count=parsed_count,
        subscriber_text=sub_text,
        found_channel_id=str(found_chid) if found_chid else None,
        channel_id_matched=chid_matched,
        source_path=source_path,
    )


def parse_wayback_timestamp(ts_str: str) -> pd.Timestamp:
    """Parse YYYYMMDD[HHMMSS] or ISO-8601 timestamp strictly to UTC."""
    s = str(ts_str).strip()
    if re.fullmatch(r"\d{8}", s):
        dt = datetime.strptime(s, "%Y%m%d").replace(tzinfo=UTC)
        return pd.Timestamp(dt)
    if re.fullmatch(r"\d{14}", s):
        dt = datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        return pd.Timestamp(dt)
    ts = pd.Timestamp(s)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def select_latest_valid_subscriber_snapshot(
    snapshots: list[dict[str, Any]],
    cutoff_utc: pd.Timestamp | str,
    max_age_days: int = DEFAULT_MAX_SNAPSHOT_AGE_DAYS,
) -> dict[str, Any] | None:
    """Select the freshest valid historical subscriber observation strictly <= cutoff_utc.

    Enforces:
    - quality_status == "ok" and plausible subscriber_count (> 0, <= 1e9)
    - snapshot_ts <= cutoff_utc (zero post-cutoff leakage)
    - snapshot_age_days <= max_age_days (rejects stale captures)
    - deterministic tie-breaking on equal timestamps
    """
    t_cut = parse_wayback_timestamp(str(cutoff_utc)) if not isinstance(cutoff_utc, pd.Timestamp) else (
        cutoff_utc.tz_localize("UTC") if cutoff_utc.tzinfo is None else cutoff_utc.tz_convert("UTC")
    )

    eligible: list[tuple[pd.Timestamp, int, dict[str, Any]]] = []
    for snap in snapshots:
        if snap.get("quality_status") != "ok":
            continue
        subs = snap.get("subscriber_count")
        if subs is None or not isinstance(subs, (int, float)):
            continue
        subs_int = int(subs)
        if subs_int <= 0 or subs_int > MAX_PLAUSIBLE_SUBSCRIBERS:
            continue
        raw_ts = snap.get("snapshot_utc") or snap.get("archive_timestamp")
        if not raw_ts:
            continue
        snap_ts = parse_wayback_timestamp(str(raw_ts))
        if snap_ts > t_cut:
            continue
        age_days = (t_cut - snap_ts).total_seconds() / 86_400.0
        if age_days > float(max_age_days):
            continue
        annotated = dict(snap)
        annotated["snapshot_utc"] = snap_ts.isoformat()
        annotated["snapshot_age_days"] = round(age_days, 2)
        eligible.append((snap_ts, subs_int, annotated))

    if not eligible:
        return None
    eligible.sort(key=lambda item: (item[0], item[1]))
    return eligible[-1][2]

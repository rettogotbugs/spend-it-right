"""Reproducible strict pre-publication LLM baseline adapter (v2).

STRICT POLICY:
- The LLM receives ONLY the exact strict pre-publication creator historical
  features used by catboost_strict_prepublication_v2.
- Never receives target title, tags, description, assigned category, upload
  hour/weekday, views, likes, comments, or future snapshots.
- Temperature is fixed to 0.0 where supported.
- Uses deterministic test sample IDs and caches responses cleanly.
- If no authorized credentials are configured, marks status='pending_credentials'
  without fabricating results.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from config import Settings
from ml.feature_engineering import STRICT_FEATURE_COLUMNS

PROMPT_VERSION = "llm_baseline_v2.0.0_strict_prepub"

LLM_INPUT_FEATURES: tuple[str, ...] = (
    "video_id",
    "creator_id",
    *STRICT_FEATURE_COLUMNS,
)


def select_deterministic_llm_sample(
    test_df: pd.DataFrame,
    max_samples: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Select a deterministic fixed subset of up to 200 chronological test rows."""
    if len(test_df) <= max_samples:
        return test_df.copy().reset_index(drop=True)
    return (
        test_df.sample(n=max_samples, random_state=seed)
        .sort_values(["published_at", "video_id"])
        .reset_index(drop=True)
    )


def build_llm_feature_payload(row: pd.Series) -> dict[str, Any]:
    """Extract strictly permissible pre-publication fields for a single test example."""
    payload: dict[str, Any] = {}
    for col in LLM_INPUT_FEATURES:
        val = row.get(col)
        if pd.isna(val):
            payload[col] = None
        elif hasattr(val, "item"):
            payload[col] = val.item()
        else:
            payload[col] = val
    return payload


def build_llm_prompt(feature_payload: dict[str, Any]) -> str:
    """Fixed deterministic prompt for zero-shot near-7-day view estimation."""
    return (
        "You are forecasting near-seven-day (5-9 day) observed YouTube views for an upcoming "
        "post by an anonymized creator using ONLY historical pre-publication creator metrics.\n"
        "Return strict JSON only: {\"predicted_views_7d\": <non_negative_number>, \"brief_rationale\": \"<short_text>\"}.\n"
        f"Strict pre-publication creator history:\n{json.dumps(feature_payload, indent=2)}"
    )


def _has_credentials(settings: Settings) -> tuple[bool, str]:
    provider = settings.llm_provider.strip().lower()
    if provider == "openai" and settings.openai_api_key.strip():
        return True, "openai"
    if provider == "gemini" and settings.gemini_api_key.strip():
        return True, "gemini"
    if provider == "anthropic" and settings.anthropic_api_key.strip():
        return True, "anthropic"
    return False, provider


def _call_llm_provider(prompt: str, settings: Settings, provider: str) -> dict[str, Any]:
    """Invoke configured LLM API at temperature=0.0 and parse structured JSON."""
    if provider == "openai":
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={
                "model": settings.llm_model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return json.loads(text)

    if provider == "gemini":
        resp = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{settings.llm_model}:generateContent",
            params={"key": settings.gemini_api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)

    if provider == "anthropic":
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": settings.anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": settings.llm_model,
                "max_tokens": 256,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        text = resp.json()["content"][0]["text"]
        return json.loads(text)

    raise ValueError(f"Unsupported LLM provider: {provider}")


def run_llm_baseline_evaluation(
    sample_df: pd.DataFrame,
    settings: Settings,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Run LLM baseline on the fixed test sample with caching, or mark pending if unconfigured."""
    sample_ids = sample_df["video_id"].astype(str).tolist()
    configured, provider = _has_credentials(settings)

    base_record: dict[str, Any] = {
        "provider": provider if configured else settings.llm_provider,
        "model_id": settings.llm_model if configured else None,
        "prompt_version": PROMPT_VERSION,
        "temperature": 0.0,
        "sample_size": len(sample_ids),
        "test_sample_ids": sample_ids,
        "input_feature_manifest": list(LLM_INPUT_FEATURES),
        "predictions": [],
        "failed_requests": [],
        "cache_hits": 0,
    }

    if not configured:
        base_record["status"] = "pending_credentials"
        base_record["message"] = (
            "LLM credentials are not configured (LLM_PROVIDER=none or missing API key). "
            "Comparison is marked pending; no predictions were fabricated."
        )
        return base_record

    cache_file = cache_path or (settings.reports_dir / "llm_baseline_cache.json")
    cache: dict[str, Any] = (
        json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    )

    preds: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    cache_hits = 0

    for row in sample_df.itertuples(index=False):
        vid = str(row.video_id)
        cache_key = f"{provider}:{settings.llm_model}:{PROMPT_VERSION}:{vid}"
        if cache_key in cache:
            preds.append(cache[cache_key])
            cache_hits += 1
            continue

        row_series = pd.Series(row._asdict())
        payload = build_llm_feature_payload(row_series)
        prompt = build_llm_prompt(payload)
        try:
            out = _call_llm_provider(prompt, settings, provider)
            pred_val = max(0.0, float(out["predicted_views_7d"]))
            rec = {
                "video_id": vid,
                "creator_id": str(row.creator_id),
                "actual_views_7d": int(row.target_views_7d),
                "predicted_views_7d": pred_val,
                "brief_rationale": str(out.get("brief_rationale", "")),
            }
            cache[cache_key] = rec
            preds.append(rec)
        except (httpx.HTTPError, KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            failures.append({"video_id": vid, "error": str(exc)})

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    base_record["cache_hits"] = cache_hits
    base_record["status"] = "completed" if preds else "failed"
    base_record["predictions"] = preds
    base_record["failed_requests"] = failures
    return base_record

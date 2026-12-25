"""Reproducible strict pre-publication LLM baseline adapter (v2.1).

STRICT POLICY:
- The LLM receives ONLY the anonymized creator identifier (`creator_id`) and the exact
  25 strict pre-publication creator historical features used by `catboost_strict_prepublication_v2`.
- Never receives raw `video_id`, target views, likes, comments, target title/tags/description,
  assigned category, upload hour/weekday, or future snapshots/outcomes.
- Temperature is fixed to 0.0 where supported.
- Uses deterministic prompt templates, prompt_hash, input_hash, bounded retries on rate
  limits/transient HTTP failures, strict finite non-negative JSON validation, and incremental
  resumable disk caching.
- If no authorized credentials are configured, marks status='pending_credentials' with
  exact missing environment variables and zero fabricated outputs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from config import Settings
from ml.feature_engineering import FEATURE_DEFINITIONS, STRICT_FEATURE_COLUMNS

logger = logging.getLogger("spend_it_right.llm_baseline")

PROMPT_VERSION = "llm_baseline_v2.1.0_strict_prepub"

# Allowlist aligned 1-to-1 with CatBoost strict v2 features + anonymized creator_id.
# Deliberately excludes video_id, target metadata, target metrics, and future columns.
LLM_INPUT_FEATURES: tuple[str, ...] = (
    "creator_id",
    *STRICT_FEATURE_COLUMNS,
)

FORBIDDEN_LLM_FIELDS: frozenset[str] = frozenset(
    {
        "video_id",
        "target_views_7d",
        "target_observed_at",
        "target_observation_age_days",
        "view_count",
        "likes",
        "comment_count",
        "title",
        "tags",
        "description",
        "title_length_chars",
        "title_word_count",
        "tag_count",
        "has_description",
        "description_length_chars",
        "category_id",
        "category_name",
        "pub_hour_utc",
        "pub_dayofweek_utc",
        "pub_month_utc",
        "published_at",
        "observed_at",
        "channel_id",
        "channelId",
        "channel_title",
        "channelTitle",
        "split",
    }
)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


def _feature_glossary_text() -> str:
    lines = ["- creator_id: Anonymized stable creator identifier (e.g., CR-001; no real identity)."]
    for col in STRICT_FEATURE_COLUMNS:
        desc, _ = FEATURE_DEFINITIONS[col]
        lines.append(f"- {col}: {desc}.")
    return "\n".join(lines)


PROMPT_TEMPLATE_HEADER = (
    "You are forecasting organic YouTube views for a creator's upcoming video.\n"
    "TARGET DEFINITION: Predict the video's near-seven-day observed view count inside the "
    "5.0 to 9.0 day post-publication trending observation window (closest snapshot to day 7.0), "
    "measured in integer/numeric views (unit: total video views).\n"
    "STRICT CONSTRAINTS:\n"
    "1. Base your estimate ONLY on the supplied anonymized pre-publication historical features below.\n"
    "2. Do NOT claim or invent access to any external knowledge, title, tags, upload time, or future data.\n"
    "3. Return valid JSON ONLY with exactly these two keys:\n"
    '   {"predicted_views": <non_negative_finite_number>, "reason": "<brief 1-sentence explanation grounded in supplied features>"}\n\n'
    f"FEATURE GLOSSARY:\n{_feature_glossary_text()}\n"
)


def compute_prompt_hash() -> str:
    """Return stable SHA-256 hex digest of prompt version, allowlist, and template."""
    canonical = json.dumps(
        {
            "prompt_version": PROMPT_VERSION,
            "allowlist": list(LLM_INPUT_FEATURES),
            "template": PROMPT_TEMPLATE_HEADER,
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def select_deterministic_llm_sample(
    test_df: pd.DataFrame,
    max_samples: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Return full chronological test split (when max_samples is None) or fixed deterministic subset."""
    if max_samples is None or len(test_df) <= max_samples:
        sort_cols = [c for c in ("published_at", "video_id") if c in test_df.columns]
        if sort_cols:
            return test_df.sort_values(sort_cols).reset_index(drop=True)
        return test_df.copy().reset_index(drop=True)
    return (
        test_df.sample(n=max_samples, random_state=seed)
        .sort_values(["published_at", "video_id"])
        .reset_index(drop=True)
    )


def build_llm_feature_payload(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Extract strictly permissible pre-publication allowlisted fields for a single test example."""
    payload: dict[str, Any] = {}
    for col in LLM_INPUT_FEATURES:
        if col in FORBIDDEN_LLM_FIELDS:
            raise ValueError(f"Forbidden field cannot appear in LLM allowlist: {col}")
        val = row.get(col)
        if val is None or pd.isna(val):
            payload[col] = None
        elif hasattr(val, "item"):
            scalar = val.item()
            if isinstance(scalar, float) and not math.isfinite(scalar):
                payload[col] = None
            else:
                payload[col] = scalar
        elif isinstance(val, float) and not math.isfinite(val):
            payload[col] = None
        else:
            payload[col] = val
    return payload


def compute_input_hash(feature_payload: dict[str, Any]) -> str:
    """Return stable SHA-256 hex digest of an example's canonical allowlisted input payload."""
    canonical = json.dumps(feature_payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_llm_prompt(feature_payload: dict[str, Any]) -> str:
    """Build deterministic zero-shot prompt from allowlisted strict pre-publication features."""
    return (
        f"{PROMPT_TEMPLATE_HEADER}\n"
        f"INPUT FEATURES (JSON):\n{json.dumps(feature_payload, sort_keys=True, indent=2)}"
    )


def parse_and_validate_llm_output(raw_text: str) -> tuple[float, str]:
    """Parse and strictly validate LLM JSON prediction output.

    Accepts `predicted_views` as canonical schema field (`reason` for explanation).
    Rejects missing fields, booleans, non-numeric text, NaN/Inf, and negative numbers
    without silent clipping or substitution.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM response body is empty.")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise TypeError("LLM output JSON must be an object containing 'predicted_views'.")

    if "predicted_views" not in parsed:
        raise ValueError("LLM output missing required numeric key 'predicted_views'.")

    raw_pred = parsed["predicted_views"]
    if isinstance(raw_pred, bool) or raw_pred is None:
        raise ValueError(f"LLM 'predicted_views' must be a number, got {type(raw_pred).__name__}.")

    if isinstance(raw_pred, str):
        stripped = raw_pred.strip().replace(",", "")
        try:
            pred_val = float(stripped)
        except ValueError as exc:
            raise ValueError(f"LLM 'predicted_views' string is non-numeric: {raw_pred!r}") from exc
    elif isinstance(raw_pred, (int, float)):
        pred_val = float(raw_pred)
    else:
        raise TypeError(f"Unsupported type for 'predicted_views': {type(raw_pred).__name__}")

    if not math.isfinite(pred_val):
        raise ValueError(f"LLM 'predicted_views' must be finite, got {pred_val!r}.")
    if pred_val < 0.0:
        raise ValueError(f"LLM 'predicted_views' cannot be negative ({pred_val}); marked failed.")

    raw_reason = parsed.get("reason", "")
    reason = str(raw_reason).strip() if raw_reason is not None else ""
    return pred_val, reason


def inspect_llm_configuration(settings: Settings) -> dict[str, Any]:
    """Inspect configured provider and required environment variables without leaking secrets."""
    provider = settings.llm_provider.strip().lower()
    if provider == "openai":
        has_key = bool(settings.openai_api_key.strip())
        missing = [] if has_key else ["OPENAI_API_KEY"]
        return {
            "configured": has_key,
            "provider": "openai",
            "model_id": settings.llm_model,
            "missing_env_vars": missing,
        }
    if provider == "gemini":
        has_key = bool(settings.gemini_api_key.strip())
        missing = [] if has_key else ["GEMINI_API_KEY"]
        return {
            "configured": has_key,
            "provider": "gemini",
            "model_id": settings.llm_model,
            "missing_env_vars": missing,
        }
    if provider == "anthropic":
        has_key = bool(settings.anthropic_api_key.strip())
        missing = [] if has_key else ["ANTHROPIC_API_KEY"]
        return {
            "configured": has_key,
            "provider": "anthropic",
            "model_id": settings.llm_model,
            "missing_env_vars": missing,
        }
    return {
        "configured": False,
        "provider": provider or "none",
        "model_id": None,
        "missing_env_vars": [
            "LLM_PROVIDER (openai | gemini | anthropic)",
            "LLM_MODEL",
            "OPENAI_API_KEY (or GEMINI_API_KEY / ANTHROPIC_API_KEY)",
        ],
    }


def _call_llm_provider_raw(prompt: str, settings: Settings, provider: str) -> str:
    """Invoke configured LLM HTTP endpoint at temperature=0.0 and return raw response text."""
    if provider == "openai":
        base_url = settings.openai_base_url.strip().rstrip("/") or "https://api.openai.com/v1"
        resp = httpx.post(
            f"{base_url}/chat/completions",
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
        return str(resp.json()["choices"][0]["message"]["content"])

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
        return str(resp.json()["candidates"][0]["content"]["parts"][0]["text"])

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
        return str(resp.json()["content"][0]["text"])

    raise ValueError(f"Unsupported LLM provider: {provider}")


def _retry_delay_seconds(exc: Exception, attempt: int, base_delay: float) -> float:
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        retry_after = exc.response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                parsed = float(retry_after)
                if math.isfinite(parsed) and parsed >= 0.0:
                    return min(parsed, 30.0)
            except ValueError:
                pass
    return float(base_delay * (2**attempt))


def _call_with_bounded_retries(
    prompt: str,
    settings: Settings,
    provider: str,
    max_retries: int = 3,
    base_delay_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[float, str]:
    """Execute one LLM request with bounded exponential backoff on 429/5xx/network errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw_text = _call_llm_provider_raw(prompt, settings, provider)
            return parse_and_validate_llm_output(raw_text)
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            code = exc.response.status_code if exc.response is not None else 0
            if code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = _retry_delay_seconds(exc, attempt, base_delay_seconds)
                logger.warning(
                    "LLM HTTP %s on attempt %d/%d; retrying in %.2fs",
                    code,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise
        except httpx.RequestError as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = float(base_delay_seconds * (2**attempt))
                logger.warning(
                    "LLM transport error (%s) on attempt %d/%d; retrying in %.2fs",
                    type(exc).__name__,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def run_llm_baseline_evaluation(
    sample_df: pd.DataFrame,
    settings: Settings,
    cache_path: Path | None = None,
    max_retries: int = 3,
    base_delay_seconds: float = 1.0,
    flush_every: int = 25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run reproducible, resumable LLM baseline evaluation or report pending_credentials."""
    sample_ids = sample_df["video_id"].astype(str).tolist()
    cfg = inspect_llm_configuration(settings)
    prompt_hash = compute_prompt_hash()

    base_record: dict[str, Any] = {
        "provider": cfg["provider"],
        "model_id": cfg["model_id"],
        "prompt_version": PROMPT_VERSION,
        "prompt_hash": prompt_hash,
        "temperature": 0.0,
        "methodology_summary": (
            "Independent zero-shot prediction per post using strictly pre-publication creator "
            "history + anonymized creator_id (no target views/metadata, no raw video_id in prompt, "
            "temperature=0.0, finite non-negative JSON validation, SHA-256 cached)."
        ),
        "missing_env_vars": cfg["missing_env_vars"],
        "total_test_samples": len(sample_ids),
        "sample_size": len(sample_ids),
        "test_sample_ids": sample_ids,
        "input_feature_manifest": list(LLM_INPUT_FEATURES),
        "predictions": [],
        "failed_requests": [],
        "valid_prediction_count": 0,
        "failed_prediction_count": 0,
        "coverage_pct": 0.0,
        "cache_hits": 0,
    }

    if not cfg["configured"]:
        base_record["status"] = "pending_credentials"
        base_record["message"] = (
            "LLM credentials are not configured "
            f"(missing: {', '.join(cfg['missing_env_vars'])}). "
            "Evaluation remains pending; no LLM predictions were fabricated."
        )
        return base_record

    provider = str(cfg["provider"])
    model_id = str(cfg["model_id"])
    cache_file = cache_path or (settings.reports_dir / "llm_baseline_cache.json")
    cache: dict[str, Any] = (
        json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    preds: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    cache_hits = 0
    dirty_since_flush = 0

    for idx, row in enumerate(sample_df.itertuples(index=False)):
        vid = str(row.video_id)
        row_series = pd.Series(row._asdict())
        payload = build_llm_feature_payload(row_series)
        in_hash = compute_input_hash(payload)
        cache_key = f"{provider}:{model_id}:{PROMPT_VERSION}:{prompt_hash[:12]}:{vid}:{in_hash[:12]}"

        cached_entry = cache.get(cache_key)
        if cached_entry is not None:
            preds.append(cached_entry)
            cache_hits += 1
            continue

        prompt = build_llm_prompt(payload)
        try:
            pred_val, reason = _call_with_bounded_retries(
                prompt=prompt,
                settings=settings,
                provider=provider,
                max_retries=max_retries,
                base_delay_seconds=base_delay_seconds,
                sleep_fn=sleep_fn,
            )
            rec = {
                "video_id": vid,
                "creator_id": str(row.creator_id),
                "input_hash": in_hash,
                "actual_views_7d": int(row.target_views_7d),
                "predicted_views": pred_val,
                "reason": reason,
            }
            cache[cache_key] = rec
            preds.append(rec)
            dirty_since_flush += 1
            if flush_every > 0 and dirty_since_flush >= flush_every:
                cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                dirty_since_flush = 0
        except (httpx.HTTPError, KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("LLM prediction failed for row %d (video_id=%s): %s", idx, vid, err_msg)
            failures.append(
                {
                    "video_id": vid,
                    "input_hash": in_hash,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    if dirty_since_flush > 0 or not cache_file.exists():
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    total_n = len(sample_ids)
    valid_n = len(preds)
    fail_n = len(failures)
    cov_pct = round((valid_n / max(total_n, 1)) * 100.0, 2) if total_n > 0 else 0.0

    if valid_n == total_n and total_n > 0:
        status = "completed"
        msg = f"Completed LLM baseline across all {valid_n}/{total_n} chronological test posts."
    elif valid_n > 0:
        status = "partial"
        msg = (
            f"Completed LLM baseline on {valid_n}/{total_n} chronological test posts "
            f"({cov_pct:.2f}% coverage; {fail_n} failed/unavailable requests)."
        )
    else:
        status = "failed"
        msg = f"LLM baseline generated 0/{total_n} valid predictions ({fail_n} failed requests)."

    base_record["cache_hits"] = cache_hits
    base_record["status"] = status
    base_record["message"] = msg
    base_record["predictions"] = preds
    base_record["failed_requests"] = failures
    base_record["valid_prediction_count"] = valid_n
    base_record["failed_prediction_count"] = fail_n
    base_record["coverage_pct"] = cov_pct
    return base_record

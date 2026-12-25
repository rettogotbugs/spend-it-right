"""Campaign brief and manager revision parser (INR).

POLICY:
Uses an optional LLM (temperature=0.0) when configured to interpret natural-language
goals and revision instructions into structured JSON constraints, with a deterministic
regex/keyword parser fallback. Never lets an LLM invent views, prices, or allocations.
"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from config import Settings
from schemas import ParsedBrief

KNOWN_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Education": ("education", "educational", "learning", "study", "tutorial", "course", "upskill", "edtech"),
    "Science & Technology": ("tech", "technology", "science", "gadget", "laptop", "phone", "software", "ai", "developer", "hardware", "app", "saas", "fintech"),
    "Entertainment": ("entertainment", "pop culture", "cinema", "show", "drama"),
    "Gaming": ("gaming", "game", "esports", "pc build", "console", "gpu"),
    "Music": ("music", "song", "audio", "concert", "singer"),
    "Comedy": ("comedy", "sketch", "standup", "humor", "satire"),
    "Howto & Style": ("howto", "how-to", "style", "fashion", "beauty", "skincare", "cooking", "recipe", "lifestyle", "home", "minimalist", "fitness"),
    "Film & Animation": ("film", "movie", "animation", "trailer"),
    "News & Politics": ("news", "current affairs", "finance", "business", "economy", "investing"),
    "People & Blogs": ("vlog", "blog", "creator life", "daily", "storytime"),
    "Sports": ("sports", "cricket", "football", "fitness", "running", "athlete"),
    "Autos & Vehicles": ("auto", "car", "bike", "ev", "vehicle", "motorcycle"),
    "Travel & Events": ("travel", "tourism", "trip", "hotel", "flight"),
    "Pets & Animals": ("pets", "pet care", "animals", "dog", "cat"),
}

NEGATIVE_CLAUSE_RE = re.compile(
    r"\b(?:avoid|exclude|excluding|without|no|not)\s+([^.;!\n]+)",
    flags=re.IGNORECASE,
)

BRAND_CONSTRAINT_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:family[-\s]?safe|family friendly|clean content|kid[-\s]?friendly|brand[-\s]?safe)\b", "family_safe"),
    (r"\b(?:high[-\s]?trust|verified|credible|authentic|trustworthy|low controversy)\b", "high_trust"),
    (r"\b(?:avoid controvers|non[-\s]?political|no politics)\b", "avoid_controversial_news"),
]


def extract_budget_inr(text: str) -> float | None:
    """Parse INR amounts such as ₹10,00,000, ₹6 lakh, 6L, 600000 INR, Rs 10 lakh."""
    lakh_patterns = [
        r"(?:₹|rs\.?|inr)?\s*([\d]+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l)\b",
    ]
    for pat in lakh_patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            val = float(match.group(1)) * 100_000.0
            if val > 0:
                return round(val, 2)

    crore_patterns = [
        r"(?:₹|rs\.?|inr)?\s*([\d]+(?:\.\d+)?)\s*(?:crores?|cr)\b",
    ]
    for pat in crore_patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            val = float(match.group(1)) * 10_000_000.0
            if val > 0:
                return round(val, 2)

    direct_patterns = [
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\b",
        r"\b([\d,]+(?:\.\d+)?)\s*(?:inr|rupees)\b",
        r"\bbudget\s+(?:of|is|to)?\s*([\d,]{5,}(?:\.\d+)?)\b",
    ]
    for pat in direct_patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            val = float(match.group(1).replace(",", ""))
            if val > 0:
                return round(val, 2)
    return None


def extract_excluded_topics(text: str) -> list[str]:
    """Extract explicitly negated or excluded content categories from brief/revision clauses."""
    excluded: list[str] = []
    for match in NEGATIVE_CLAUSE_RE.finditer(text):
        clause = match.group(1).lower()
        # Ignore creator ID exclusions (e.g. 'exclude CR-101')
        clause_no_ids = re.sub(r"\bcr-\d+\b", "", clause, flags=re.IGNORECASE)
        for category, keywords in KNOWN_CATEGORY_KEYWORDS.items():
            cat_match = category.lower() in clause_no_ids or any(
                re.search(rf"\b{re.escape(kw)}\b", clause_no_ids) for kw in keywords
            )
            if cat_match and category not in excluded:
                excluded.append(category)
    return excluded


def extract_brand_constraints(text: str) -> list[str]:
    lowered = text.lower()
    constraints: list[str] = []
    for pattern, label in BRAND_CONSTRAINT_PATTERNS:
        if re.search(pattern, lowered) and label not in constraints:
            constraints.append(label)
    return constraints


def extract_target_audience(text: str) -> str | None:
    match = re.search(
        r"\bfor\s+([a-z0-9\s\-]{4,60}?)(?=\s+(?:in\s+india|with\s+a?\s*budget|our\s+budget)|[.,;!]|$)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        candidate = re.sub(r"\s+", " ", match.group(1)).strip(" ,.-")
        # Filter out generic non-audience matches
        if candidate and not re.match(r"^(?:awareness|engagement|reach|launch|india|campaign)\b", candidate, re.IGNORECASE):
            return candidate[:80]
    return None


def extract_categories(text: str) -> list[str]:
    excluded = set(extract_excluded_topics(text))
    # Strip negative clauses so avoided topics are not mistagged as positive targets
    positive_text = NEGATIVE_CLAUSE_RE.sub(" ", text).lower()
    matched: list[str] = []
    for category, keywords in KNOWN_CATEGORY_KEYWORDS.items():
        if category in excluded:
            continue
        if category.lower() in positive_text or any(
            re.search(rf"\b{re.escape(kw)}\b", positive_text) for kw in keywords
        ):
            matched.append(category)
    return matched


def extract_risk_tolerance(text: str) -> str:
    lowered = text.lower()
    if any(
        word in lowered
        for word in ("safe", "conservative", "low risk", "reliable", "predictable", "floor", "uncertain")
    ):
        return "conservative"
    if any(word in lowered for word in ("aggressive", "upside", "viral", "growth", "maximize reach")):
        return "growth"
    return "balanced"


def extract_max_creators(text: str) -> int | None:
    match = re.search(r"\b(?:max|maximum|at most|up to)\s+(\d+)\s+creators?\b", text, flags=re.IGNORECASE)
    if match:
        val = int(match.group(1))
        return val if val >= 1 else None
    return None


def extract_question_creator(text: str) -> tuple[str | None, str | None]:
    """Detect 'Why did you select/reject CR-XXX?' questions."""
    sel = re.search(r"\bwhy\b.*\b(?:select|pick|choose|include)\b.*\b(CR-\d+)\b", text, flags=re.IGNORECASE)
    if sel:
        return sel.group(1).upper(), "select"
    rej = re.search(r"\bwhy\b.*\b(?:reject|exclude|skip|drop)\b.*\b(CR-\d+)\b", text, flags=re.IGNORECASE)
    if rej:
        return rej.group(1).upper(), "reject"
    return None, None


class BriefParser:
    """Parses campaign briefs and revision instructions into structured INR constraints."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings

    def _try_llm_revision_parse(self, instruction: str) -> dict[str, Any] | None:
        if self.settings is None:
            return None
        provider = self.settings.llm_provider.strip().lower()
        if provider == "openai" and self.settings.openai_api_key.strip():
            prompt = (
                "Extract structured campaign constraint revisions as JSON with optional keys: "
                "budget_inr (number|null), target_categories (list of YouTube category names|null), "
                "risk_tolerance ('conservative'|'balanced'|'growth'|null), "
                "exclude_creator_ids (list of CR-XXX), require_creator_ids (list of CR-XXX), "
                "max_creators (int|null), question_creator_id (CR-XXX|null). "
                f"Categories allowed: {list(KNOWN_CATEGORY_KEYWORDS.keys())}. "
                f"Instruction: {instruction}"
            )
            try:
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    json={
                        "model": self.settings.llm_model,
                        "temperature": 0.0,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=15.0,
                )
                resp.raise_for_status()
                return json.loads(resp.json()["choices"][0]["message"]["content"])
            except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError):
                return None
        return None

    def parse(
        self,
        brief_text: str,
        explicit_budget_inr: float | None = None,
        explicit_max_creators: int | None = None,
    ) -> ParsedBrief:
        detected_budget = (
            explicit_budget_inr if explicit_budget_inr is not None else extract_budget_inr(brief_text)
        )
        categories = extract_categories(brief_text)
        excluded_topics = extract_excluded_topics(brief_text)
        brand_constraints = extract_brand_constraints(brief_text)
        target_audience = extract_target_audience(brief_text)
        risk_tolerance = extract_risk_tolerance(brief_text)
        max_creators = (
            explicit_max_creators if explicit_max_creators is not None else extract_max_creators(brief_text)
        )

        notes: list[str] = []
        if detected_budget is None:
            notes.append("No explicit INR budget detected in brief; caller must supply budget_inr or specify ₹/lakh amount.")
        if not categories:
            notes.append("No specific category matched; planner will evaluate across all eligible dataset categories.")
        if excluded_topics:
            notes.append(f"Excluded content categories detected: {', '.join(excluded_topics)}.")

        objective = brief_text.strip().split(".")[0].strip()[:240]
        return ParsedBrief(
            raw_brief=brief_text,
            objective=objective or "Optimize INR creator budget allocation for near-seven-day views.",
            target_categories=categories,
            excluded_topics=excluded_topics,
            brand_constraints=brand_constraints,
            target_audience=target_audience,
            budget_inr=detected_budget,
            risk_tolerance=risk_tolerance,  # type: ignore[arg-type]
            max_creators=max_creators,
            notes=notes,
            parser_mode="deterministic",
        )

    def parse_revision(
        self,
        original_brief: str,
        revision_instruction: str,
        current_budget_inr: float,
        current_excluded_creator_ids: list[str],
        current_required_creator_ids: list[str],
        current_target_categories: list[str] | None = None,
        current_risk_tolerance: str = "balanced",
        current_max_creators: int | None = None,
    ) -> tuple[ParsedBrief, tuple[str | None, str | None]]:
        base = self.parse(
            original_brief,
            explicit_budget_inr=current_budget_inr,
            explicit_max_creators=current_max_creators,
        )
        base_cats = list(current_target_categories) if current_target_categories else base.target_categories

        llm_delta = self._try_llm_revision_parse(revision_instruction)
        parser_mode = "llm" if llm_delta is not None else "deterministic"

        new_budget = (
            float(llm_delta["budget_inr"])
            if llm_delta and llm_delta.get("budget_inr")
            else (extract_budget_inr(revision_instruction) or current_budget_inr)
        )

        det_cats = extract_categories(revision_instruction)
        if llm_delta and llm_delta.get("target_categories"):
            new_categories = [c for c in llm_delta["target_categories"] if c in KNOWN_CATEGORY_KEYWORDS] or base_cats
        elif det_cats:
            new_categories = det_cats
        else:
            new_categories = base_cats

        lowered = revision_instruction.lower()
        if llm_delta and llm_delta.get("risk_tolerance") in ("conservative", "balanced", "growth"):
            new_risk = str(llm_delta["risk_tolerance"])
        elif any(
            k in lowered
            for k in ("safe", "conservative", "low risk", "reliable", "uncertain", "aggressive", "growth", "upside", "balanced")
        ):
            new_risk = extract_risk_tolerance(revision_instruction)
        else:
            new_risk = current_risk_tolerance

        new_max_creators = (
            int(llm_delta["max_creators"])
            if llm_delta and llm_delta.get("max_creators")
            else (extract_max_creators(revision_instruction) or base.max_creators)
        )

        excluded = {c.upper() for c in current_excluded_creator_ids}
        required = {c.upper() for c in current_required_creator_ids}

        for cid in re.findall(r"\b(?:exclude|remove|drop)\s+(?:creator\s+)?(CR-\d+)\b", revision_instruction, flags=re.IGNORECASE):
            cid_u = cid.upper()
            excluded.add(cid_u)
            required.discard(cid_u)
        for cid in re.findall(r"\b(?:include|require|keep|add)\s+(?:creator\s+)?(CR-\d+)\b", revision_instruction, flags=re.IGNORECASE):
            cid_u = cid.upper()
            required.add(cid_u)
            excluded.discard(cid_u)

        if llm_delta:
            for cid in llm_delta.get("exclude_creator_ids") or []:
                excluded.add(str(cid).upper())
                required.discard(str(cid).upper())
            for cid in llm_delta.get("require_creator_ids") or []:
                required.add(str(cid).upper())
                excluded.discard(str(cid).upper())

        question_info = extract_question_creator(revision_instruction)

        parsed = ParsedBrief(
            raw_brief=f"{original_brief}\n[Revision]: {revision_instruction}",
            objective=base.objective,
            target_categories=new_categories,
            excluded_topics=sorted(set(base.excluded_topics) | set(extract_excluded_topics(revision_instruction))),
            brand_constraints=sorted(set(base.brand_constraints) | set(extract_brand_constraints(revision_instruction))),
            target_audience=base.target_audience,
            budget_inr=round(float(new_budget), 2),
            risk_tolerance=new_risk,  # type: ignore[arg-type]
            excluded_creator_ids=sorted(excluded),
            required_creator_ids=sorted(required),
            max_creators=new_max_creators,
            notes=base.notes + [f"Applied manager revision: {revision_instruction.strip()}"],
            parser_mode=parser_mode,  # type: ignore[arg-type]
        )
        return parsed, question_info

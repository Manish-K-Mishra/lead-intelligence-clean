from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any


@dataclass(frozen=True)
class ScoreResult:
    score: float
    decision: str
    review_reason: str | None
    confidence: float
    factors: dict[str, float | None]
    reasons: list[str]
    missing_fields: list[str]


def clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def parse_date(value: Any) -> date | None:
    text = clean(value)
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def recency_score(last_interaction: date, snapshot_date: date) -> tuple[float, int]:
    days = max(0, (snapshot_date - last_interaction).days)
    if days <= 7:
        return 10, days
    if days <= 30:
        return 8, days
    if days <= 90:
        return 6, days
    if days <= 180:
        return 4, days
    if days <= 365:
        return 2, days
    return 1, days


def company_size_score(value: Any, bands: list[dict[str, Any]]) -> float | None:
    text = clean(value)
    if text is None:
        return None
    try:
        size = int(float(text))
    except (TypeError, ValueError):
        return None
    if size < 1:
        return None
    for band in bands:
        if int(band["min"]) <= size <= int(band["max"]):
            return float(band["score"])
    return None


def score_lead(lead: dict[str, Any], config: dict[str, Any], snapshot_date: date) -> ScoreResult:
    rubric = config["rubric"]
    weights = rubric["weights"]
    unknown = float(rubric["unknown_category_score"])

    source = clean(lead.get("source"))
    industry = clean(lead.get("industry"))
    last_date = parse_date(lead.get("last_interaction_date"))

    factors: dict[str, float | None] = {
        "intent": float(rubric["intent_scores"].get(source, unknown)) if source else None,
        "recency": None,
        "company_size": company_size_score(lead.get("company_size"), rubric["company_size_bands"]),
        "industry": float(rubric["industry_scores"].get(industry, unknown)) if industry else None,
    }

    days_since = None
    if last_date:
        factors["recency"], days_since = recency_score(
            last_date, snapshot_date)

    missing_fields = [
        field
        for field, missing in {
            "company": not lead.get("company"),
            "company_size": factors["company_size"] is None,
            "industry": industry is None,
            "source": source is None,
            "last_interaction_date": last_date is None,
        }.items()
        if missing
    ]

    known_weight = sum(float(weights[k])
                       for k, value in factors.items() if value is not None)
    weighted_sum = sum(float(weights[k]) * float(value)
                       for k, value in factors.items() if value is not None)
    # Missing information lowers confidence, not lead quality.
    score = round(weighted_sum / known_weight, 2) if known_weight else 5.0
    confidence = round(known_weight, 2)

    reasons: list[str] = []
    if factors["intent"] is not None:
        reasons.append(
            f"Intent/source '{source}' scored {factors['intent']:.0f}/10")
    if factors["recency"] is not None:
        reasons.append(
            f"Last interaction was {days_since} day(s) before the dataset snapshot")
    if factors["company_size"] is not None:
        reasons.append(
            f"Company-size fit scored {factors['company_size']:.0f}/10")
    if factors["industry"] is not None:
        reasons.append(
            f"Industry fit '{industry}' scored {factors['industry']:.0f}/10")

    min_conf = float(rubric["minimum_confidence_for_auto_decision"])
    qualified = float(rubric["qualified_threshold"])
    rejected = float(rubric["rejected_threshold"])

    intent_score = factors["intent"]

    if missing_fields:
        decision, review_reason = "review", "REVIEW_MISSING_DATA"
        reasons.append(
            "Important qualification data is missing; preserve the lead for human review"
        )

    elif confidence < min_conf:
        decision, review_reason = "review", "REVIEW_MISSING_DATA"
        reasons.append(
            "There is not enough known evidence for a safe automatic decision"
        )

    elif score >= qualified and intent_score is not None and intent_score > 4:
        decision, review_reason = "qualified", None

    elif score >= qualified and intent_score is not None and intent_score <= 4:
        decision, review_reason = "review", "REVIEW_MIXED_SIGNALS"
        reasons.append(
            "Overall fit is strong, but intent is too weak for automatic qualification"
        )

    elif score <= rejected:
        decision, review_reason = "rejected", None

    else:
        decision, review_reason = "review", "REVIEW_MIXED_SIGNALS"
        reasons.append(
            "Known signals are mixed, so the lead is too close to call automatically"
        )
    return ScoreResult(score, decision, review_reason, confidence, factors, reasons, missing_fields)

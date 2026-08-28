from __future__ import annotations

import json
from typing import Any, Protocol


SYSTEM_PROMPT = (
    "You are a bounded sales qualification assistant. Use only supplied facts. "
    "Do not invent budget, buyer authority, needs, timeline, or company facts. "
    "Return valid JSON only."
)


class LLMError(RuntimeError):
    """Raised when a model adapter cannot return a valid batch response."""


class LLMAdapter(Protocol):
    name: str

    def analyze_batch(self, leads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return one validated advisory result per lead, in input order."""
        ...


def build_batch_prompt(leads: list[dict[str, Any]]) -> str:
    compact = [
        {
            "lead_id": lead["lead_id"],
            "name": lead.get("name"),
            "company": lead.get("company"),
            "company_size": lead.get("company_size"),
            "industry": lead.get("industry"),
            "source": lead.get("source"),
            "days_since_interaction": lead.get("days_since_interaction"),
            "baseline_score": lead.get("baseline_score"),
            "baseline_decision": lead.get("baseline_decision"),
            "factor_scores": lead.get("factor_scores"),
        }
        for lead in leads
    ]

    return (
        "Review this BATCH of leads against the deterministic baseline. "
        "Your judgment is advisory and must not replace the rubric. "

        "For each lead return: "
        "lead_id, score_adjustment (-0.5 to +0.5), judgment (max 25 words), and "
        "outreach_message (max 55 words, only when baseline_decision is qualified; otherwise null). "

        "GROUNDING RULES: "
        "Use only facts explicitly supplied in the lead data. "
        "Do not invent or infer pain points, challenges, goals, objectives, requirements, budget, "
        "authority, purchase timeline, product needs, business problems, or expected benefits. "
        "Do not claim the company needs, wants, or will benefit from something unless that fact is supplied. "
        "Do not use phrases such as 'help your business', 'benefit your company', "
        "'your needs', 'your goals', 'in the market', 'active', 'optimize', "
        "'support your objectives', or similar inferred claims unless explicitly provided. "
        "Prefer neutral wording such as 'discuss the demo request', "
        "'follow up on the referral', 'continue the conversation', or 'answer any questions'. "

        "OUTREACH RULES: "
        "Personalize only using known facts such as contact name, company, industry, source, and interaction recency. "
        "For inbound demo requests, acknowledge the demo request. "
        "For referrals, acknowledge the referral. "
        "For webinar attendance or content downloads, acknowledge only that activity without treating it as confirmed buying intent. "
        "Keep the message natural, concise, professional, and suitable as a first sales message. "
        "Prefer inviting the lead to a short conversation or demo rather than assuming their needs. "

        "Return exactly one JSON object with key 'results' containing an array in input order.\n\n"
        f"LEADS:\n{json.dumps(compact, ensure_ascii=False)}"
    )


def parse_llm_json(text: str, expected_ids: list[int]) -> list[dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].lstrip()

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model returned invalid JSON: {exc}") from exc

    results = obj.get("results") if isinstance(obj, dict) else None
    if not isinstance(results, list):
        raise LLMError("Model response must contain a 'results' array")

    ids = [item.get("lead_id") for item in results if isinstance(item, dict)]
    if ids != expected_ids:
        raise LLMError(
            "Model response lead IDs/order do not match the requested batch")

    validated: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            raise LLMError("Each model result must be an object")
        try:
            adjustment = float(item.get("score_adjustment", 0))
        except (TypeError, ValueError) as exc:
            raise LLMError("score_adjustment must be numeric") from exc
        if not -1.0 <= adjustment <= 1.0:
            raise LLMError("score_adjustment must be within [-1, 1]")
        validated.append(
            {
                "lead_id": int(item["lead_id"]),
                "score_adjustment": adjustment,
                "judgment": str(item.get("judgment") or "No additional model judgment."),
                "outreach_message": item.get("outreach_message"),
            }
        )
    return validated

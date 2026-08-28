from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from .llm import LLMAdapter, LLMError
from .scoring import clean, parse_date, score_lead

REQUIRED_COLUMNS = {"name", "company", "company_size",
                    "industry", "source", "last_interaction_date"}


def load_leads(path: str | Path) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(
                f"CSV missing required column(s): {', '.join(sorted(missing))}")
        return list(reader)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_report(report: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)


def infer_snapshot_date(leads: list[dict[str, Any]]) -> date:
    valid = [parsed for row in leads if (parsed := parse_date(
        row.get("last_interaction_date"))) is not None]
    return max(valid) if valid else date.today()


def chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start: start + size]


def fallback_message(lead: dict[str, Any]) -> str:
    name = lead.get("name") or "there"
    company = lead.get("company") or "your company"
    source = (lead.get("source") or "").strip().lower()

    if "demo" in source:
        return (
            f"Hi {name}, thanks for your demo request for {company}. "
            "Would you be open to a short conversation to continue the discussion "
            "and answer any questions?"
        )

    if "referral" in source:
        return (
            f"Hi {name}, following up on the referral regarding {company}. "
            "Would you be open to a brief conversation to continue the discussion?"
        )

    if "webinar" in source:
        return (
            f"Hi {name}, thanks for attending the webinar. "
            "Would you be open to a short follow-up conversation?"
        )

    if "content" in source:
        return (
            f"Hi {name}, thanks for checking out our content. "
            "Would you be open to a short follow-up conversation?"
        )

    if "sales call" in source:
        return (
            f"Hi {name}, following up on the recent conversation regarding {company}. "
            "Would you be available for a brief follow-up?"
        )

    return (
        f"Hi {name}, following up regarding {company}. "
        "Would you be open to a short conversation?"
    )


def _prepare_rows(leads: list[dict[str, Any]], config: dict[str, Any], snapshot: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lead_id, lead in enumerate(leads, start=1):
        scored = score_lead(lead, config, snapshot)
        last_date = parse_date(lead.get("last_interaction_date"))
        rows.append(
            {
                "lead_id": lead_id,
                "raw": lead,
                "name": clean(lead.get("name")),
                "company": clean(lead.get("company")),
                "company_size": clean(lead.get("company_size")),
                "industry": clean(lead.get("industry")),
                "source": clean(lead.get("source")),
                "days_since_interaction": (snapshot - last_date).days if last_date else None,
                "baseline_score": scored.score,
                "baseline_decision": scored.decision,
                "baseline_review_reason": scored.review_reason,
                "confidence": scored.confidence,
                "factor_scores": scored.factors,
                "rule_reasoning": scored.reasons,
                "missing_fields": scored.missing_fields,
            }
        )
    return rows


def _collect_llm_results(rows: list[dict[str, Any]], llm: LLMAdapter | None, batch_size: int) -> tuple[dict[int, dict[str, Any]], int, int]:
    if llm is None:
        return {}, 0, 0

    by_id: dict[int, dict[str, Any]] = {}
    total_batches = failed_batches = 0
    for batch in chunks(rows, batch_size):
        total_batches += 1
        try:
            for item in llm.analyze_batch(batch):
                by_id[int(item["lead_id"])] = item
        except LLMError:
            failed_batches += 1
    return by_id, total_batches, failed_batches


def _apply_llm(row: dict[str, Any], llm_result: dict[str, Any] | None, config: dict[str, Any], llm_enabled: bool) -> dict[str, Any]:
    raw_adjustment = float(llm_result.get(
        "score_adjustment", 0)) if llm_result else 0.0
    adjustment = max(-0.5, min(0.5, raw_adjustment))
    # Keep model influence bounded: +/- 1 advisory becomes at most +/- 0.5 score.
    final_score = round(
        max(1.0, min(10.0, row["baseline_score"] + adjustment * 0.5)), 2)
    decision = row["baseline_decision"]
    review_reason = row["baseline_review_reason"]

    qualified_threshold = float(config["rubric"]["qualified_threshold"])
    rejected_threshold = float(config["rubric"]["rejected_threshold"])
    if decision == "qualified" and final_score < qualified_threshold:
        decision, review_reason = "review", "REVIEW_LLM_DISAGREEMENT"
    elif decision == "rejected" and final_score > rejected_threshold:
        decision, review_reason = "review", "REVIEW_LLM_DISAGREEMENT"

    if llm_result:
        llm_status = "ok"
        judgment = llm_result["judgment"]
    elif llm_enabled:
        llm_status = "fallback"
        judgment = "LLM unavailable; deterministic rubric retained."
    else:
        llm_status = "disabled"
        judgment = None

    outreach = None
    if decision == "qualified":
        outreach = llm_result.get("outreach_message") if llm_result else None
        outreach = outreach or fallback_message(row["raw"])

    reasoning = list(row["rule_reasoning"])
    if judgment:
        reasoning.append(judgment)

    return {
        "lead_id": row["lead_id"],
        "name": row["name"],
        "company": row["company"],
        "qualification_score": final_score,
        "baseline_score": row["baseline_score"],
        "confidence": row["confidence"],
        "decision": decision,
        "review_reason": review_reason,
        "priority_rank": None,
        "reasoning": reasoning,
        "missing_fields": row["missing_fields"],
        "factor_scores": row["factor_scores"],
        "llm_status": llm_status,
        "llm_adjustment": adjustment,
        "outreach_message": outreach,
    }


def _build_report(output: list[dict[str, Any]], snapshot: date, provider: str, batch_size: int, llm_batches: int, failed_batches: int) -> dict[str, Any]:
    actionable = [row for row in output if row["decision"]
                  in {"qualified", "review"}]
    actionable.sort(
        key=lambda row: (-row["qualification_score"], -row["confidence"], row["lead_id"]))
    for rank, row in enumerate(actionable, start=1):
        row["priority_rank"] = rank

    counts = Counter(row["decision"] for row in output)
    review_reasons = Counter(row["review_reason"]
                             for row in output if row["review_reason"])
    rejected_factors = Counter()
    for row in output:
        if row["decision"] == "rejected":
            for factor, score in row["factor_scores"].items():
                if score is not None and score <= 4:
                    rejected_factors[factor] += 1

    samples = [
        {"lead_id": row["lead_id"], "name": row["name"],
            "company": row["company"], "message": row["outreach_message"]}
        for row in sorted(output, key=lambda row: row["priority_rank"] or 10**9)
        if row["decision"] == "qualified" and row["outreach_message"]
    ][:5]

    total = len(output)
    fallback_count = sum(row["llm_status"] == "fallback" for row in output)
    llm_enabled = provider != "none"
    stats = {
        "qualified": counts["qualified"],
        "review": counts["review"],
        "rejected": counts["rejected"],
        "qualified_pct": round(counts["qualified"] / total * 100, 2) if total else 0,
        "usable_decision_pct": 100.0 if total else 0.0,
        "review_reasons": dict(review_reasons),
        "common_rejection_factors": dict(rejected_factors.most_common()),
    }
    if llm_enabled:
        stats["llm_success_pct"] = round(
            (total - fallback_count) / total * 100, 2) if total else 0

    return {
        "metadata": {
            "pipeline": "rubric_plus_optional_batched_llm",
            "llm_provider": provider,
            "snapshot_date": snapshot.isoformat(),
            "total_processed": total,
            "batch_size": batch_size if llm_enabled else None,
            "llm_batches": llm_batches,
            "failed_llm_batches": failed_batches,
        },
        "stats": stats,
        "sample_outreach_messages": samples,
        "leads": output,
    }


def run_pipeline(leads: list[dict[str, Any]], config: dict[str, Any], llm: LLMAdapter | None = None, provider: str = "none", batch_size: int = 10) -> dict[str, Any]:
    """Single pipeline for baseline, mock, Ollama, and hosted API modes."""
    snapshot = infer_snapshot_date(leads)
    rows = _prepare_rows(leads, config, snapshot)
    llm_results, total_batches, failed_batches = _collect_llm_results(
        rows, llm, batch_size)
    output = [_apply_llm(row, llm_results.get(
        row["lead_id"]), config, llm is not None) for row in rows]
    return _build_report(output, snapshot, provider, batch_size, total_batches, failed_batches)

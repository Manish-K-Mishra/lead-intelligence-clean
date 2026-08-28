from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .llm import LLMError, create_llm
from .pipeline import load_config, load_leads, run_pipeline, write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lead Intelligence System")
    parser.add_argument("input", help="Path to the leads CSV")
    parser.add_argument("--config", default="config.json", help="Qualification rubric JSON")
    parser.add_argument("--output", default="output/output_report.json", help="Output report JSON")
    parser.add_argument("--llm", choices=["none", "mock", "ollama", "api"], default="ollama", help="LLM adapter")
    parser.add_argument("--batch-size", type=int, default=10, help="Leads per LLM request (1-50)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 1 <= args.batch_size <= 50:
        print("ERROR: --batch-size must be between 1 and 50", file=sys.stderr)
        return 2

    try:
        leads = load_leads(Path(args.input))
        config = load_config(Path(args.config))
        llm = create_llm(args.llm)
        report = run_pipeline(leads, config, llm=llm, provider=args.llm, batch_size=args.batch_size)
        write_report(report, Path(args.output))
    except (OSError, ValueError, LLMError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    stats = report["stats"]
    print(f"Processed: {report['metadata']['total_processed']}")
    print(f"Qualified: {stats['qualified']} | Review: {stats['review']} | Rejected: {stats['rejected']}")
    if "llm_success_pct" in stats:
        print(f"LLM success: {stats['llm_success_pct']}%")
    print(f"Report: {args.output}")
    return 0

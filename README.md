Lead Intelligence System

Small CLI project for qualifying inbound SaaS leads, prioritizing sales follow-up, and generating first-touch outreach. The core decision is deterministic and configurable; an LLM is advisory, batched, bounded, and replaceable through adapters.

Mental model

CSV -> validate -> rubric -> confidence -> qualified/review/rejected -> optional batched LLM advice -> priority -> report

The rubric uses four signals:

Intent/source: 35%

Recency: 25%

Company-size fit: 20%

Industry fit: 20%

Missing critical information forces human review rather than automatically lowering the lead score. Confidence represents completeness of scoring evidence, while operationally required fields are validated separately.

A high weighted score alone is not enough for automatic qualification: weak-intent sources such as content downloads cannot auto-qualify solely because the other fit signals are strong.

Ambiguous or incomplete leads go to human review because a false negative can be more expensive than a short manual review.

Project structure

src/lead_intelligence/
  cli.py             # one CLI entry point
  pipeline.py        # one end-to-end pipeline and report builder
  scoring.py         # deterministic business rubric
  llm/
    base.py           # common LLM contract, prompt and response validation
    adapters.py       # Ollama / hosted OpenAI-compatible / mock adapters
    factory.py        # provider selection

Provider-specific code never leaks into the scoring or pipeline. HttpLLMAdapter owns shared HTTP, retry, timeout, prompt, and validation behavior; each real provider only supplies its request/response shape.

Setup

Requires Python 3.11+.

python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

After installation, use the same command from the project root:

lead-intelligence leads_training.csv --llm none
lead-intelligence leads_training.csv --llm mock
lead-intelligence leads_training.csv --llm ollama
lead-intelligence leads_training.csv --llm api

Equivalent module command:

python -m lead_intelligence leads_training.csv --llm ollama

Local Gemma with Ollama

The default local model is:

gemma4:e2b

Confirm Ollama is available:

ollama list

curl http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma4:e2b","messages":[{"role":"user","content":"Reply only with READY"}],"stream":false}'

Then run:

lead-intelligence leads_training.csv \
  --llm ollama \
  --batch-size 10 \
  --output output/gemma_report.json

Optional overrides:

export OLLAMA_MODEL="gemma4:e2b"
export OLLAMA_URL="http://localhost:11434/api/chat"

Hosted API adapter

--llm api supports OpenAI-compatible chat-completions providers. Configure it without changing code:

export LLM_API_KEY="..."
export LLM_MODEL="llama-3.1-8b-instant"
export LLM_BASE_URL="https://api.groq.com/openai/v1/chat/completions"

lead-intelligence leads.csv --llm api

Why four LLM modes?

none: deterministic baseline; validates the business logic without AI.

mock: deterministic test double for batching and failure tests; not presented as a real model.

ollama: real local Gemma via the Ollama HTTP API.

api: real hosted OpenAI-compatible provider.

They do not create four pipelines. All modes use the same run_pipeline(); only the adapter changes.

Safety and robustness

Batches leads; no one-call-per-lead design.

Retries HTTP 429 and common 5xx failures with bounded backoff.

Validates JSON, lead IDs/order, and score-adjustment range.

LLM score influence is capped at +/-0.5 final points.

The deterministic decision remains authoritative. LLM disagreement can demote an automatic decision to human review rather than directly reversing it.

LLM batch failure falls back to deterministic decisions and deterministic outreach for qualified leads.

Missing critical fields go to REVIEW_MISSING_DATA.

Complete but conflicting evidence goes to REVIEW_MIXED_SIGNALS.

Weak intent can block automatic qualification even when the weighted score is otherwise high.

Tests

Install pytest if needed:

python -m pip install pytest

Run:

python -m pytest -q

Validated result:

10 passed in 0.04s

The test suite covers scoring, missing data, mock batching, total LLM outage, invalid model output, adapter shapes, and a 120-lead end-to-end batch run.

Acceptance run

A real local Gemma/Ollama acceptance run processed 120 leads in batches of 10:

Processed: 120
Qualified: 61
Review: 56
Rejected: 3

LLM batches: 12
Failed LLM batches: 1
LLM success: 91.67%
Usable decisions: 100%

The failed LLM batch did not stop the pipeline. The affected leads retained deterministic decisions, and qualified fallback cases still received deterministic outreach messages.

This demonstrates the required 100+ lead processing, batching, error handling, graceful fallback, and full report generation without manual intervention.

Known limitations

The rubric is a prototype assumption because no historical conversion labels or true client ICP were supplied.

The sample data is dated, so recency is measured against the latest valid interaction date in the input dataset. In production, this should use the real processing date or a CRM snapshot timestamp.

LLM output remains advisory and can still produce occasional wording that is less grounded than the deterministic fallback, so real model output should be reviewed on a small batch before a larger production run.
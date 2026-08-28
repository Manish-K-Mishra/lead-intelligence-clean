from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .base import LLMError, SYSTEM_PROMPT, build_batch_prompt, parse_llm_json


@dataclass
class HttpLLMAdapter:
    """Shared HTTP/retry implementation. Providers only define payload/headers/response extraction."""

    model: str
    base_url: str
    timeout_seconds: int = 120
    max_retries: int = 2
    name: str = "http"

    def _payload(self, prompt: str) -> dict[str, Any]:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json"}

    def _extract_text(self, response: dict[str, Any]) -> str:
        raise NotImplementedError

    def analyze_batch(self, leads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prompt = build_batch_prompt(leads)
        request = urllib.request.Request(
            self.base_url,
            data=json.dumps(self._payload(prompt)).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        expected_ids = [int(lead["lead_id"]) for lead in leads]
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    body = json.loads(response.read().decode("utf-8"))
                return parse_llm_json(self._extract_text(body), expected_ids)
            except urllib.error.HTTPError as exc:
                last_error = exc
                retryable = exc.code in {429, 500, 502, 503, 504}
                if not retryable or attempt >= self.max_retries:
                    break
                retry_after = exc.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
                time.sleep(min(delay, 8))
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError, LLMError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2**attempt, 8))

        raise LLMError(f"{self.name} batch failed after retries: {last_error}")


@dataclass
class OllamaAdapter(HttpLLMAdapter):
    model: str = "gemma4:e2b"
    base_url: str = "http://localhost:11434/api/chat"
    timeout_seconds: int = 120
    max_retries: int = 2
    name: str = "ollama"

    def _payload(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }

    def _extract_text(self, response: dict[str, Any]) -> str:
        return str(response["message"]["content"])


@dataclass
class OpenAICompatibleAdapter(HttpLLMAdapter):
    api_key: str = ""
    model: str = "llama-3.1-8b-instant"
    base_url: str = "https://api.groq.com/openai/v1/chat/completions"
    timeout_seconds: int = 60
    max_retries: int = 3
    name: str = "api"

    @classmethod
    def from_env(cls) -> "OpenAICompatibleAdapter":
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMError("Set LLM_API_KEY (or OPENAI_API_KEY) before using --llm api")
        return cls(
            api_key=key,
            model=os.environ.get("LLM_MODEL", cls.model),
            base_url=os.environ.get("LLM_BASE_URL", cls.base_url),
        )

    def _payload(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _extract_text(self, response: dict[str, Any]) -> str:
        return str(response["choices"][0]["message"]["content"])


@dataclass
class MockAdapter:
    """Deterministic test double. It never claims to be a real model."""

    name: str = "mock"

    def analyze_batch(self, leads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for lead in leads:
            source = lead.get("source") or "unknown source"
            industry = lead.get("industry") or "unknown industry"
            company = lead.get("company") or "your company"
            name = lead.get("name") or "there"
            decision = lead.get("baseline_decision")
            adjustment = 0.5 if source == "Inbound demo request" else -0.25 if source in {"Content download", "LinkedIn outreach"} else 0.0
            results.append(
                {
                    "lead_id": lead["lead_id"],
                    "score_adjustment": adjustment,
                    "judgment": f"{source} with {industry} context is consistent with the baseline {decision} decision.",
                    "outreach_message": (
                        f"Hi {name}, thanks for your interest. I noticed {company} works in {industry}. "
                        "Would a short conversation this week be useful to explore whether there is a fit?"
                        if decision == "qualified"
                        else None
                    ),
                }
            )
        return results

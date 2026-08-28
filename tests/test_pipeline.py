import json
from pathlib import Path
import unittest

from lead_intelligence.llm import LLMError, MockAdapter, parse_llm_json
from lead_intelligence.pipeline import load_leads, run_pipeline

ROOT = Path(__file__).resolve().parents[1]


class AlwaysFailAdapter:
    name = "fail"

    def analyze_batch(self, leads):
        raise LLMError("simulated outage")


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        cls.testing = load_leads(ROOT / "leads_testing.csv")

    def test_none_uses_same_pipeline(self):
        report = run_pipeline(self.testing, self.config, llm=None, provider="none", batch_size=7)
        self.assertEqual(report["metadata"]["total_processed"], len(self.testing))
        self.assertEqual(report["metadata"]["llm_batches"], 0)
        self.assertNotIn("llm_success_pct", report["stats"])

    def test_mock_batches_all_leads(self):
        report = run_pipeline(self.testing, self.config, llm=MockAdapter(), provider="mock", batch_size=7)
        self.assertEqual(report["metadata"]["total_processed"], len(self.testing))
        self.assertEqual(report["metadata"]["llm_batches"], 3)
        self.assertEqual(report["stats"]["llm_success_pct"], 100.0)

    def test_llm_failure_falls_back_without_losing_decisions(self):
        report = run_pipeline(self.testing, self.config, llm=AlwaysFailAdapter(), provider="fail", batch_size=10)
        self.assertEqual(report["metadata"]["failed_llm_batches"], 2)
        self.assertEqual(report["stats"]["usable_decision_pct"], 100.0)
        self.assertEqual(report["stats"]["llm_success_pct"], 0.0)

    def test_parser_rejects_wrong_ids(self):
        with self.assertRaises(LLMError):
            parse_llm_json('{"results":[{"lead_id":2,"score_adjustment":0}]}', [1])

    def test_120_leads_process_in_batches(self):
        leads = load_leads(ROOT / "tests" / "leads_120.csv")
        report = run_pipeline(leads, self.config, llm=MockAdapter(), provider="mock", batch_size=12)
        self.assertEqual(report["metadata"]["total_processed"], 120)
        self.assertEqual(report["metadata"]["llm_batches"], 10)
        self.assertEqual(report["metadata"]["failed_llm_batches"], 0)


if __name__ == "__main__":
    unittest.main()

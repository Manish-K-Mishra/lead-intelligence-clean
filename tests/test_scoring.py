from datetime import date
import json
from pathlib import Path
import unittest

from lead_intelligence.scoring import score_lead

ROOT = Path(__file__).resolve().parents[1]


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        cls.snapshot = date(2024, 1, 20)

    def test_strong_demo_lead_qualifies(self):
        lead = {"name": "Strong Lead", "company": "GoodCo", "company_size": "300", "industry": "SaaS", "source": "Inbound demo request", "last_interaction_date": "2024-01-19"}
        result = score_lead(lead, self.config, self.snapshot)
        self.assertEqual(result.decision, "qualified")
        self.assertGreaterEqual(result.score, 7)

    def test_missing_size_is_review_not_reject(self):
        lead = {"name": "Incomplete", "company": "GoodCo", "company_size": "", "industry": "SaaS", "source": "Inbound demo request", "last_interaction_date": "2024-01-19"}
        result = score_lead(lead, self.config, self.snapshot)
        self.assertEqual(result.decision, "review")
        self.assertEqual(result.review_reason, "REVIEW_MISSING_DATA")
        self.assertGreaterEqual(result.score, 7)
        self.assertLess(result.confidence, 1.0)

    def test_stale_weak_lead_not_qualified(self):
        lead = {"name": "Weak", "company": "TinyCo", "company_size": "1", "industry": "Hospitality", "source": "LinkedIn outreach", "last_interaction_date": "2022-06-15"}
        result = score_lead(lead, self.config, self.snapshot)
        self.assertNotEqual(result.decision, "qualified")


if __name__ == "__main__":
    unittest.main()

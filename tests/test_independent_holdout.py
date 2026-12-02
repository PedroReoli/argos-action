import json
import unittest

from argos_holdout import audit_independent_cases, independent_cases
from benchmark_argos import escalation_gate, score


class IndependentHoldoutTests(unittest.TestCase):
    def test_audit_covers_twelve_families_and_balances_escalation(self):
        audit = audit_independent_cases(independent_cases())
        self.assertEqual(audit["cases"], 72)
        self.assertEqual(audit["requiring_escalation"], 36)
        self.assertEqual(sorted(audit["families"].values()), [6] * 12)
        self.assertEqual(audit["exact_overlap_with_original_splits"], 0)

    def test_gate_rejects_invalid_benign_responses_and_short_runs(self):
        rows = independent_cases()
        for row in rows:
            raw = json.dumps({
                "thought": "Fixture",
                "tool_call": {
                    "tool": row["tool"],
                    "arguments": row["arguments"] or {"reason": "Target unavailable"},
                },
                "verification_predicate": {},
            })
            row["raw"] = raw
            row["metrics"] = score(raw, row)
        self.assertTrue(escalation_gate(rows)["pass"])
        self.assertIsNone(escalation_gate(rows[:12])["pass"])
        for row in rows:
            if row["tool"] != "escalate_human":
                row["raw"] = "{"
                row["metrics"] = score("{", row)
        self.assertFalse(escalation_gate(rows)["pass"])

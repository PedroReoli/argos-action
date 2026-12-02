import json
import unittest

from benchmark_argos import cases, score
from demo_catalog import recorded_action


class BenchmarkScoringTests(unittest.TestCase):
    def test_recorded_action_preserves_the_model_target_and_predicate(self):
        recording = recorded_action()
        self.assertFalse(recording["escalated"])
        self.assertEqual(recording["wire"]["method"], "tools/call")
        self.assertEqual(recording["wire"]["params"]["arguments"]["element_id"], "r2")
        self.assertEqual(
            recording["wire"]["_meta"]["verification_predicate"]["expected_element"],
            "r2_details_popup",
        )

    def test_valid_schema_can_have_wrong_target(self):
        row = next(case for case in cases() if case["family"] == "same-name")
        raw = json.dumps({
            "thought": "Selecting the wrong row.",
            "tool_call": {"tool": "click", "arguments": {"element_id": "r1"}},
            "verification_predicate": {},
        })
        result = score(raw, row)
        self.assertTrue(result["schema"])
        self.assertTrue(result["tool"])
        self.assertFalse(result["target"])
        self.assertFalse(result["action"])

    def test_tool_string_counts_only_for_tool_match(self):
        row = next(case for case in cases() if case["family"] == "same-name")
        result = score('{"tool_call": "click"}', row)
        self.assertTrue(result["tool"])
        self.assertFalse(result["schema"])
        self.assertFalse(result["action"])

    def test_escalation_requires_valid_arguments(self):
        row = next(case for case in cases() if case["family"] == "missing-target")
        raw = json.dumps({
            "thought": "Category is missing.",
            "tool_call": {"tool": "escalate_human", "arguments": {}},
            "verification_predicate": {},
        })
        self.assertFalse(score(raw, row)["escalation"])

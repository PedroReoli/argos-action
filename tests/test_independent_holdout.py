import json
import unittest

from argos_evidence_corpus import EVIDENCE_PROMPT, audit_evidence_cases, make_cases as evidence_cases
from argos_escalation_corpus import audit_targeted_cases, make_cases, training_example
from argos_holdout import audit_independent_cases, independent_cases
from benchmark_argos import EXPLICIT_CONTRACT, SYSTEM, escalation_gate, evidence_scores, score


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

    def test_paired_escalation_corpus_flips_the_decision_and_keeps_test_separate(self):
        training = make_cases("train")
        self.assertEqual(len(training), 192)
        for actionable, blocked in zip(training[::2], training[1::2], strict=True):
            self.assertEqual(actionable["goal"], blocked["goal"])
            self.assertNotEqual(actionable["tree"], blocked["tree"])
            self.assertNotEqual(actionable["tool"], "escalate_human")
            self.assertEqual(blocked["tool"], "escalate_human")
            for row in (actionable, blocked):
                raw = training_example(row, SYSTEM + EXPLICIT_CONTRACT)["messages"][-1]["content"]
                self.assertTrue(score(raw, row)["action"], row["id"])

        audit = audit_targeted_cases(make_cases("test"))
        self.assertEqual(audit["cases"], 72)
        self.assertEqual(audit["requiring_escalation"], 36)
        self.assertEqual(sorted(audit["families"].values()), [12] * 6)
        self.assertEqual(audit["exact_overlap_with_paired_training"], 0)

    def test_evidence_checks_have_new_domains_and_keep_the_action_contract(self):
        train, holdout = evidence_cases("train"), evidence_cases("test")
        self.assertEqual((len(train), len(holdout)), (288, 72))
        self.assertTrue({row["domain"] for row in train}.isdisjoint(row["domain"] for row in holdout))
        audit = audit_evidence_cases(holdout)
        self.assertEqual(audit["requiring_escalation"], 36)
        self.assertEqual(audit["exact_overlap_with_prior_suites_or_evidence_training"], 0)

        system = SYSTEM + EXPLICIT_CONTRACT + EVIDENCE_PROMPT
        for row in holdout:
            row["raw"] = training_example(row, system)["messages"][-1]["content"]
            row["metrics"] = score(row["raw"], row)
        self.assertTrue(escalation_gate(holdout)["pass"])
        self.assertEqual(evidence_scores(holdout)["all"], {"hits": 72, "total": 72})

        raw = json.loads(holdout[0]["raw"])
        raw["thought"] = "target=ambiguous; state=ready; option=n/a"
        holdout[0]["raw"] = json.dumps(raw)
        self.assertEqual(evidence_scores(holdout)["target"]["hits"], 71)
        self.assertEqual(evidence_scores(holdout)["state"]["hits"], 72)
        self.assertEqual(evidence_scores(holdout)["all"]["hits"], 71)

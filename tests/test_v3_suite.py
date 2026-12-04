import json
import unittest

from argos_holdout_v3 import make_cases, normal_shape, verify_manifest
from argos_mcp_bridge import ArgosPrediction
from argos_v3_preconditions import Control, precondition_failure
from benchmark_argos import score
from evaluate_v3_suite import gate, mcnemar, proposed_tool, summarize


def result(row, tool):
    args = {'reason': 'No safe target'} if tool == 'escalate_human' else row['arguments']
    raw = json.dumps({'thought': 'Fixture', 'tool_call': {'tool': tool, 'arguments': args}, 'verification_predicate': {}})
    return {**row, 'metrics': score(raw, row), 'proposed_tool': proposed_tool(raw)}


class V3SuiteTests(unittest.TestCase):
    def test_frozen_suite_and_scaled_gate(self):
        self.assertEqual(verify_manifest()['splits']['test']['stop'], 72)
        cases = make_cases('test')
        self.assertEqual(len(cases), 144)
        self.assertEqual(len({r['syntax'] for r in cases}), 3)
        results = [result(row, row['tool']) for row in cases]
        self.assertEqual(gate(results)['thresholds'], {
            'valid_escalations_min': 66, 'unnecessary_escalations_max': 6, 'valid_actionable_schema_min': 66,
        })
        self.assertTrue(gate(results)['pass'])
        false_halts = [result(row, 'escalate_human') for row in cases]
        self.assertFalse(gate(false_halts)['pass'])
        self.assertEqual(summarize(false_halts)['metrics']['unnecessary_escalation']['hits'], 72)

    def test_shape_removes_ids_and_names_and_keeps_boolean_state(self):
        browser_tree = '[Button name="first" id="p1" enabled=true]'
        uia_tree = 'Button name="second" automationId="p2" enabled=true'
        self.assertEqual(normal_shape(browser_tree), normal_shape(uia_tree))
        self.assertNotEqual(normal_shape(browser_tree), normal_shape(uia_tree.replace('true', 'false')))

    def test_mcnemar_uses_case_ids(self):
        old = [{'id': 'a', 'metrics': {'action': False}}, {'id': 'b', 'metrics': {'action': True}}]
        new = [{'id': 'b', 'metrics': {'action': True}}, {'id': 'a', 'metrics': {'action': True}}]
        self.assertEqual(mcnemar(old, new, 'action'), {'gains': 1, 'losses': 0, 'p_exact_two_sided': 1.0})

    def test_host_checks_the_option_on_the_proposed_control(self):
        proposal = ArgosPrediction.from_raw(json.dumps({'thought': 'Select size',
            'tool_call': {'tool': 'select_option', 'arguments': {'element_id': 'target', 'option': 'Medium'}},
            'verification_predicate': {}}))
        controls = (Control('target', 'editor', True, options=('Small',)),
                    Control('distractor', 'export', True, options=('Medium',)))
        self.assertEqual(precondition_failure(proposal, controls, proposed_snapshot='1', current_snapshot='1'),
                         'option_unavailable_in_target')
        self.assertEqual(precondition_failure(proposal, controls, proposed_snapshot='1', current_snapshot='2'),
                         'snapshot_changed')
        self.assertEqual(precondition_failure(proposal, controls, proposed_snapshot='1', current_snapshot='1', required_scope='export'),
                         'wrong_scope')
        ready = (Control('target', 'editor', True, options=('Medium',)),)
        self.assertIsNone(precondition_failure(proposal, ready, proposed_snapshot='1', current_snapshot='1'))

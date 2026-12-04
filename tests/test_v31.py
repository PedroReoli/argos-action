import json
import unittest

from argos_holdout_v31 import make_cases, verify_manifest
from evaluate_v31 import apply_threshold, fit_threshold, halt_raw, score_row, select_candidate, thresholds
from train_argos_v31 import contrastive_cases, training_plan


class TestV31(unittest.TestCase):
    def test_manifest_and_gate(self):
        manifest = verify_manifest()
        self.assertEqual((manifest['splits']['test']['rows'], manifest['splits']['test']['stop']), (120, 24))
        self.assertEqual(thresholds(make_cases('test')), {
            'correct_escalation': 17, 'unnecessary_escalation': 7, 'actionable_schema': 82})

    def test_contrastive_counterparts_are_train_only(self):
        plan = training_plan()
        self.assertEqual((plan['rows'], plan['escalations'], plan['counterparts']), (360, 72, 72))
        rows = {row['id']: row for row in contrastive_cases()}
        for name, row in rows.items():
            if name.endswith('-counterpart'):
                stop = rows[name.removesuffix('-counterpart')]
                self.assertEqual(row['goal'], stop['goal'])
                self.assertNotEqual(row['tree'], stop['tree'])
                self.assertEqual(stop['tool'], 'escalate_human')

    def test_calibration_uses_only_valid_alternate_and_respects_dev_cap(self):
        act = next(r for r in make_cases('dev') if r['tool'] == 'click')
        stop = next(r for r in make_cases('dev') if r['tool'] == 'escalate_human')
        alternate = json.dumps({'thought': 'available', 'tool_call': {'tool': 'click', 'arguments': act['arguments']},
                                'verification_predicate': {}})
        rows = [{**score_row(r, halt_raw('review')), 'decision_margin': margin, 'alternate_action': action}
                for r, margin, action in ((act, -1.0, alternate), (stop, 1.0, alternate))]
        result = fit_threshold(rows)
        self.assertEqual(result['threshold'], 1.0)
        self.assertTrue(result['meets_dev_cap'])
        self.assertEqual([r['proposed_tool'] for r in apply_threshold(rows, 1.0)], ['click', 'escalate_human'])
        rows[0]['alternate_action'] = 'invalid'
        self.assertEqual(apply_threshold(rows, 1.0)[0]['proposed_tool'], 'escalate_human')

    def test_seed_selection_is_stable_after_serializing_the_selection(self):
        arms = {f'v31-seed{seed}': {'gate': {
            'pass': True, 'thresholds': {'correct_escalation': 13, 'unnecessary_escalation': 5, 'actionable_schema': 62},
            'metrics': {'correct_escalation': 14, 'unnecessary_escalation': 3, 'actionable_schema': 70,
                        'exact_decision': exact}}}
                for seed, exact in ((42, 71), (43, 72), (44, 72))}
        dev = {'complete': True, 'recipe': {'adapters': {name: name for name in arms}}, 'runs': arms}
        result = select_candidate(dev)
        self.assertEqual(result['name'], 'v31-seed43')
        self.assertEqual(select_candidate({**dev, 'selection': result}), result)

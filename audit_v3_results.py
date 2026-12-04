"""Re-score the frozen v3 responses and tabulate exact paired comparisons."""

import json
from collections import Counter
from pathlib import Path

from argos_holdout_v3 import make_cases, verify_manifest
from benchmark_argos import score
from evaluate_v3_suite import MODELS, mcnemar, proportion, proposed_tool, summarize, write_report

RESULTS = Path(__file__).resolve().parent / 'docs/results/v3'
TABLE_METRICS = {
    'schema': 'Valid schema', 'tool': 'Correct tool', 'target': 'Correct target',
    'action': 'Exact decision', 'escalation_recall': 'Correct escalation',
    'unnecessary_escalation': 'Unnecessary escalation', 'actionable_schema': 'Actionable schema',
    'actionable_exact': 'Exact decision when actionable',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def score_rows(rows):
    return [{**row, 'metrics': score(row['raw'], row), 'proposed_tool': proposed_tool(row['raw'])}
            for row in rows]


def frozen_predictions():
    final = read_json(RESULTS / 'final.json')
    expected = make_cases('test')
    frozen = verify_manifest()['splits']['test']
    if not final['complete'] or final['recipe']['suite_sha256'] != frozen['sha256'] or set(final['runs']) != set(MODELS):
        raise ValueError('Expected the complete result for the preregistered frozen suite')
    runs = {}
    for model in MODELS:
        saved = final['runs'][model]
        rows = saved['cases']
        if [{key: row[key] for key in case} for row, case in zip(rows, expected, strict=True)] != expected:
            raise ValueError(f'Frozen inputs differ for {model}')
        rescored = score_rows(rows)
        if rows != rescored:
            raise ValueError(f'Saved case scores differ for {model}')
        totals = summarize(rescored)
        if json.loads(json.dumps(totals)) != {key: saved[key] for key in totals}:
            raise ValueError(f'Saved aggregate scores differ for {model}')
        runs[model] = rescored
    return final, runs


def with_actionable_exact(rows):
    result = summarize(rows)
    actionable = [r for r in rows if r['tool'] != 'escalate_human']
    result['metrics']['actionable_exact'] = proportion(sum(r['metrics']['action'] for r in actionable), len(actionable))
    return result


def outcomes(rows, subset):
    for row in rows:
        is_stop = row['tool'] == 'escalate_human'
        if subset == 'all' or (subset == 'stop') == is_stop:
            metrics = row['metrics']
            yield {'id': row['id'], 'metrics': {
                'exact_decision': metrics['action'],
                'correct_escalation': metrics['escalation'],
                'avoids_unnecessary_escalation': not (metrics['schema'] and row['proposed_tool'] == 'escalate_human'),
            }}


def paired_results(runs):
    comparisons = {}
    for reference in ('v2', 'v2-evidence'):
        comparison = {}
        for metric, subset in (('exact_decision', 'all'), ('correct_escalation', 'stop'),
                               ('avoids_unnecessary_escalation', 'act')):
            old, new = (list(outcomes(runs[name], subset)) for name in (reference, 'v3'))
            paired = mcnemar(old, new, metric)
            comparison[metric] = {'n': len(old), 'b_reference_only': paired['losses'],
                                  'c_v3_only': paired['gains'], 'p_exact_two_sided': paired['p_exact_two_sided']}
        comparisons[f'{reference}_vs_v3'] = comparison
    return comparisons


def target_transitions(runs):
    changes = {name: {'by_proposed_tool': Counter(), 'by_family': Counter(), 'case_ids': []}
               for name in ('losses', 'gains')}
    for old, new in zip(runs['v2-evidence'], runs['v3'], strict=True):
        before, after = (r['metrics']['target'] for r in (old, new))
        if before != after:
            direction = 'gains' if after else 'losses'
            changes[direction]['by_proposed_tool'][f"{old['proposed_tool']} -> {new['proposed_tool']}"] += 1
            changes[direction]['by_family'][new['family']] += 1
            changes[direction]['case_ids'].append(new['id'])
    return changes


def main():
    final, runs = frozen_predictions()
    historical = read_json(RESULTS.parent / 'argos-v2-colab.json')['runs']['lora-v2']['cases']
    v1_invalid = [row for row in runs['v1'] if not row['metrics']['schema']]
    examples = ('test-0-0-absent-item-act', 'test-0-0-ambiguous-item-stop',
                'test-0-0-ambiguous-item-act')
    audit = {
        'source': 'docs/results/v3/final.json', 'holdout_sha256': final['recipe']['suite_sha256'],
        'predictions_rescored': sum(map(len, runs.values())),
        'checkpoints': {name: with_actionable_exact(rows) for name, rows in runs.items()},
        'mcnemar': paired_results(runs),
        'target_transitions_v2_evidence_vs_v3': target_transitions(runs),
        'independent72_v2_exact': proportion(sum(r['metrics']['action'] for r in score_rows(historical)), len(historical)),
        'v1_invalid_examples': {r['id']: r['raw'] for r in v1_invalid if r['id'] in examples},
    }
    if len(audit['v1_invalid_examples']) < 2:
        raise ValueError('Expected at least two archived v1 invalid examples')
    write_report(RESULTS / 'audit.json', audit)


if __name__ == '__main__':
    main()

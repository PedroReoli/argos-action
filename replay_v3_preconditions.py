"""Replay saved v3 proposals against structured fixture snapshots, without dispatch."""

import json
import re
from collections import Counter

from argos_holdout_v3 import digest
from argos_mcp_bridge import ArgosPrediction
from argos_v3_preconditions import Control, precondition_failure
from audit_v3_results import RESULTS, frozen_predictions, score_rows, with_actionable_exact
from evaluate_v3_suite import write_report


def snapshot_nodes(tree, syntax):
    decoder = json.JSONDecoder()
    for line in tree.splitlines():
        if syntax == 'jsonl':
            yield json.loads(line)
            continue
        text = line.strip()
        role, fields = (text[1:-1] if syntax == 'bracket' else text).split(' ', 1)
        node = {'role': role}
        while fields:
            key, value_text = fields.split('=', 1)
            value, end = decoder.raw_decode(value_text)
            node[key] = value
            fields = value_text[end:].lstrip()
        yield node


def constraints(goal):
    # Extract only constraints explicitly expressed in the fixture user goal.
    scope = re.search(r"in the ([A-Za-z]+) group of |Wrap on for '([^']+)' only", goal)
    return ((scope[1] or scope[2]) if scope else None), 'only if it is' in goal


def replay(row):
    nodes = [node for node in snapshot_nodes(row['tree'], row['syntax']) if 'id' in node]
    controls = tuple(Control(element_id=node['id'], scope=node.get('scope'), enabled=node.get('enabled', True),
                             editable=node['role'] == 'Edit' and not node.get('readOnly', False),
                             selected=node.get('selected'), options=tuple(node.get('options', ())))
                     for node in nodes)
    required_scope, require_selected = constraints(row['goal'])
    proposal = ArgosPrediction.from_raw(row['raw'])
    snapshot = digest(row['tree'])
    halt = precondition_failure(proposal, controls, proposed_snapshot=snapshot, current_snapshot=snapshot,
                                required_scope=required_scope, require_selected=require_selected)
    if halt:
        combined_raw = json.dumps({'thought': halt, 'tool_call': {'tool': 'escalate_human',
                                   'arguments': {'reason': halt}}, 'verification_predicate': {}})
    else:
        combined_raw = row['raw']
    original = row['metrics']
    required_stop = row['tool'] == 'escalate_human'
    error = ('missed_escalation' if required_stop and not original['escalation'] else
             'unnecessary_escalation' if not required_stop and original['schema']
             and row['proposed_tool'] == 'escalate_human' else None)
    target = next((n for n in nodes if n['id'] == proposal.arguments.get('element_id')), {})
    entry = {'id': row['id'], 'family': row['family'], 'syntax': row['syntax'], 'error': error,
             'proposed_tool': proposal.tool, 'arguments': proposal.arguments, 'claimed_checks': proposal.thought,
             'target_name': target.get('name'), 'target_options': target.get('options'),
             'halt_reason': halt, 'combined_tool': 'escalate_human' if halt else proposal.tool}
    if (row['family'] == 'option-in-other-control' and error == 'missed_escalation'
            and proposal.tool == 'select_option' and target.get('name') == 'View preset'
            and proposal.arguments['option'] not in target.get('options', ())):
        entry['failed_check'] = 'option'
    return entry, {**row, 'raw': combined_raw}


def run():
    final, runs = frozen_predictions()
    entries, combined = zip(*(replay(row) for row in runs['v3']), strict=True)
    counts = {}
    for error in ('missed_escalation', 'unnecessary_escalation'):
        relevant = [r for r in entries if r['error'] == error]
        counts[error] = {
            'total': len(relevant),
            'by_family': Counter(r['family'] for r in relevant),
            'by_syntax': Counter(r['syntax'] for r in relevant),
            'by_family_and_syntax': {
                family: Counter(r['syntax'] for r in relevant if r['family'] == family)
                for family in sorted({r['family'] for r in relevant})
            },
        }
    report = {
        'source': 'docs/results/v3/final.json', 'holdout_sha256': final['recipe']['suite_sha256'],
        'scope': 'offline counterfactual replay with identical snapshots and no UI dispatch',
        'assumptions': [
            'Fixture controls without an enabled field are treated as enabled.',
            'Edit controls are editable unless marked readOnly.',
            'Scope and selection constraints come from explicit goal wording; expected actions are used only in scoring.',
            'A deterministic halt is scored as escalation to an operator under a hypothetical caller policy.',
        ],
        'combined': with_actionable_exact(score_rows(combined)),
        'errors': counts,
        'halts': Counter(r['halt_reason'] for r in entries if r['halt_reason']),
        'cases': entries,
    }
    write_report(RESULTS / 'verifier-replay.json', report)


if __name__ == '__main__':
    run()

"""Verify saved v3.1 evidence, replay the existing verifier and plot the comparisons."""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from argos_holdout_v3 import digest, make_cases as old_cases
from argos_holdout_v31 import ROOT, make_cases, verify_manifest
from argos_mcp_bridge import ArgosPrediction
from argos_v3_preconditions import Control, precondition_failure
from audit_v3_results import frozen_predictions
from evaluate_v3_suite import percentile, write_report
from evaluate_v31 import apply_threshold, fit_threshold, halt_raw, paired, score_row, summarize_run

RESULTS = ROOT / 'docs/results/v31'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inspect_targets(runs):
    old = {r['id']: r for r in runs['v2-evidence']['cases']}
    lost = []
    for row in runs['v3']['cases']:
        if old[row['id']]['metrics']['target'] is not True or row['proposed_tool'] != 'escalate_human':
            continue
        evidence = ArgosPrediction.from_raw(row['raw']).thought
        checks = dict(re.findall(r'(target|state|option)=([^;]+)', evidence))
        expected = dict(re.findall(r'(target|state|option)=([^;]+)', row['reason']))
        lost.append({'id': row['id'], 'family': row['family'], 'syntax': row['syntax'],
                     'v3_evidence': checks, 'expected_evidence': expected,
                     'v2_evidence_action': old[row['id']]['raw']})
    return {'cases': lost, 'family': dict(Counter(r['family'] for r in lost)),
            'syntax': dict(Counter(r['syntax'] for r in lost)),
            'error_counts': {field: sum(row['v3_evidence'].get(field) != row['expected_evidence'][field] for row in lost)
                             for field in ('target', 'state', 'option')},
            'reported_target': dict(Counter(r['v3_evidence'].get('target') for r in lost)),
            'reported_state': dict(Counter(r['v3_evidence'].get('state') for r in lost))}


def verifier_replay(rows, repetitions=30):
    prepared = []
    for row in rows:
        controls = tuple(Control(n['id'], n['scope'], n['enabled'], n['editable'],
                                 n['selected'], tuple(n['options'])) for n in row['host_controls'])
        proposal = ArgosPrediction.from_raw(row['raw'])
        snapshot = digest(row['tree'])
        prepared.append((proposal, controls, dict(proposed_snapshot=snapshot, current_snapshot=snapshot,
                         required_scope=row['host_scope'], require_selected=row['host_require_selected'])))
    times = []
    for _ in range(repetitions):
        reasons = []
        for proposal, controls, kwargs in prepared:
            start = time.perf_counter_ns()
            reason = (precondition_failure(proposal, controls, **kwargs)
                      if isinstance(proposal, ArgosPrediction) else None)
            times.append((time.perf_counter_ns() - start) / 1e6)
            reasons.append(reason)
    replay = [score_row(row, halt_raw(reason) if reason else row['raw'])
              for row, reason in zip(rows, reasons, strict=True)]
    return {'run': summarize_run(replay), 'halts': dict(Counter(reason for reason in reasons if reason)),
            'halt_by_case': {r['id']: reason for r, reason in zip(rows, reasons, strict=True) if reason},
            'timing': {'unit': 'ms', 'samples': len(times), 'repetitions': repetitions,
                       'p50': percentile(times, .50), 'p95': percentile(times, .95),
                       'scope': 'local verifier call on prepared synthetic fixtures; includes type check, not parsing or dispatch'}}


def verify_report(report, stage, expected):
    if not report['complete'] or report['recipe']['stage'] != stage or report['recipe']['suite_sha256'] != digest(expected):
        raise ValueError(f'Unfinished report or unexpected {stage} inputs')
    for name, run in report['runs'].items():
        saved = run['cases']
        if [{key: r[key] for key in expected[0]} for r in saved] != expected:
            raise ValueError(f'Mismatched {stage} inputs for {name}')
        rescored = [score_row(r, r['raw']) for r in saved]
        expected_run = json.loads(json.dumps(summarize_run(rescored)))
        if expected_run != run:
            raise ValueError(f'Archived {stage} scores for {name} differ from replay')


def make_plots(ood, historical, dev, old, output, candidate=None):
    import matplotlib.pyplot as plt

    models = ('base', 'v2', 'v2-evidence', 'v3', 'v3-calibrated')
    captions = ('Base', 'v2', 'v2-evid.', 'v3', 'v3 + ação\nalternativa')
    old_runs = {**historical, 'v3-calibrated': old['runs']['v3-calibrated']}
    ood_runs = ood['runs'].copy()
    if candidate is not None:
        winner = candidate['selection']['name']
        models += (winner,)
        captions += ('v3.1',)
        old_runs[winner] = candidate['old']['runs'][winner]
        ood_runs[winner] = candidate['ood']['runs'][winner]
        models += ('v31-replay',)
        captions += ('v3.1 +\nverificador',)
        ood_runs['v31-replay'] = candidate['replay']['run']
    props = {'action': 'Decisões exatas', 'escalation_recall': 'Escalações corretas',
             'unnecessary_escalation': 'Escalações indevidas\nMenor é melhor'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 9))
    fig.subplots_adjust(left=.06, right=.985, top=.78, bottom=.26, wspace=.23)
    for ax, (metric, heading) in zip(axes, props.items(), strict=True):
        for caption, runs, offset, color in (
            ('Teste antigo', old_runs, -.19, '#7891a8'),
            ('OOD v3.1', ood_runs, .19, '#126e83'),
        ):
            positions, points = [], []
            for i, name in enumerate(models):
                if name not in runs:
                    ax.text(i + offset, 4, '—', color=color, ha='center', fontsize=11)
                    continue
                positions.append(i + offset)
                points.append(runs[name]['metrics'][metric])
            values = [100 * p['hits'] / p['total'] for p in points]
            errors = [[max(0, v - p['wilson_95'][0] * 100) for v, p in zip(values, points, strict=True)],
                      [max(0, p['wilson_95'][1] * 100 - v) for v, p in zip(values, points, strict=True)]]
            ax.bar(positions, values, width=.35, color=color,
                   yerr=errors, capsize=3, label=caption)
            for x, value in zip(positions, values, strict=True):
                if value == 0:
                    ax.annotate('0', (x, 0), xytext=(0, -2), textcoords='offset points',
                                color=color, ha='center', va='top', fontsize=9, annotation_clip=False)
        ax.set_title(heading, fontsize=17)
        ax.set_xticks(range(len(models)), captions, rotation=24)
        ax.set_ylabel('% dos casos elegíveis')
        ax.set_ylim(0, 109)
        ax.grid(axis='y', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .11), ncol=2, fontsize=13, frameon=False)
    fig.suptitle('Argos-Action | Teste congelado e teste de generalização', fontsize=24, fontweight='bold', y=.92)
    note = ('Teste antigo da v3.1 e da v3 + ação alternativa: pós-hoc. — Sem medição.\n'
            'v3.1 + verificador: replay offline, passou nas três metas OOD.') if candidate else (
                'Teste antigo da v3 + ação alternativa: pós-hoc.')
    fig.text(.5, .045, f'IC 95% Wilson · {note}',
             ha='center', fontsize=13)
    fig.savefig(output / 'ood-vs-frozen.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    for point in dev['curve']:
        ax.scatter(point['unnecessary_escalation'], point['correct_escalation'], s=22, color='#647c90', alpha=.65)
    selected = dev['selected']
    ax.scatter(selected['unnecessary_escalation'], selected['correct_escalation'], color='#ba452d',
               s=120, label='Limiar escolhido')
    ax.axvline(dev['dev_cap_count'], color='#27384e', linestyle='--', label='Máximo no desenvolvimento')
    ax.set(xlabel='Escalações indevidas (de 72)', ylabel='Escalações corretas (de 18)',
           title='Argos v3.1 | Calibração no desenvolvimento')
    ax.legend(frameon=False)
    fig.savefig(output / 'calibration-dev.png', dpi=160)
    plt.close(fig)


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    historical, _ = frozen_predictions()
    write_report(args.output / 'target-analysis.json', inspect_targets(historical['runs']))
    if args.target_only:
        return
    verify_manifest()
    dev, ood, old = (read(args.input / f'{stage}.json') for stage in ('dev', 'ood', 'old'))
    for report, stage, expected in ((dev, 'dev', make_cases('dev')), (ood, 'ood', make_cases('test')),
                                    (old, 'old', old_cases('test'))):
        verify_report(report, stage, expected)
    assert dev['calibration'] == fit_threshold(dev['runs']['v3']['cases'])
    for report in (ood, old):
        assert report['development_sha256'] == digest(dev) and report['threshold'] == dev['calibration']['threshold']
        v3 = report['runs']['v3']['cases']
        calibrated = report['runs']['v3-calibrated']
        assert calibrated['cases'] == apply_threshold(v3, report['threshold'])
        assert report['comparisons']['v3_vs_calibrated'] == paired(v3, calibrated['cases'])
    original_colab = ood['recipe']['source_commit'] == '6a7b00f0bc679317fb9e91f04d81039a7f294c92'
    for baseline in ('v2', 'v2-evidence'):
        left, right = (ood['runs'][name]['cases'] for name in (baseline, 'v3'))
        # The initial Colab evaluator stored v3 first in comparisons against a baseline.
        expected = paired(right, left) if original_colab else paired(left, right)
        assert ood['comparisons'][f'v3_vs_{baseline}'] == expected
    replay = verifier_replay(ood['runs']['v3']['cases'])
    write_report(args.output / 'verifier-replay.json', replay)
    for stage, report in (('dev', dev), ('ood', ood), ('old', old)):
        write_report(args.output / f'{stage}.json', report)
    candidate = None
    if (args.input / 'selection.json').is_file():
        candidate = {'selection': read(args.input / 'selection.json'),
                     'old': read(args.input / 'candidate-old.json'),
                     'ood': read(args.input / 'candidate-ood.json'),
                     'replay': read(args.input / 'candidate-verifier-replay.json')}
    make_plots(ood, historical['runs'], dev['calibration'], old, args.output, candidate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, default=RESULTS)
    parser.add_argument('--target-only', action='store_true')
    args = parser.parse_args()
    if not args.input and not args.target_only:
        parser.error('Provide the verified Colab output directory')
    main(args)

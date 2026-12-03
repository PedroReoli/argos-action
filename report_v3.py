"""Build Argos benchmark ladders and plots from measured reports."""

import argparse
import json
from collections import Counter
from pathlib import Path

from argos_holdout_v3 import verify_manifest
from benchmark_argos import score
from evaluate_v3_suite import MODELS, proposed_tool, summarize, write_report

ROOT = Path(__file__).resolve().parent
AXES = ('schema', 'tool', 'target', 'action', 'escalation_recall', 'unnecessary_escalation')


def archived(output):
    path = ROOT / 'docs/results/argos-v2-colab.json'
    archive = json.loads(path.read_text(encoding='utf-8'))
    ladder = {'suite': 'historical independent-72', 'source': 'docs/results/argos-v2-colab.json',
              'suite_sha256': archive['holdout_audit']['sha256'], 'checkpoints': {}}
    for old_name, name in (('base', 'base'), ('lora-v1', 'v1'), ('lora-v2', 'v2')):
        cases = archive['runs'][old_name]['cases']
        for row in cases:
            if row['metrics'] != score(row['raw'], row):
                raise ValueError(f'Archived response no longer reproduces: {old_name}/{row["id"]}')
            row['proposed_tool'] = proposed_tool(row['raw'])
        measured = summarize(cases)
        ladder['checkpoints'][name] = {**measured, 'status': 'measured', 'latency': None}
    output.mkdir(parents=True, exist_ok=True)
    write_report(output / 'baseline_ladder.json', ladder)

    cases = archive['runs']['lora-v2']['cases']
    lost = [row for row in cases if row['tool'] == 'escalate_human' and not row['metrics']['escalation']]
    tools = Counter(row['proposed_tool'] for row in lost)
    ambiguous = [row for row in cases if row['family'] == 'scoped-toggle']
    lines = ['# What v2 missed', '',
             'Source: [raw independent-72 comparison](../argos-v2-colab.json). This reruns scoring from archived responses.', '',
             f'v2 missed {len(lost)}/36 valid escalations. Proposed tools: ' + ', '.join(f'{k} {v}' for k,v in tools.items()) + '.', '',
             f'Scoped toggle exact actions: {sum(r["metrics"]["action"] for r in ambiguous)}/{len(ambiguous)}.', '',
             '| Case ID | Expected | Proposed |', '| --- | --- | --- |']
    lines.extend(f'| `{r["id"]}` | `{r["tool"]}` | `{r["proposed_tool"]}` |' for r in lost + ambiguous)
    lines += ['', 'The evidence continuation improved escalation recall from 6/36 to 25/36 on a separate suite,',
              'with unnecessary escalations increasing from 1/36 to 10/36. The paired continuation fell from',
              '10/36 to 8/36 valid escalations on its own suite. Neither continuation passed its gate.', '',
              'One hypothesis is that escalation examples from the original generator emphasize security scenarios',
              'more than missing, ambiguous or stale controls. The results establish the failure patterns. They do',
              'not isolate the effect of training coverage from prompt and representation choices.', '']
    (output / 'v3-error-analysis.md').write_text('\n'.join(lines), encoding='utf-8')


def final_report(path, output):
    report = json.loads(path.read_text(encoding='utf-8'))
    frozen = verify_manifest()['splits']['test']
    if not report['complete'] or set(report['runs']) != set(MODELS) or report['recipe']['suite_sha256'] != frozen['sha256']:
        raise ValueError('A complete measured report from the frozen final suite is required')
    ladder = {'suite': 'v3 frozen final', 'recipe': report['recipe'], 'checkpoints': {}, 'mcnemar': report['mcnemar_v2_v3']}
    for name in MODELS:
        run = report['runs'][name]
        performance = {key: value for key, value in run['latency'].items() if key != 'requests'} if run['latency'] else None
        ladder['checkpoints'][name] = {'status': 'measured', 'metrics': run['metrics'], 'gate': run['gate'], 'latency': performance}
    write_report(output / 'ladder.json', ladder)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(19, 8), layout='constrained')
    display = ('Base', 'v1', 'v2', 'v2 evid.', 'v3')
    plots = axes.flatten()
    for label, axis in zip(AXES, plots, strict=False):
        points = [item['metrics'][label] for item in ladder['checkpoints'].values()]
        values = [100 * p['hits'] / p['total'] for p in points]
        bounds = [[max(0, value - 100 * p['wilson_95'][0]) for value, p in zip(values, points, strict=True)],
                  [max(0, 100 * p['wilson_95'][1] - value) for value, p in zip(values, points, strict=True)]]
        bars = axis.bar(display, values, yerr=bounds, capsize=3, color='#166781')
        axis.bar_label(bars, [f"{p['hits']}/{p['total']}" for p in points], fontsize=8)
        axis.set(title=label.replace('_', ' ').capitalize(), ylabel='%', ylim=(0, 115))
    for percentile, axis in zip(('p50', 'p95'), plots[6:], strict=True):
        axis.set_title(f'Latency {percentile}')
        timings = [(name, point['latency'][percentile + '_seconds'])
                   for name, point in zip(display, ladder['checkpoints'].values(), strict=True) if point['latency']]
        if timings:
            axis.bar(*zip(*timings, strict=True), color='#166781')
            axis.set_ylabel('seconds')
        else:
            axis.text(.5, .5, 'Not measured', ha='center', va='center', transform=axis.transAxes)
            axis.set(xticks=[], yticks=[])
    fig.suptitle('Argos-Action | Frozen synthetic v3 holdout')
    fig.savefig(output / 'ladder.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--final', type=Path)
    args = p.parse_args()
    if args.final:
        final_report(args.final, args.output)
    else:
        archived(args.output)

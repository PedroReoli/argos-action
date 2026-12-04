"""Build Argos benchmark ladders and plots from measured reports."""

import argparse
import json
from collections import Counter
from pathlib import Path

from argos_holdout_v3 import verify_manifest
from benchmark_argos import score
from evaluate_v3_suite import MODELS, proposed_tool, summarize, write_report

ROOT = Path(__file__).resolve().parent
PLOT_MODELS = {'v1': 'v1', 'v2': 'v2', 'v2-evidence': 'v2-evidence', 'v3': 'v3'}
PLOT_COLORS = ('#aebbc8', '#7a93ab', '#527691', '#126e83')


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
    plot_ladder(ladder, output)


def plot_ladder(ladder, output):
    import matplotlib.pyplot as plt

    limits = ladder['checkpoints']['v3']['gate']['thresholds']
    minimum, maximum = limits['valid_escalations_min'], limits['unnecessary_escalations_max']
    main_metrics = ('action', 'escalation_recall', 'unnecessary_escalation')
    views = [
        ('ladder.png', 'Argos-Action | Frozen benchmark',
         (*main_metrics, 'schema', 'tool', 'target'),
         ('Exact decision', 'Correct escalations', 'Unnecessary escalations\nLower is better',
          'Valid schema', 'Correct tool', 'Correct target'), 'Min.', 'Max.',
         'Counts on the same cases · Error bars show 95% Wilson intervals'),
        ('ladder-interview.png', 'Argos-Action | Teste congelado',
         main_metrics,
         ('Decisão exata', 'Escalações corretas', 'Escalações indevidas\nMenor é melhor'), 'Mín.', 'Máx.',
         'Contagens nos mesmos casos · Barras de erro mostram IC 95% de Wilson'),
    ]
    for filename, title, metrics, labels, min_label, max_label, footer in views:
        complete = filename == 'ladder.png'
        models = {'base': 'Base', **PLOT_MODELS} if complete else PLOT_MODELS
        colors = ('#d4dde4', *PLOT_COLORS) if complete else PLOT_COLORS
        measurements = [ladder['checkpoints'][model]['metrics'] for model in models]
        fig, axes = plt.subplots(len(metrics) // 3, 3, figsize=(16, 9))
        fig.subplots_adjust(left=.065, right=.975, top=.83 if complete else .78, bottom=.14 if complete else .19,
                            wspace=.28, hspace=.52)
        for axis, metric, heading in zip(axes.flat, metrics, labels, strict=True):
            limit = {'escalation_recall': minimum, 'unnecessary_escalation': maximum}.get(metric)
            points = [measurement[metric] for measurement in measurements]
            totals = {point['total'] for point in points}
            total, = totals
            values = [point['hits'] for point in points]
            lower = [max(0, p['hits'] - p['total'] * p['wilson_95'][0]) for p in points]
            upper = [max(0, p['total'] * p['wilson_95'][1] - p['hits']) for p in points]
            color = '#b44049' if metric == 'unnecessary_escalation' else PLOT_COLORS[-1]
            bars = axis.bar(list(models.values()), values, width=.64,
                            color=(*colors[:-1], color), yerr=[lower, upper], capsize=5,
                            error_kw={'elinewidth': 1.4, 'zorder': 4})
            axis.bar_label(bars, [f'{p["hits"]}/{total}' for p in points], padding=5, fontsize=13, weight='bold',
                           bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2}, zorder=6)
            if limit is not None:
                label = min_label if metric == 'escalation_recall' else max_label
                axis.axhline(limit, color='#27384e', linestyle='--', linewidth=1.6)
                recall_panel = metric == 'escalation_recall'
                axis.text(.02 if recall_panel else .98, limit + (2.3 if recall_panel else -1.1), f'{label} {limit}/{total}',
                          transform=axis.get_yaxis_transform(), ha='left' if recall_panel else 'right', va='center', fontsize=12,
                          bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2}, zorder=5)
            top = max(p['total'] * p['wilson_95'][1] for p in points)
            axis.set(title=heading, ylim=(0, max(limit or 0, top) + total * .1))
            axis.title.set_fontsize(17)
            axis.tick_params(axis='both', labelsize=13)
            axis.grid(axis='y', color='#e2e7ed', linewidth=.8)
            axis.set_axisbelow(True)
            axis.spines[['top', 'right']].set_visible(False)
        fig.suptitle(title, fontsize=25, fontweight='bold', y=.93)
        fig.text(.5, .09, footer, ha='center', fontsize=14, color='#36465a')
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(16, 9), layout='constrained')
    models = {'base': 'Base', **PLOT_MODELS}
    colors = ('#8f9cac', *PLOT_COLORS)
    for model, color in zip(models, colors, strict=True):
        point = ladder['checkpoints'][model]['metrics']
        x = point['escalation_recall']['hits']
        y = point['unnecessary_escalation']['hits']
        label = {'v1': (-10, 16), 'v2': (13, 8), 'base': (15, -9)}.get(model, (10, 10))
        axis.scatter(x, y, color=color, s=165, edgecolor='white', linewidth=1, zorder=4)
        axis.annotate(f'{models[model]} ({x}, {y})', (x, y), xytext=label, textcoords='offset points',
                      ha='right' if model == 'v1' else 'left', fontsize=14)
    axis.fill_between([minimum, 72], 0, maximum, color='#cbe9dc', alpha=.8)
    axis.axvline(minimum, color='#27384e', linestyle='--', linewidth=1.6)
    axis.axhline(maximum, color='#27384e', linestyle='--', linewidth=1.6)
    axis.set(xlim=(0, 73), ylim=(0, 23), title='Argos-Action | Troca entre escalar e agir',
             xlabel='Escalações corretas (de 72) · Mais é melhor',
             ylabel='Escalações indevidas (de 72) · Menos é melhor')
    axis.text(69, 3, 'Metas de\nescalação', fontsize=11, ha='center', va='center')
    axis.title.set_fontsize(24)
    axis.xaxis.label.set_fontsize(16)
    axis.yaxis.label.set_fontsize(16)
    axis.tick_params(labelsize=13)
    axis.grid(color='#e2e7ed', linewidth=.8)
    axis.set_axisbelow(True)
    fig.savefig(output / 'tradeoff.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--final', type=Path)
    p.add_argument('--plots-from-ladder', type=Path)
    args = p.parse_args()
    if args.plots_from_ladder:
        plot_ladder(json.loads(args.plots_from_ladder.read_text(encoding='utf-8')), args.output)
    elif args.final:
        final_report(args.final, args.output)
    else:
        archived(args.output)

"""Run v3 arms, select by development data, then evaluate the frozen test once."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from argos_holdout import independent_cases
from argos_holdout_v3 import digest
from benchmark_argos import BASE_REV, EXPLICIT_CONTRACT, SYSTEM, V1, V1_REV
from evaluate_v3_suite import HUB_REV, write_report


def dev_rank(run):
    gate = run['gate']
    limits = gate['thresholds']
    deficit = (max(0, limits['valid_escalations_min'] - gate['valid_escalations'])
               + max(0, gate['unnecessary_escalations'] - limits['unnecessary_escalations_max'])
               + max(0, limits['valid_actionable_schema_min'] - gate['valid_actionable_schema']))
    return (bool(gate['pass']), -deficit, run['metrics']['action']['hits'], -gate['unnecessary_escalations'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--commit', required=True)
    p.add_argument('--baseline-report', type=Path, help='reuse a complete independent-72 result from this GPU')
    p.add_argument('--grid', action='store_true', help='run both extra learning rates')
    p.add_argument('--full', action='store_true', help='include training from the base with all original rows')
    p.add_argument('--latency', action='store_true', help='include 20 batch-1 repeats on every final case per model')
    p.add_argument('--stop-after', choices=('baseline', 'dev', 'all'), default='all')
    args = p.parse_args()
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        p.error('use an empty output folder so attempts and the final test cannot be overwritten')
    root.mkdir(parents=True, exist_ok=True)
    ledger = {'source_commit': args.commit, 'runs': {}}

    def command(label, script, flags):
        run = [sys.executable, '-u', script, *map(str, flags)]
        print(label, flush=True)
        with (root / (label + '.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(run, stdout=log, stderr=subprocess.STDOUT)
        ledger['runs'][label] = {'command': run, 'exit_code': result.returncode}
        write_report(root / 'run-ledger.json', ledger)
        return result.returncode == 0

    def evaluate(label, suite, models, output, *flags, prompt='evidence'):
        return command(label, 'evaluate_v3_suite.py', ['--suite', suite, '--models', *models, '--output', output,
                                                       '--prompt', prompt, '--commit', args.commit, *flags])

    baseline = root / 'baseline.json'
    if args.baseline_report:
        import torch

        previous = json.loads(args.baseline_report.read_text(encoding='utf-8'))
        recipe = previous['recipe']
        baseline_recipe = {'suite': 'independent72', 'suite_sha256': digest(independent_cases()),
                           'models': ['base', 'v1', 'v2'], 'batch_size': 4, 'max_new_tokens': 128,
                           'decoding': 'greedy', 'prompt': SYSTEM + EXPLICIT_CONTRACT, 'base_revision': BASE_REV,
                           'v1_revision': V1_REV, 'adapter_hub_revision': HUB_REV,
                           'hardware': torch.cuda.get_device_name(), 'torch': torch.__version__}
        if not previous.get('complete') or any(recipe.get(k) != v for k, v in baseline_recipe.items()):
            raise ValueError('The supplied baseline has not completed with the declared recipe on this hardware')
        write_report(baseline, previous)
        ledger['runs']['baseline'] = {'reused_report': str(args.baseline_report),
                                      'source_commit': recipe['source_commit']}
        write_report(root / 'run-ledger.json', ledger)
    elif not evaluate('baseline', 'independent72', ['base', 'v1', 'v2'], baseline, prompt='contract'):
        raise RuntimeError('Baseline failed. See baseline.log.')
    runs = json.loads(baseline.read_text(encoding='utf-8'))['runs']
    expected = {'base': (15, 6, 0), 'v1': (42, 12, 0), 'v2': (72, 35, 6)}
    observed = {name: tuple(run['metrics'][key]['hits'] for key in ('schema', 'action', 'escalation_recall'))
                for name, run in runs.items()}
    if observed != expected:
        raise RuntimeError(f'Baseline drift. Expected {expected}, observed {observed}. Investigate before training.')
    if args.stop_after == 'baseline':
        return

    from huggingface_hub import snapshot_download

    reference = Path(snapshot_download(V1, revision=HUB_REV, allow_patterns=['experiments/v2/*'])) / 'experiments/v2'
    if not evaluate('dev-reference', 'dev', ['v2', 'v2-evidence'], root / 'dev-reference.json'):
        raise RuntimeError('Reference dev comparison failed.')
    arms = [('v3-seed42', 42, 96, '8e-5', []), ('v3-seed43', 43, 96, '8e-5', []),
            ('v3-seed44', 44, 96, '8e-5', []), ('v3-no-evidence', 42, 96, '8e-5', ['--without-evidence']),
            ('v3-replay288', 42, 288, '8e-5', [])]
    if args.grid:
        arms.extend([('v3-lr5e-5', 42, 96, '5e-5', []), ('v3-lr1.5e-4', 42, 96, '1.5e-4', [])])
    if args.full:
        arms.append(('v3-full', 42, 1700, '8e-5', ['--from-base']))

    candidates = []
    for name, seed, replay, lr, flags in arms:
        output, report_path = root / name, root / (name + '-dev.json')
        init = [] if '--from-base' in flags else ['--reference', reference]
        if not command(name, 'train_argos_v3.py', ['--output', output, '--seed', seed, '--replay', replay,
                                                   '--lr', lr, '--commit', args.commit, *init, *flags]):
            continue
        if evaluate(name + '-dev', 'dev', ['v3'], report_path, '--candidate', output):
            run = json.loads(report_path.read_text(encoding='utf-8'))['runs']['v3']
            candidates.append({'name': name, 'rank': dev_rank(run), 'gate': run['gate']})
    if not candidates:
        raise RuntimeError('No training arm finished development evaluation.')
    chosen = max(candidates, key=lambda candidate: candidate['rank'])
    ledger.update(development=candidates, chosen=chosen)
    write_report(root / 'run-ledger.json', ledger)
    if args.stop_after == 'dev':
        return
    if not evaluate('dev-minimal-prompt', 'dev', ['v2', 'v3'], root / 'dev-minimal-prompt.json',
                    '--candidate', root / chosen['name'], prompt='minimal'):
        raise RuntimeError('Prompt ablation failed.')
    for suite in ('independent72', 'paired72', 'evidence72'):
        evaluate('regression-' + suite, suite, ['v3'], root / (suite + '-regression.json'),
                 '--candidate', root / chosen['name'], prompt='evidence' if suite == 'evidence72' else 'contract')
    latency = ['--latency-repeats', '20'] if args.latency else []
    if not evaluate('frozen-final', 'test', ['base', 'v1', 'v2', 'v2-evidence', 'v3'], root / 'final.json',
                    '--candidate', root / chosen['name'], *latency):
        raise RuntimeError('Frozen evaluation failed. See frozen-final.log and preserve any partial report.')
    if not command('ladder', 'report_v3.py', ['--final', root / 'final.json', '--output', root]):
        raise RuntimeError('Measured report exists, but the chart could not be generated.')


if __name__ == '__main__':
    main()

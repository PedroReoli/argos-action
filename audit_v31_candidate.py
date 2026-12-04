"""Verify a v3.1 training export and separate public results from the adapter files."""

import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from argos_holdout_v3 import digest, make_cases as old_cases
from argos_holdout_v31 import make_cases
from benchmark_argos import verified_adapter
from evaluate_v31 import paired, select_candidate
from report_v31 import RESULTS, read, verify_report
from train_argos_v31 import PLAN, training_plan

SEEDS = (42, 43, 44)
REPORTS = ('candidate-dev.json', 'candidate-ood.json', 'candidate-old.json', 'selection.json')
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors', 'training_provenance.json')
SEED_FILES = tuple(f'seed{seed}/training_provenance.json' for seed in SEEDS)


def verify(archive_path, intake_dir, output):
    allowed = {*REPORTS, *SEED_FILES, *(f'selected-adapter/{name}' for name in ADAPTER_FILES)}
    intake_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        if len(archive.namelist()) != len(allowed) or set(archive.namelist()) != allowed or archive.testzip():
            raise ValueError('The training export is incomplete or has unexpected entries')
        for name in sorted(allowed):
            path = intake_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as stream, path.open('wb') as target:
                shutil.copyfileobj(stream, target)

    plan = training_plan()
    if plan != read(PLAN):
        raise ValueError('The locked training plan cannot be reproduced')
    provenance = {}
    dev = read(intake_dir / 'candidate-dev.json')
    for seed, name in zip(SEEDS, SEED_FILES, strict=True):
        state = read(intake_dir / name)
        if not state['complete'] or state['seed'] != seed or not state['optimizer_steps'] == state['expected_optimizer_steps']:
            raise ValueError(f'Incomplete training for seed {seed}')
        if any(state[k] != v for k, v in plan.items()):
            raise ValueError(f'Training recipe mismatch for seed {seed}')
        provenance[f'v31-seed{seed}'] = state
    verify_report(dev, 'dev', make_cases('dev'))
    if dev['recipe']['adapters'] != {name: p['adapter_sha256'] for name, p in provenance.items()}:
        raise ValueError('Development weights differ from training provenance')
    chosen = read(intake_dir / 'selection.json')
    if chosen != select_candidate(dev) or chosen != dev['selection']:
        raise ValueError('The exported winner does not match the dev-only ranking')
    winner = chosen['name']
    adapter = verified_adapter(intake_dir / 'selected-adapter')
    if adapter != provenance[winner]:
        raise ValueError('The selected weights do not match their training provenance')

    for stage, expected in (('ood', make_cases('test')), ('old', old_cases('test'))):
        run = read(intake_dir / f'candidate-{stage}.json')
        verify_report(run, stage, expected)
        reference = read(output / f'{stage}.json')
        recipe = run['recipe']
        if (set(run['runs']) != {winner} or recipe['adapters'] != {winner: chosen['adapter_sha256']}
                or recipe['development_sha256'] != digest(dev) or recipe['reference_sha256'] != digest(reference)):
            raise ValueError(f'{stage} evaluation could not be bound to the locked winner and baseline')
        if run['comparisons']['v3_vs_v31'] != paired(reference['runs']['v3']['cases'], run['runs'][winner]['cases']):
            raise ValueError(f'{stage} McNemar results differ from the raw predictions')
    for file in REPORTS:
        shutil.copyfile(intake_dir / file, output / file)
    (output / 'training-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    return winner


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--intake', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=RESULTS)
    args = parser.parse_args()
    print(verify(args.archive, args.intake, args.output))

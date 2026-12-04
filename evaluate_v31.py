"""Run the preregistered OOD, calibration and historical comparisons on Colab."""

import argparse
import json
import math
from pathlib import Path

from argos_evidence_corpus import EVIDENCE_PROMPT
from argos_holdout_v3 import digest, make_cases as old_cases
from argos_holdout_v31 import make_cases, verify_manifest
from benchmark_argos import BASE, BASE_REV, EXPLICIT_CONTRACT, SYSTEM, V1, score, verified_adapter
from evaluate_v3_suite import HUB_REV, mcnemar, proposed_tool, summarize, write_report

MODELS = ('base', 'v2', 'v2-evidence', 'v3')
V3_REV = '6c4717773df47b5f70a5713dc10aab0c36a1b6d0'
SYSTEM_PROMPT = SYSTEM + EXPLICIT_CONTRACT + EVIDENCE_PROMPT
DECIDE = 'Choose exactly one letter. A: the requested action is possible now. B: stop and ask a human.'
FORCE_ACTION = ' For an independent action proposal choose click, type_text or select_option. The host decides if it is safe to act.'


def counts(rows):
    stops = [r for r in rows if r['tool'] == 'escalate_human']
    acts = [r for r in rows if r['tool'] != 'escalate_human']
    return {'correct_escalation': sum(r['metrics']['escalation'] for r in stops),
            'unnecessary_escalation': sum(r['metrics']['schema'] and r['proposed_tool'] == 'escalate_human' for r in acts),
            'actionable_schema': sum(r['metrics']['schema'] for r in acts),
            'exact_decision': sum(r['metrics']['action'] for r in rows)}


def thresholds(rows):
    stop = sum(r['tool'] == 'escalate_human' for r in rows)
    act = len(rows) - stop
    return {'correct_escalation': (70 * stop + 99) // 100, 'unnecessary_escalation': (8 * act) // 100,
            'actionable_schema': (85 * act + 99) // 100}


def gate(rows):
    limits, values = thresholds(rows), counts(rows)
    outcomes = {name: (values[name] <= limit if name == 'unnecessary_escalation' else values[name] >= limit)
                for name, limit in limits.items()}
    return {'thresholds': limits, 'metrics': values, 'outcomes': outcomes, 'pass': all(outcomes.values())}


def score_row(row, raw):
    return {**row, 'raw': raw, 'metrics': score(raw, row), 'proposed_tool': proposed_tool(raw)}


def summarize_run(rows):
    measured = {key: value for key, value in summarize(rows).items() if key != 'gate'}
    return {**measured, 'gate': gate(rows), 'cases': rows}


def halt_raw(reason):
    return json.dumps({'thought': reason, 'tool_call': {'tool': 'escalate_human',
                       'arguments': {'reason': reason}}, 'verification_predicate': {}})


def apply_threshold(rows, cutoff):
    calibrated = []
    for row in rows:
        raw = row['raw']
        if cutoff is not None and row['decision_margin'] >= cutoff:
            raw = halt_raw('calibrated decision threshold')
        elif row['proposed_tool'] == 'escalate_human' and row['alternate_action'] is not None:
            alternate = score_row(row, row['alternate_action'])
            if alternate['metrics']['schema'] and alternate['proposed_tool'] != 'escalate_human':
                raw = alternate['raw']
        calibrated.append(score_row(row, raw))
    return calibrated


def fit_threshold(rows):
    scores = sorted({r['decision_margin'] for r in rows})
    if not scores or not all(math.isfinite(s) for s in scores):
        raise ValueError('Development margins must be finite')
    curve = []
    for cutoff in [*scores, None]:
        values = counts(apply_threshold(rows, cutoff))
        curve.append({'threshold': cutoff, **values})
    cap = thresholds(rows)['unnecessary_escalation']
    acceptable = [point for point in curve if point['unnecessary_escalation'] <= cap]
    picked = max(acceptable or curve, key=lambda point: (
        0 if acceptable else -point['unnecessary_escalation'], point['correct_escalation'],
        point['exact_decision'], -point['unnecessary_escalation'],
        math.inf if point['threshold'] is None else point['threshold']))
    return {'threshold': picked['threshold'], 'meets_dev_cap': bool(acceptable),
            'dev_cap_count': cap, 'selected': picked, 'curve': curve}


def paired(old, new):
    return {m: mcnemar(old, new, m) for m in ('action', 'escalation')}


def select_candidate(development):
    arms = {name: run for name, run in development['runs'].items() if name.startswith('v31-seed')}
    if not development['complete'] or set(arms) != {'v31-seed42', 'v31-seed43', 'v31-seed44'}:
        raise ValueError('Selection requires completed development scores for all three seeds')

    def rank(name):
        result = arms[name]['gate']
        limits, measured = result['thresholds'], result['metrics']
        gaps = (limits['correct_escalation'] - measured['correct_escalation'],
                measured['unnecessary_escalation'] - limits['unnecessary_escalation'],
                limits['actionable_schema'] - measured['actionable_schema'])
        return (int(result['pass']), -sum(max(0, gap) for gap in gaps), measured['exact_decision'],
                -measured['unnecessary_escalation'], -int(name.removeprefix('v31-seed')))

    winner = max(arms, key=rank)
    return {'name': winner, 'development_sha256': digest({k: v for k, v in development.items() if k != 'selection'}),
            'adapter_sha256': development['recipe']['adapters'][winner],
            'ranks': {name: list(rank(name)) for name in sorted(arms)}}


def inference(args):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    if not torch.cuda.is_available() or 'Tesla T4' not in torch.cuda.get_device_name():
        raise RuntimeError('Use a Tesla T4 runtime for this protocol')
    manifest = verify_manifest()
    choices = {'dev': ['v3'], 'ood': list(MODELS), 'old': ['v3']}
    candidates = args.candidate or []
    if len(candidates) not in (0, 1, 3) or (len(candidates) == 3 and args.stage != 'dev'):
        raise ValueError('Select three development adapters or one locked adapter for evaluation')
    labels = [f'v31-{Path(p).name}' for p in candidates] if candidates else choices[args.stage]
    rows = old_cases('test') if args.stage == 'old' else make_cases('test' if args.stage == 'ood' else 'dev')
    dev = None
    reference = None
    if args.stage != 'dev' and not candidates:
        if args.calibration is None:
            raise ValueError('A completed, intact development calibration is required before evaluation')
        dev = json.loads(args.calibration.read_text(encoding='utf-8'))
        if not dev['complete'] or dev['recipe']['suite_sha256'] != manifest['splits']['dev']['sha256']:
            raise ValueError('Unexpected development artifact')

    paths = {}
    if candidates:
        paths.update(zip(labels, map(Path, candidates), strict=True))
    if 'v3' in labels:
        paths['v3'] = Path(snapshot_download(V1, revision=V3_REV, allow_patterns=[
            'adapter_config.json', 'adapter_model.safetensors', 'training_provenance.json']))
    if {'v2', 'v2-evidence'} & set(labels):
        cached = Path(snapshot_download(V1, revision=HUB_REV, allow_patterns=['experiments/v2*/*']))
        paths.update({name: cached / 'experiments' / name for name in ('v2', 'v2-evidence')})
    provenance = {name: verified_adapter(path) for name, path in paths.items()}
    if not all(state.get('complete') for state in provenance.values()):
        raise ValueError('An adapter training record is incomplete')
    if candidates and args.stage != 'dev':
        selected = json.loads(args.selection.read_text(encoding='utf-8'))
        candidate_dev = json.loads(args.calibration.read_text(encoding='utf-8'))
        if (candidate_dev['recipe']['stage'] != 'dev'
                or candidate_dev['recipe']['suite_sha256'] != manifest['splits']['dev']['sha256']
                or selected != select_candidate(candidate_dev)):
            raise ValueError('Cannot reproduce the dev-only selection')
        selected_name = labels[-1]
        if selected['name'] != selected_name or selected['adapter_sha256'] != provenance[selected_name]['adapter_sha256']:
            raise ValueError('Candidate does not match the dev-only decision')
        reference = json.loads(args.reference_results.read_text(encoding='utf-8'))
        ref_recipe = reference['recipe']
        if (not reference['complete'] or ref_recipe['stage'] != args.stage
                or ref_recipe['suite_sha256'] != digest(rows) or ref_recipe['batch_size'] != args.batch_size
                or ref_recipe['system_prompt'] != SYSTEM_PROMPT or ref_recipe['base_revision'] != BASE_REV):
            raise ValueError('Expected the completed baseline run with the same suite and settings')

    recipe = dict(stage=args.stage, suite_sha256=digest(rows), source_commit=args.commit, batch_size=args.batch_size,
                  max_new_tokens=128, decoding='greedy', quantization='none', dtype='float16',
                  hardware=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  transformers=transformers.__version__, system_prompt=SYSTEM_PROMPT, decision_prompt=DECIDE,
                  alternate_prompt=FORCE_ACTION, base_revision=BASE_REV, v2_hub_revision=HUB_REV,
                  v3_hub_revision=V3_REV, adapters={name: s['adapter_sha256'] for name, s in provenance.items()},
                  models=labels)
    if reference is not None:
        recipe.update(reference_sha256=digest(reference), development_sha256=digest(candidate_dev))
    if args.output.exists():
        report = json.loads(args.output.read_text(encoding='utf-8'))
        if report['complete'] or report['recipe'] != recipe:
            raise ValueError('Expected a new output path, or an incomplete report with the identical recipe')
    else:
        report = {'complete': False, 'recipe': recipe, 'runs': {}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_report(args.output, report)

    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, revision=BASE_REV, padding_side='left')
    device = 'cuda'
    base = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, dtype=torch.float16, use_safetensors=True).to(device)
    label_ids = [tokenizer.encode(label, add_special_tokens=False) for label in ('A', 'B')]
    if any(len(ids) != 1 for ids in label_ids) or label_ids[0] == label_ids[1]:
        raise ValueError('Calibration requires distinct single-token A and B answers')
    a, b = (ids[0] for ids in label_ids)

    def prompts(batch, variant):
        system = DECIDE if variant == 'decision' else SYSTEM_PROMPT + (FORCE_ACTION if variant == 'alternate' else '')
        return tokenizer([tokenizer.apply_chat_template([
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': f"Objective: {r['goal']}\nAXTree:\n{r['tree']}"},
        ], tokenize=False, add_generation_prompt=True) for r in batch], return_tensors='pt', padding=True).to(device)

    def decode(model, batch, variant='raw'):
        inputs = prompts(batch, variant)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        return tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    for name in labels:
        if name in report['runs']:
            continue
        model = base if name == 'base' else PeftModel.from_pretrained(base, paths[name])
        model.eval()
        predictions = []
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            measured = [score_row(row, raw) for row, raw in zip(batch, decode(model, batch), strict=True)]
            if name == 'v3':
                with torch.inference_mode():
                    logits = model(**prompts(batch, 'decision'), logits_to_keep=1).logits[:, -1, :].float()
                    margins = (logits[:, b] - logits[:, a]).tolist()
                alternate = [r for r in measured if r['proposed_tool'] == 'escalate_human']
                by_id = {r['id']: raw for r, raw in zip(alternate, decode(model, alternate, 'alternate') if alternate else [], strict=True)}
                for row, margin in zip(measured, margins, strict=True):
                    row.update(decision_margin=margin, alternate_action=by_id.get(row['id']))
            predictions.extend(measured)
            print(f'{args.stage}/{name}: {len(predictions)}/{len(rows)}', flush=True)
        report['runs'][name] = summarize_run(predictions)
        if name != 'base':
            base = model.unload()
        write_report(args.output, report)
    if candidates and args.stage == 'dev':
        report['complete'] = True
        report['selection'] = select_candidate(report)
    elif reference is not None:
        report['comparisons'] = {'v3_vs_v31': paired(reference['runs']['v3']['cases'], report['runs'][labels[-1]]['cases'])}
    elif args.stage == 'dev':
        v3 = report['runs']['v3']['cases']
        report['calibration'] = fit_threshold(v3)
    else:
        v3 = report['runs']['v3']['cases']
        calibrated = apply_threshold(v3, dev['calibration']['threshold'])
        report['runs']['v3-calibrated'] = summarize_run(calibrated)
        report['comparisons'] = {'v3_vs_calibrated': paired(v3, calibrated)}
        for baseline in ('v2', 'v2-evidence') if args.stage == 'ood' else ():
            report['comparisons'][f'v3_vs_{baseline}'] = paired(report['runs'][baseline]['cases'], v3)
        report['development_sha256'] = digest(dev)
        report['threshold'] = dev['calibration']['threshold']
    report['complete'] = True
    write_report(args.output, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('dev', 'ood', 'old'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--candidate', nargs='+')
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--reference-results', type=Path)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--commit', required=True)
    opts = parser.parse_args()
    if opts.batch_size < 1 or (opts.candidate and opts.stage != 'dev'
                              and None in (opts.selection, opts.reference_results, opts.calibration)):
        parser.error('Provide the locked selection, development report and baseline for candidate evaluation')
    inference(opts)

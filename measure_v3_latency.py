"""Measure generation-only latency for three frozen checkpoints on a Tesla T4."""

import argparse
import random
import time
from pathlib import Path

from argos_evidence_corpus import EVIDENCE_PROMPT
from argos_holdout_v3 import digest, make_cases, verify_manifest
from audit_v3_results import RESULTS, read_json
from benchmark_argos import BASE, BASE_REV, EXPLICIT_CONTRACT, SYSTEM, V1, verified_adapter
from evaluate_v3_suite import HUB_REV, latency_summary, percentile, write_report

MODELS = ('base', 'v2', 'v3')
SAMPLE_SEED = 20261204


def sample_cases():
    cases = make_cases('test')
    rng = random.Random(SAMPLE_SEED)
    selected = set()
    for should_stop in (False, True):
        candidates = [r['id'] for r in cases if (r['tool'] == 'escalate_human') == should_stop]
        selected.update(rng.sample(candidates, 25))
    return [r for r in cases if r['id'] in selected]


def main():
    import bitsandbytes
    import peft
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new destination to preserve the existing measurement')
    if not torch.cuda.is_available() or 'Tesla T4' not in torch.cuda.get_device_name():
        parser.error('this benchmark requires an NVIDIA Tesla T4')

    frozen = verify_manifest()['splits']['test']
    final = read_json(RESULTS / 'final.json')['recipe']
    system = SYSTEM + EXPLICIT_CONTRACT + EVIDENCE_PROMPT
    if (final['prompt'] != system or final['suite_sha256'] != frozen['sha256']
            or final['base_revision'] != BASE_REV or final['adapter_hub_revision'] != HUB_REV):
        raise ValueError('The latency recipe must match the frozen model comparison')
    snapshot = snapshot_download(V1, revision=HUB_REV, allow_patterns=['experiments/v2/*'])
    paths = {'v2': Path(snapshot) / 'experiments/v2', 'v3': args.candidate}
    hashes = {name: verified_adapter(path)['adapter_sha256'] for name, path in paths.items()}
    if any(hashes[name] != final['adapters'][name]['adapter_sha256'] for name in paths):
        raise ValueError('Unexpected adapter weights')

    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, revision=BASE_REV, padding_side='left')
    base = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, use_safetensors=True, dtype=torch.float16,
        quantization_config=transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=False,
        ), device_map={'': 0},
    )
    rows = sample_cases()
    batch_inputs = [
        tokenizer(tokenizer.apply_chat_template(
            [{'role': 'system', 'content': system},
             {'role': 'user', 'content': f"Objective: {row['goal']}\nAXTree:\n{row['tree']}"}],
            tokenize=False, add_generation_prompt=True), return_tensors='pt').to('cuda')
        for row in rows
    ]
    properties = torch.cuda.get_device_properties(0)
    recipe = {
        'source_commit': args.source_commit, 'hardware': properties.name, 'gpu_memory_bytes': properties.total_memory,
        'torch': str(torch.__version__), 'transformers': transformers.__version__, 'peft': peft.__version__,
        'cuda': torch.version.cuda, 'bitsandbytes': bitsandbytes.__version__,
        'base_model': BASE, 'base_revision': BASE_REV, 'adapter_hub_revision': HUB_REV,
        'adapter_sha256': hashes, 'holdout_sha256': frozen['sha256'], 'sample_sha256': digest(rows),
        'sample_seed': SAMPLE_SEED, 'sample_case_ids': [r['id'] for r in rows], 'models': MODELS,
        'sample_design': '25 actionable and 25 escalation cases sampled without replacement, in frozen order',
        'prompt': system, 'batch_size': 1, 'max_new_tokens': final['max_new_tokens'], 'decoding': final['decoding'],
        'quantization': {'weights': 'NF4', 'compute_dtype': 'float16', 'double_quantization': False},
        'warmup_requests_per_model': 3,
        'requests_per_case_per_model': 1, 'timing': 'wall clock around generate with CUDA synchronization',
        'excluded_from_timing': ['model loading', 'tokenization', 'host-to-device inputs', 'decoding to text', 'dispatch'],
        'first_token_timing': 'first generated token appended; one explicit CUDA synchronization at that boundary',
        'percentile_method': 'nearest rank', 'token_count': 'generated sequence length including EOS if generated',
    }
    report = {'recipe': recipe, 'complete': False, 'runs': {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.output, report)

    class FirstTokenTimer(transformers.StoppingCriteria):
        seconds = None

        def __call__(self, input_ids, scores, **kwargs):
            if self.seconds is None:
                torch.cuda.synchronize()
                self.seconds = time.perf_counter() - self.start
            return False

    def generate(model, inputs):
        first = FirstTokenTimer()
        torch.cuda.synchronize()
        first.start = time.perf_counter()
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=final['max_new_tokens'],
                                    stopping_criteria=transformers.StoppingCriteriaList([first]))
        torch.cuda.synchronize()
        return time.perf_counter() - first.start, tokens.shape[1] - inputs.input_ids.shape[1], first.seconds

    for name in MODELS:
        model = base if name == 'base' else peft.PeftModel.from_pretrained(base, paths[name])
        model.eval()
        adapter_dtypes = sorted({str(p.dtype) for key, p in model.named_parameters() if 'lora_' in key})
        for inputs in batch_inputs[:3]:
            generate(model, inputs)
        requests = []
        for row, inputs in zip(rows, batch_inputs, strict=True):
            seconds, tokens, first_token = generate(model, inputs)
            requests.append({'id': row['id'], 'seconds': seconds, 'tokens': tokens,
                             'prompt_tokens': inputs.input_ids.shape[1], 'first_token_seconds': first_token})
            if len(requests) % 10 == 0:
                print(f'{name} {len(requests)}/{len(rows)}', flush=True)
        ttft = [r['first_token_seconds'] for r in requests]
        report['runs'][name] = {**latency_summary(requests), 'adapter_dtypes': adapter_dtypes,
                                'p50_first_token_seconds': percentile(ttft, .50),
                                'p95_first_token_seconds': percentile(ttft, .95),
                                'total_generated_tokens': sum(r['tokens'] for r in requests)}
        if name != 'base':
            base = model.unload()
        write_report(args.output, report)
    report['complete'] = True
    write_report(args.output, report)


if __name__ == '__main__':
    main()

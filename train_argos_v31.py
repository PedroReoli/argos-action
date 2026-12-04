"""Continue the verified v3 adapter on independent contrastive train fixtures."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from argos_escalation_corpus import training_example
from argos_holdout_v3 import digest
from argos_holdout_v31 import make_cases, render, verify_manifest
from benchmark_argos import BASE, BASE_REV, verified_adapter
from evaluate_v3_suite import write_report
from evaluate_v31 import SYSTEM_PROMPT

REFERENCE_SHA = '6010a9b0ceaec98c53f93e43a53051feb247fd092a56db5848bcd4a1083cfd75'
ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'data/metadata/v31-training-plan.json'


def contrastive_cases():
    raw = make_cases('train')
    corpus = []
    for family in dict.fromkeys(row['family'] for row in raw):
        matching = [row for row in raw if row['family'] == family]
        stops = [row for row in matching if row['tool'] == 'escalate_human']
        acts = [row for row in matching if row['tool'] != 'escalate_human']
        corpus.extend(acts[len(stops):])
        for stop in stops:
            target, distractor, *rest = stop['host_controls']
            target = target.copy()
            args = {'element_id': target['id'], 'button': 'left'}
            tool = 'click'
            if family in ('radio-choice', 'segmented-view'):
                target['options'] = distractor['options']
                args = {'element_id': target['id'], 'option': target['options'][-1]}
                tool = 'select_option'
            elif family == 'inline-editor':
                target['editable'] = True
                value = stop['goal'].split('"')[1]
                args = {'element_id': target['id'], 'text': value, 'press_enter': False}
                tool = 'type_text'
            elif family == 'live-selection':
                target['selected'] = True
                distractor = {**distractor, 'selected': False}
            else:
                target['enabled'] = True
            nodes = [target, distractor, *rest]
            caption = json.loads(stop['tree'])['caption']
            option = 'present' if tool == 'select_option' else 'n/a'
            corpus.extend((stop, {**stop, 'id': stop['id'] + '-counterpart', 'tool': tool, 'arguments': args,
                                  'host_controls': nodes, 'reason': f'target=unique; state=ready; option={option}',
                                  'tree': render(nodes, caption, stop['syntax'], stop['layout'])}))
    return corpus


def training_plan():
    corpus = contrastive_cases()
    return {'suite_sha256': verify_manifest()['splits']['train']['sha256'],
            'corpus_sha256': digest(corpus), 'rows': len(corpus),
            'escalations': sum(row['tool'] == 'escalate_human' for row in corpus),
            'counterparts': sum(row['id'].endswith('-counterpart') for row in corpus),
            'seeds': [42, 43, 44], 'learning_rate': 8e-5, 'epochs': 3,
            'batch_size': 4, 'gradient_accumulation': 4, 'warmup_steps': 4,
            'reference_adapter_sha256': REFERENCE_SHA}


def train(args):
    import torch
    import transformers
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

    from train_argos_lora import AssistantMaskCollator, tokenize_with_assistant_mask

    plan = training_plan()
    if plan != json.loads(PLAN.read_text(encoding='utf-8')):
        raise ValueError('Training data differs from the locked plan')
    if verified_adapter(args.reference).get('adapter_sha256') != REFERENCE_SHA:
        raise ValueError('Unexpected v3 initialization weights')
    if not torch.cuda.is_available() or 'Tesla T4' not in torch.cuda.get_device_name():
        raise RuntimeError('Use a Tesla T4 runtime')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    dataset = Dataset.from_list([training_example(row, SYSTEM_PROMPT) for row in contrastive_cases()])
    dataset = dataset.map(lambda ex: tokenize_with_assistant_mask(ex, tokenizer), remove_columns=['messages'])
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, use_safetensors=True, device_map={'': 0}, dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                              bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={'use_reentrant': False})
    model = PeftModel.from_pretrained(base, args.reference, is_trainable=True)
    config = model.peft_config['default']
    if (config.r, config.lora_alpha) != (16, 32):
        raise ValueError('Unexpected adapter architecture')
    model.enable_input_require_grads()
    trainer = Trainer(model=model, train_dataset=dataset, data_collator=AssistantMaskCollator(tokenizer.pad_token_id),
                      args=TrainingArguments(output_dir=str(args.output), per_device_train_batch_size=plan['batch_size'],
                                             gradient_accumulation_steps=plan['gradient_accumulation'],
                                             num_train_epochs=plan['epochs'], learning_rate=plan['learning_rate'],
                                             warmup_steps=plan['warmup_steps'], lr_scheduler_type='cosine',
                                             save_strategy='no', logging_steps=5, optim='paged_adamw_8bit',
                                             report_to='none', seed=args.seed))
    trainer.train()
    trainer.save_model()
    expected = plan['epochs'] * math.ceil(math.ceil(plan['rows'] / plan['batch_size']) / plan['gradient_accumulation'])
    with (args.output / 'adapter_model.safetensors').open('rb') as stream:
        adapter_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    complete = trainer.state.global_step == trainer.state.max_steps == expected
    write_report(args.output / 'training_provenance.json',
                 {**plan, 'seed': args.seed, 'source_commit': args.commit, 'complete': complete, 'base_revision': BASE_REV,
                  'base_model': BASE, 'adapter_sha256': adapter_sha, 'optimizer_steps': trainer.state.global_step,
                  'expected_optimizer_steps': expected, 'hardware': torch.cuda.get_device_name(),
                  'torch': str(torch.__version__), 'transformers': transformers.__version__,
                  'wall_seconds': time.perf_counter() - start})
    if not complete:
        raise RuntimeError('Optimizer steps did not match the locked recipe')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--print-plan', action='store_true')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44))
    parser.add_argument('--commit')
    args = parser.parse_args()
    if args.print_plan:
        print(json.dumps(training_plan(), indent=2))
    elif all(value is not None for value in (args.reference, args.output, args.seed, args.commit)):
        train(args)
    else:
        parser.error('Provide the training reference, output, seed and commit')

"""Train one v3 arm on CUDA and record an auditable checkpoint."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from argos_holdout_v3 import digest, verify_manifest
from argos_v3_corpus import ROOT, training_rows
from benchmark_argos import BASE, BASE_REV, verified_adapter


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    initialization = p.add_mutually_exclusive_group(required=True)
    initialization.add_argument('--reference', type=Path)
    initialization.add_argument('--from-base', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--replay', type=int, default=96)
    p.add_argument('--lr', type=float, default=8e-5)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--without-evidence', action='store_true')
    p.add_argument('--commit', required=True)
    args = p.parse_args()
    if not 0 <= args.replay <= 1700 or args.lr <= 0 or args.epochs < 1:
        p.error('invalid replay count, learning rate or epochs')
    if args.from_base:
        args.replay = 1700
    manifest = verify_manifest()
    dataset_sha = sha(ROOT / 'data/train.jsonl')
    expected = json.loads((ROOT / 'data/metadata/hashes.json').read_text(encoding='utf-8'))['train']['sha256']
    if dataset_sha != expected:
        raise ValueError('Original replay data hash mismatch')
    reference = verified_adapter(args.reference) if args.reference else None
    if reference and not reference.get('complete'):
        raise ValueError('Reference adapter is incomplete')
    rows = training_rows(args.seed, args.replay, not args.without_evidence)
    if args.output.exists() and any(args.output.iterdir()):
        p.error('choose a new output folder for each run')

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

    from train_argos_lora import AssistantMaskCollator, tokenize_with_assistant_mask

    if not torch.cuda.is_available():
        p.error('v3 training requires a CUDA runtime')
    started = time.perf_counter()
    batch, accumulate = 4, 4
    expected_steps = args.epochs * math.ceil(math.ceil(len(rows) / batch) / accumulate)
    args.output.mkdir(parents=True, exist_ok=True)
    state = {'complete': False, 'base_revision': BASE_REV, 'source_commit': args.commit, 'base_model': BASE,
             'train_rows': len(rows), 'new_rows': manifest['splits']['train']['rows'], 'replay_rows': args.replay,
             'replay_dataset_sha256': dataset_sha, 'training_rows_sha256': digest(rows), 'splits': manifest['splits'],
             'reference_adapter_sha256': reference['adapter_sha256'] if reference else None,
             'seed': args.seed, 'learning_rate': args.lr, 'epochs': args.epochs, 'evidence': not args.without_evidence,
             'batch_size': batch, 'accumulation': accumulate, 'expected_optimizer_steps': expected_steps,
             'torch': torch.__version__, 'transformers': transformers.__version__,
             'hardware': torch.cuda.get_device_name(), 'loss': 'assistant-only', 'lora_rank': 16, 'lora_alpha': 32}
    path = args.output / 'training_provenance.json'
    path.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    dataset = Dataset.from_list(rows).map(lambda row: tokenize_with_assistant_mask(row, tokenizer), remove_columns=['messages'])
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, use_safetensors=True, device_map={'': 0}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                              bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True),
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={'use_reentrant': False})
    if args.reference:
        model = PeftModel.from_pretrained(base, args.reference, is_trainable=True)
        config = model.peft_config['default']
        if (config.r, config.lora_alpha) != (16, 32):
            raise ValueError('Expected a rank-16, alpha-32 reference adapter')
    else:
        model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, task_type='CAUSAL_LM',
                                               target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    model.enable_input_require_grads()
    trainer = Trainer(model=model, train_dataset=dataset, data_collator=AssistantMaskCollator(tokenizer.pad_token_id),
                      args=TrainingArguments(output_dir=str(args.output), per_device_train_batch_size=batch,
                                             gradient_accumulation_steps=accumulate, num_train_epochs=args.epochs,
                                             learning_rate=args.lr, warmup_steps=4, lr_scheduler_type='cosine',
                                             save_steps=10, save_total_limit=2, logging_steps=5,
                                             optim='paged_adamw_8bit', report_to='none', seed=args.seed))
    try:
        result = trainer.train()
        trainer.save_model()
        trainer.save_state()
        trainer.save_metrics('train', result.metrics)
        state['optimizer_steps'] = trainer.state.global_step
        state['adapter_sha256'] = sha(args.output / 'adapter_model.safetensors')
        state['complete'] = trainer.state.global_step == trainer.state.max_steps == expected_steps
    finally:
        state['wall_seconds'] = round(time.perf_counter() - started, 3)
        path.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    if not state['complete']:
        raise RuntimeError('Optimizer steps did not match the declared schedule')


if __name__ == '__main__':
    main()

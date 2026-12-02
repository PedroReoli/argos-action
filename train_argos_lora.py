"""
Argos-Action-1.5B v2.0: LoRA Fine-Tuning Pipeline with Assistant-Only Loss Masking & Holdout Evaluation
Base Model: Qwen/Qwen2.5-1.5B-Instruct
Dataset: pedroreoli/argos-computer-use-mcp (v2.0: 1,700 Train / 300 Disjoint Held-Out Test, all 6 tools)
Target Model: pedroreoli/argos-action-1.5b
Author: Pedro Lucas Reis (@pedroreoli)
License: Apache-2.0

Key v2.0 Engineering & Methodological Improvements:
1. Assistant-Only Loss Masking (Completion-Only Cross-Entropy):
   - Tokens belonging to the system prompt and user input (AXTree + Objective + History) are masked
     with label = -100 up to '<|im_start|>assistant\\n'.
   - Loss and token metrics reflect ONLY the assistant's JSON action decision, preventing prompt
     tokens from artificially inflating token accuracy.
2. Hardware & Dataset Cryptographic Provenance:
   - Records device, checkpoint revision, dataset hashes and adapter hash alongside Trainer state.
3. Precision Stability on NVIDIA T4 (Turing sm_75):
   - 4-bit NF4 base quantization (float16 compute) + float32 trainable LoRA weights with
     fp16=False, bf16=False to avoid PyTorch GradScaler BFloat16 unscale errors.
4. Evaluation Separation:
   - Saves the adapter locally. Use `benchmark_argos.py --independent` to compare it on the
     separate holdout before publication.
"""

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback, TrainingArguments, set_seed
from benchmark_argos import BASE_REV

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_ID = "pedroreoli/argos-computer-use-mcp"
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = "./argos-action-1.5b-lora-v2"
MAX_SEQ_LENGTH = 1536
def tokenize_with_assistant_mask(example: Dict[str, Any], tokenizer: AutoTokenizer) -> Dict[str, Any]:
    """
    Tokenizes a ChatML conversation and masks all prompt tokens (system + user + assistant header)
    with -100 in 'labels' so cross-entropy loss is computed strictly on the assistant JSON output.
    """
    messages = example["messages"]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_messages = messages[:-1]
    prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)

    full_ids = tokenizer(
        full_text,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        add_special_tokens=False,
    )["input_ids"]
    prompt_ids = tokenizer(
        prompt_text,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        add_special_tokens=False,
    )["input_ids"]

    prompt_len = len(prompt_ids)
    if prompt_len >= len(full_ids) or full_ids[:prompt_len] != prompt_ids:
        raise ValueError("The assistant response is missing or its token boundary changed")
    labels = [-100] * prompt_len + full_ids[prompt_len:]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


@dataclass
class AssistantMaskCollator:
    """Pads input_ids, attention_mask, and labels (with -100) dynamically per batch."""

    pad_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class TimeBudget(TrainerCallback):
    def __init__(self, minutes):
        self.deadline = time.monotonic() + 60 * minutes

    def on_step_end(self, args, state, control, **kwargs):
        if time.monotonic() >= self.deadline:
            control.should_training_stop = True
            control.should_save = True
        return control


def main():
    parser = argparse.ArgumentParser(description="Train a local v2 LoRA candidate")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", default=OUTPUT_DIR)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-minutes", type=float, help="stop after an optimizer step; CPU defaults to 15 minutes")
    parser.add_argument("--max-steps", type=int, default=-1, help="positive values are smoke runs")
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--resume", help="resume from a Trainer checkpoint in the same output directory")
    options = parser.parse_args()
    if options.threads < 1 or options.grad_accum < 1 or options.max_steps == 0 or options.max_steps < -1:
        parser.error("invalid training limits")
    if options.max_minutes is not None and options.max_minutes <= 0:
        parser.error("time budget must be positive")
    output = Path(options.output)
    if output.exists() and any(output.iterdir()) and not options.resume:
        parser.error("choose a new output directory or pass --resume")
    use_cpu = options.device == "cpu"
    minutes = options.max_minutes if options.max_minutes is not None else (15 if use_cpu else None)
    if use_cpu:
        import psutil

        process = psutil.Process()
        if os.name == "nt":
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            process.cpu_affinity(process.cpu_affinity()[:options.threads])
        torch.set_num_threads(options.threads)
        torch.set_num_interop_threads(1)
    elif not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    set_seed(42)

    hashes = json.loads((DATA_DIR / "metadata" / "hashes.json").read_text(encoding="utf-8"))
    for split in ("train", "test"):
        actual_sha = hashlib.sha256((DATA_DIR / f"{split}.jsonl").read_bytes()).hexdigest()
        expected_sha = hashes[split]["sha256"]
        if actual_sha != expected_sha:
            raise RuntimeError(f"Dataset integrity check failed for {split}.jsonl")

    run_config = {
        "base_revision": BASE_REV,
        "dataset_sha256": hashes["train"]["sha256"],
        "device": options.device,
        "gradient_accumulation_steps": options.grad_accum if use_cpu else 4,
        "max_steps": options.max_steps,
        "seed": 42,
    }
    config_path = output / "run_config.json"
    if options.resume:
        checkpoint = Path(options.resume).resolve()
        if checkpoint.parent != output.resolve() or not checkpoint.name.startswith("checkpoint-"):
            parser.error("--resume must name a checkpoint within --output")
        if not (checkpoint / "trainer_state.json").is_file() or not config_path.is_file():
            parser.error("resume requires Trainer state and the original run_config.json")
        if json.loads(config_path.read_text(encoding="utf-8")) != run_config:
            parser.error("resume must use the original dataset, device and optimization settings")
    else:
        output.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    print(f"[ARGOS v2.0] Loading checkout-pinned dataset from {DATA_DIR}...")
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(DATA_DIR / "train.jsonl"),
            "test": str(DATA_DIR / "test.jsonl"),
        },
    )

    print(f"[ARGOS v2.0] Loading tokenizer: {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REV)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[ARGOS v2.0] Tokenizing with Assistant-Only Loss Masking (labels=-100 on prompt)...")
    tokenized_train = dataset["train"].map(
        lambda ex: tokenize_with_assistant_mask(ex, tokenizer),
        remove_columns=dataset["train"].column_names,
    )
    model_args = {"revision": BASE_REV, "use_safetensors": True}
    if use_cpu:
        model_args["torch_dtype"] = torch.float32
    else:
        model_args.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
            ),
            torch_dtype=torch.float16,
            device_map={"": 0},
        )
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **model_args)
    if not use_cpu:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, peft_config)

    # Ensure trainable parameters are float32 for Turing T4 stability
    for param in model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32)

    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=1 if use_cpu else 4,
        gradient_accumulation_steps=options.grad_accum if use_cpu else 4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        num_train_epochs=3,
        logging_steps=10,
        save_strategy="steps",
        save_steps=10,
        save_total_limit=2,
        eval_strategy="no",
        max_steps=options.max_steps,
        fp16=False,
        bf16=False,
        optim="adamw_torch" if use_cpu else "paged_adamw_8bit",
        report_to="none",
        use_cpu=use_cpu,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        data_collator=AssistantMaskCollator(pad_token_id=tokenizer.pad_token_id),
        callbacks=[TimeBudget(minutes)] if minutes else [],
    )

    hardware = (os.environ.get("PROCESSOR_IDENTIFIER") or "CPU") if use_cpu else torch.cuda.get_device_name(0)
    print(f"[ARGOS v2.0] Starting LoRA training on {hardware}...")
    train_result = trainer.train(resume_from_checkpoint=options.resume)

    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    trainer.save_model()
    tokenizer.save_pretrained(output)

    provenance = {
        "pipeline_version": "2.0.0",
        "base_model": BASE_MODEL,
        "base_revision": BASE_REV,
        "complete": options.max_steps == -1 and trainer.state.global_step >= trainer.state.max_steps,
        "train_rows": len(tokenized_train),
        "optimizer_steps": trainer.state.global_step,
        "expected_optimizer_steps": trainer.state.max_steps,
        "seed": training_args.seed,
        "device": options.device,
        "batch_size": training_args.per_device_train_batch_size,
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "adapter_sha256": hashlib.sha256((output / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "dataset_id": DATASET_ID,
        "dataset_source": "checkout-pinned JSONL",
        "dataset_sha256": {split: hashes[split]["sha256"] for split in ("train", "test")},
        "loss_masking": "assistant_only_completion_mask",
        "hardware": hardware,
        "torch_version": torch.__version__,
        "train_runtime_seconds": train_result.metrics.get("train_runtime"),
        "final_train_loss": train_result.metrics.get("train_loss"),
    }
    (output / "training_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Local adapter saved to {output}. Full run complete: {provenance['complete']}")


if __name__ == "__main__":
    main()

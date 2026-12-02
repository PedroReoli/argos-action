"""Continue LoRA v2 with synthetic escalation pairs and v2 replay examples."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from argos_escalation_corpus import audit_targeted_cases, make_cases, training_example
from benchmark_argos import BASE, BASE_REV, EXPLICIT_CONTRACT, SEED, SYSTEM


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

    from train_argos_lora import AssistantMaskCollator, DATA_DIR, tokenize_with_assistant_mask

    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose an empty output directory")
    provenance = json.loads((args.reference / "training_provenance.json").read_text(encoding="utf-8"))
    reference_sha = file_sha(args.reference / "adapter_model.safetensors")
    if not provenance["complete"] or provenance["base_revision"] != BASE_REV or provenance["adapter_sha256"] != reference_sha:
        parser.error("reference must be a verified complete v2 checkpoint")

    dataset_path = DATA_DIR / "train.jsonl"
    dataset_sha = file_sha(dataset_path)
    if dataset_sha != provenance["dataset_sha256"]["train"]:
        parser.error("replay dataset digest does not match the reference")

    paired = make_cases("train")
    holdout = audit_targeted_cases(make_cases("test"))
    rows = [training_example(row, SYSTEM + EXPLICIT_CONTRACT) for row in paired]
    rng = random.Random(SEED)
    replay = [json.loads(line)["messages"] for line in dataset_path.read_text(encoding="utf-8").splitlines()]
    rows.extend({"messages": messages} for messages in rng.sample(replay, 96))
    rng.shuffle(rows)
    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    dataset = Dataset.from_list(rows).map(
        lambda row: tokenize_with_assistant_mask(row, tokenizer), remove_columns=["messages"],
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, device_map={"": 0}, torch_dtype=torch.float16, use_safetensors=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
    )
    base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.reference, is_trainable=True)
    model.enable_input_require_grads()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output), per_device_train_batch_size=4, gradient_accumulation_steps=4,
            num_train_epochs=3, learning_rate=8e-5, warmup_steps=4, logging_steps=5,
            save_steps=10, save_total_limit=2, optim="paged_adamw_8bit", report_to="none", seed=SEED,
        ),
        train_dataset=dataset,
        data_collator=AssistantMaskCollator(tokenizer.pad_token_id),
    )
    result = trainer.train()
    trainer.save_model()
    trainer.save_metrics("train", result.metrics)
    state = {
        "experiment": "paired-escalation-v1", "base_model": BASE, "base_revision": BASE_REV,
        "reference_sha256": reference_sha, "adapter_sha256": file_sha(args.output / "adapter_model.safetensors"),
        "replay_dataset_sha256": dataset_sha, "holdout_sha256": holdout["sha256"],
        "training_rows_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "train_rows": len(rows), "paired_rows": len(paired), "replay_rows": 96,
        "optimizer_steps": trainer.state.global_step, "expected_optimizer_steps": trainer.state.max_steps,
        "complete": trainer.state.global_step == trainer.state.max_steps == 54,
        "hardware": torch.cuda.get_device_name(), "seed": SEED,
    }
    (args.output / "training_provenance.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    if not state["complete"]:
        raise RuntimeError("Scheduled optimizer steps did not complete")


if __name__ == "__main__":
    main()

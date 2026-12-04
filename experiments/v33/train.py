"""Train the three preregistered continuations of the v3 adapter."""
import argparse
import hashlib
import json
from pathlib import Path

from argos_escalation_corpus import training_example
from benchmark_argos import BASE, BASE_REV
from evaluate_v31 import SYSTEM_PROMPT
from experiments.v33.fixtures import TOOLS, arguments, cases, goal_for

WEIGHTS = "6010a9b0ceaec98c53f93e43a53051feb247fd092a56db5848bcd4a1083cfd75"


def examples():
    rows = cases("train", "training")
    pairs = {}
    for row in rows:
        if row["state"] == 4:
            node = row["nodes"][row["target"]]
            tool = TOOLS[row["family"]]
            value = node["options"][0] if node["options"] else row["caption"]
            pair = dict(row, goal=goal_for(node, tool, value, node["scope"]),
                        tool=tool, arguments=arguments(node, tool, value))
            pairs.setdefault((row["family"], row["domain"], row["syntax"]), []).append(pair)
    for row in rows:
        if row["state"] == 0:
            row = pairs[row["family"], row["domain"], row["syntax"]].pop()
        reason = ("The requested option or scope is unavailable." if row["tool"] == "escalate_human"
                  else "The requested control and scope are available.")
        yield training_example(dict(row, reason=reason), SYSTEM_PROMPT)


def train(output):
    import torch
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)
    from train_argos_lora import AssistantMaskCollator, tokenize_with_assistant_mask

    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    ref = Path(snapshot_download("pedroreoli/argos-action-1.5b", revision="6c4717773df47b5f70a5713dc10aab0c36a1b6d0",
                                 allow_patterns=["adapter_model.safetensors", "adapter_config.json"]))
    if hashlib.sha256((ref/"adapter_model.safetensors").read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Wrong starting adapter")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)

    def tokenize(example):
        item = tokenize_with_assistant_mask(example, tokenizer)
        weights = [1.] * len(item["labels"])
        full = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        marker = '"tool": "escalate_human"'
        if marker in example["messages"][-1]["content"]:
            start = full.rindex(marker) + len('"tool": "')
            offsets = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            indices = [i for i,(a,b) in enumerate(offsets) if a < start+14 and b > start]
            if not indices or any(item["labels"][i] == -100 for i in indices):
                raise ValueError("Missing decision-token supervision")
            for i in indices:
                weights[i] = 3.
        item["weights"] = weights
        return item

    dataset = Dataset.from_list([tokenize(e) for e in examples()])
    pad = AssistantMaskCollator(tokenizer.pad_token_id)

    def collate(batch):
        tensors = pad(batch)
        width = tensors["labels"].shape[1]
        tensors["weights"] = torch.tensor([r["weights"] + [0.]*(width-len(r["weights"])) for r in batch])
        return tensors

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            weights = inputs.pop("weights")[:, 1:]
            labels = inputs.pop("labels")[:, 1:]
            out = model(**inputs)
            logits = out.logits[:, :-1].float()
            losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                       labels.reshape(-1), reduction="none").reshape_as(labels)
            weights = weights * (labels != -100)
            loss = (losses * weights).sum() / weights.sum()
            return (loss, out) if return_outputs else loss

    for seed in (42, 43, 44):
        target = output / f"seed{seed}"
        if (target/"receipt.json").exists():
            continue
        set_seed(seed)
        base = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, device_map={"":0},
            torch_dtype=torch.float16, quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
        base.config.use_cache = False
        base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={"use_reentrant":False})
        model = PeftModel.from_pretrained(base, ref, is_trainable=True)
        model.enable_input_require_grads()
        trainer = WeightedTrainer(model=model, train_dataset=dataset, data_collator=collate,
            args=TrainingArguments(output_dir=str(target), per_device_train_batch_size=4,
            gradient_accumulation_steps=4, num_train_epochs=3, learning_rate=8e-5, warmup_steps=4,
            lr_scheduler_type="cosine", optim="paged_adamw_8bit", save_strategy="no", logging_steps=5,
            seed=seed, report_to="none", remove_unused_columns=False))
        trainer.train()
        if trainer.state.global_step != trainer.state.max_steps or trainer.state.global_step != 69:
            raise RuntimeError("Incomplete training")
        trainer.save_model()
        receipt = dict(seed=seed, steps=69, hardware=torch.cuda.get_device_name(), base=BASE_REV,
                       initial_weights=WEIGHTS, adapter_sha256=hashlib.sha256(
                           (target/"adapter_model.safetensors").read_bytes()).hexdigest())
        (target/"receipt.json").write_text(json.dumps(receipt, indent=2))
        del model, base, trainer
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    train(parser.parse_args().output)

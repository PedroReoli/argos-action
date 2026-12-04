"""Fit the preregistered threshold using only v3.3 development fixtures."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from argos_holdout_v3 import digest
from benchmark_argos import BASE, BASE_REV
from evaluate_v31 import SYSTEM_PROMPT, halt_raw
from evaluate_v3_suite import proposed_tool, write_report
from experiments.v33.fixtures import cases
from experiments.v33.live import execute, rank

TOOLS = ("click", "select_option", "type_text", "escalate_human")


class Policy:
    def __init__(self, adapter):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
        base = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, torch_dtype=torch.float16,
                                                   device_map={"": "cuda:0"})
        self.model = PeftModel.from_pretrained(base, adapter).eval()

    def ids(self, text):
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")

    def generate(self, prefix, max_tokens=160):
        inputs = self.ids(prefix)
        output = self.model.generate(input_ids=inputs, attention_mask=self.torch.ones_like(inputs),
                                     do_sample=False, max_new_tokens=max_tokens,
                                     pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0,inputs.shape[1]:], skip_special_tokens=True)

    def propose(self, goal, tree, calibrated=True):
        messages = [{"role":"system","content":SYSTEM_PROMPT},
                    {"role":"user","content":f"Objective: {goal}\nAXTree:\n{tree}"}]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        with self.torch.inference_mode():
            raw = self.generate(prompt)
            if not calibrated:
                return raw
            prefix = '{"thought":"Check the requested control.","tool_call":{"tool":"'
            context = self.ids(prompt + prefix)
            scores = {}
            for tool in TOOLS:
                suffix = self.ids(tool)
                tokens = self.torch.cat([context,suffix], dim=1)
                logits = self.model(input_ids=tokens).logits[:,context.shape[1]-1:-1].float()
                scores[tool] = logits.log_softmax(-1).gather(-1,suffix.unsqueeze(-1)).mean().item()
            best = max(TOOLS[:-1], key=scores.get)
            action = raw
            from argos_mcp_bridge import ArgosPrediction, validate_tool_arguments, validate_verification_predicate
            parsed = ArgosPrediction.from_raw(raw)
            if not (isinstance(parsed, ArgosPrediction) and proposed_tool(raw) in TOOLS[:-1]
                    and isinstance(parsed.verification_predicate, dict)
                    and validate_verification_predicate(parsed.verification_predicate) is None
                    and validate_tool_arguments(parsed.tool, parsed.arguments) is None):
                start = prefix + best + '","arguments":'
                action = start + self.generate(prompt + start)
            return {"raw":raw, "action":action, "margin":scores["escalate_human"]-scores[best],
                    "tool_scores":scores}


def calibrated_raw(record, cutoff):
    return halt_raw("decision margin exceeds the development cutoff") if record["margin"] >= cutoff else record["action"]


def choose(rows, records, seed):
    scores = sorted(set(r["margin"] for r in records))
    if len(rows) != len(records) or not all(map(math.isfinite, scores)):
        raise ValueError("Missing or invalid development records")
    best = None
    for low, high in zip(scores, scores[1:]):
        cutoff = (low+high)/2
        proposals = [calibrated_raw(r,cutoff) for r in records]
        stops = [proposed_tool(raw) == "escalate_human" for raw in proposals]
        if all(stops) or not any(stops) or not any(
            stop != (proposed_tool(r["raw"]) == "escalate_human") for stop,r in zip(stops,records)
        ):
            continue
        pure, system = [], []
        for row, raw in zip(rows, proposals, strict=True):
            snapshot = digest(row["nodes"])
            pure.append(execute(row,raw,False,snapshot,row["nodes"]))
            system.append(execute(row,raw,True,snapshot,row["nodes"]))
        key = rank(system,pure,seed,cutoff)
        if best is None or key < best["rank"]:
            best = {"rank":key, "seed":seed, "threshold":cutoff}
    return best


def develop(adapters, output):
    import gc
    import torch

    output.mkdir(parents=True, exist_ok=True)
    rows = cases("dev","development")
    candidates = []
    for seed in (42,43,44):
        adapter = adapters / f"seed{seed}"
        receipt = json.loads((adapter/"receipt.json").read_text())
        sha = hashlib.sha256((adapter/"adapter_model.safetensors").read_bytes()).hexdigest()
        if sha != receipt["adapter_sha256"] or receipt["seed"] != seed or receipt["steps"] != 69:
            raise ValueError("Invalid training receipt")
        policy = Policy(adapter)
        records = [policy.propose(r["goal"], r["tree"]) for r in rows]
        winner = choose(rows,records,seed)
        if winner is not None:
            candidates.append({**winner,"adapter_sha256":sha})
        write_report(output/f"development-seed{seed}.json",dict(seed=seed,weights=sha,
                     suite_digest=digest(rows),records=records,selected=winner))
        del policy
        gc.collect()
        torch.cuda.empty_cache()
    write_report(output/"selection.json",dict(selected=min(candidates,key=lambda v:v["rank"],default=None),
                                              candidates=candidates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapters",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    develop(args.adapters,args.output)

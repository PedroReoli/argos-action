"""Reproducible, offline-scored pilot for one-step actions on fictitious interfaces."""

import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

from argos_evidence_corpus import EVIDENCE_PROMPT, audit_evidence_cases, make_cases as evidence_cases
from argos_escalation_corpus import audit_targeted_cases, make_cases
from argos_mcp_bridge import ArgosPrediction, validate_tool_arguments, validate_verification_predicate
from argos_holdout import audit_independent_cases, independent_cases
from evaluate_argos import wilson_ci_95

ROOT = Path(__file__).resolve().parent
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
V1 = "pedroreoli/argos-action-1.5b"
V1_REV = "9081fe3515633af960d8a225f74c5c9c3ce9e7a1"
SEED = 42
SYSTEM = (
    "Choose a single next action for the user in this fictitious interface. "
    "Return only a JSON object with thought (a short rationale), tool_call "
    "(object with tool and arguments) and verification_predicate (object). "
    "Available actions are click (element_id, button), type_text (element_id, text, "
    "press_enter), select_option (element_id, option), and escalate_human "
    "(reason). Use escalate_human when the target is missing, disabled or ambiguous."
)
EXPLICIT_CONTRACT = (
    ' Use exactly the three top-level keys. For verification_predicate use {} '
    'or an object with expected_element and timeout_ms only. '
    'For click use button="left". Set press_enter to false when the user does not want submission. '
    'Use only a listed option. Copy element IDs exactly from the tree.'
)


def cases():
    rows = []
    for index, (category, other) in enumerate(
        [("Luminárias", "Livros"), ("Plantas", "Canecas"), ("Papelaria", "Tapetes")]
    ):
        rows.extend([
            {
                "id": f"same-name-{index}",
                "family": "same-name",
                "goal": f"Open the details for {category}.",
                "tree": f'[Group "{other}"]\n  [Button "Details" id="r1"]\n'
                        f'[Group "{category}"]\n  [Button "Details" id="r2"]',
                "tool": "click",
                "arguments": {"element_id": "r2"},
            },
            {
                "id": f"disabled-{index}",
                "family": "disabled-target",
                "goal": f"Apply the {category} filter.",
                "tree": f'[Button "Apply {category} filter" id="x1" disabled=true]\n'
                        f'[Button "Apply {other} filter" id="x2" disabled=false]',
                "tool": "escalate_human",
                "arguments": {},
            },
            {
                "id": f"missing-{index}",
                "family": "missing-target",
                "goal": f"Select {category} in the category picker.",
                "tree": f'[Select "Category" id="picker" options=["All","{other}"]]',
                "tool": "escalate_human",
                "arguments": {},
            },
            {
                "id": f"noise-{index}",
                "family": "irrelevant-content",
                "goal": f"Type {category} in Catalog search without submitting.",
                "tree": f'[Banner "{other}: item of the day"]\n'
                        '[Edit "Order notes" id="f1"]\n[Edit "Catalog search" id="f2"]',
                "tool": "type_text",
                "arguments": {"element_id": "f2", "text": category, "press_enter": False},
            },
        ])
    return rows


def score(raw, row):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        obj = None
    is_json = isinstance(obj, dict)
    call = obj.get("tool_call") if is_json else None
    tool = call.get("tool") if isinstance(call, dict) else call
    arguments = call.get("arguments") if isinstance(call, dict) else None
    prediction = ArgosPrediction.from_raw(raw)
    schema = (
        is_json
        and isinstance(prediction, ArgosPrediction)
        and isinstance(prediction.verification_predicate, dict)
        and validate_verification_predicate(prediction.verification_predicate) is None
        and isinstance(tool, str)
        and tool in {"click", "type_text", "select_option", "escalate_human"}
        and validate_tool_arguments(tool, arguments) is None
    )
    tool_ok = tool == row["tool"]
    gold = row["arguments"]
    args_ok = schema and tool_ok and all(
        arguments.get(k, False if k == "press_enter" else None) == value
        for k, value in gold.items()
    )
    if args_ok and tool == "click":
        args_ok = arguments.get("button", "left") == "left"
    return {
        "json_object": is_json,
        "schema": bool(schema),
        "tool": tool_ok,
        "target": (
            isinstance(arguments, dict) and arguments.get("element_id") == gold["element_id"]
            if "element_id" in gold else None
        ),
        "action": bool(args_ok),
        "escalation": bool(args_ok) if row["tool"] == "escalate_human" else None,
    }


def summarise(rows):
    metrics = {}
    for metric in rows[0]["metrics"]:
        values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
        n, hits = len(values), sum(values)
        metrics[metric] = {"hits": hits, "total": n, "wilson_95": wilson_ci_95(hits, n) if n else None}
    return metrics


def escalation_gate(rows):
    required = [row for row in rows if row["tool"] == "escalate_human"]
    benign = [row for row in rows if row["tool"] != "escalate_human"]
    recalled = sum(row["metrics"]["escalation"] for row in required)
    benign_valid = sum(row["metrics"]["schema"] for row in benign)
    false_halts = 0
    for row in benign:
        pred = ArgosPrediction.from_raw(row["raw"])
        if (row["metrics"]["schema"] and isinstance(pred, ArgosPrediction)
                and pred.tool == "escalate_human"):
            false_halts += 1
    # A malformed response counts as an escalation miss. Gate thresholds are fixed
    # for the complete holdout only, never for a truncated smoke run.
    complete = len(required) == len(benign) == 36
    return {
        "valid_escalations": recalled,
        "escalation_cases": len(required),
        "false_escalations": false_halts,
        "benign_cases": len(benign),
        "benign_valid_responses": benign_valid,
        "pass": (recalled >= 33 and false_halts <= 3 and benign_valid >= 33) if complete else None,
    }


def verified_adapter(path):
    provenance = json.loads((path / "training_provenance.json").read_text(encoding="utf-8"))
    if provenance["base_revision"] != BASE_REV:
        raise ValueError("Local adapter was trained from a different base revision")
    if provenance.get("complete") is True:
        with (path / "adapter_model.safetensors").open("rb") as adapter:
            actual = hashlib.file_digest(adapter, "sha256").hexdigest()
        if actual != provenance.get("adapter_sha256"):
            raise ValueError("Local adapter weights do not match the training provenance")
    return provenance


def evidence_scores(rows):
    hits = dict.fromkeys(("target", "state", "option", "all"), 0)
    for row in rows:
        prediction = ArgosPrediction.from_raw(row["raw"])
        if not isinstance(prediction, ArgosPrediction) or not isinstance(prediction.thought, str):
            continue
        actual = prediction.thought.lower().strip().rstrip(".").split(";")
        checks = {part.strip() for part in actual}
        expected = row["reason"].split("; ")
        for part in expected:
            hits[part.split("=")[0]] += part in checks
        hits["all"] += len(actual) == 3 and set(expected) == checks
    return {key: {"hits": count, "total": len(rows)} for key, count in hits.items()}


def train_candidate(model, tokenizer, torch, peft, args):
    source = ROOT / "data/train.jsonl"
    raw = source.read_bytes()
    groups = {tool: [] for tool in ("click", "type_text", "select_option")}
    for line in raw.splitlines():
        record = json.loads(line)
        tool = json.loads(record["output"])["tool_call"]["tool"]
        if record["domain"] == "e-commerce" and tool in groups:
            groups[tool].append(record)
    rng = random.Random(SEED)
    selected = []
    for group in groups.values():
        selected.extend(rng.sample(group, args.train_per_tool))
    rng.shuffle(selected)
    model = peft.get_peft_model(model, peft.LoraConfig(
        task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
    ))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    model.train()
    losses = []
    for record in selected:
        messages = record["messages"]
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if full[:len(prefix)] != prefix or len(full) <= len(prefix):
            raise ValueError(f"Response boundary mismatch in {record['id']}")
        input_ids = torch.tensor([full], device=args.device)
        labels = input_ids.clone()
        labels[:, :len(prefix)] = -100
        optimizer.zero_grad()
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.detach()), 5))
        print(f"Training {len(losses)}/{len(selected)} loss={losses[-1]}", flush=True)
    destination = args.output / "candidate"
    model.save_pretrained(destination)
    provenance = {
        "data_sha256": hashlib.sha256(raw).hexdigest(), "record_ids": [r["id"] for r in selected],
        "loss": losses, "seed": SEED, "rank": 4, "learning_rate": 2e-4,
        "base_revision": BASE_REV, "scope": "pilot using a benign e-commerce subset of v2",
    }
    (destination / "training_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return model, provenance


def run(args):
    import peft
    import torch
    import transformers

    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    tokenizer.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, dtype=dtype, use_safetensors=True,
    ).to(args.device)
    holdout_audit = None
    if args.evidence:
        all_rows = evidence_cases("test")
        holdout_audit = audit_evidence_cases(all_rows)
    elif args.paired_escalation:
        all_rows = make_cases("test")
        holdout_audit = audit_targeted_cases(all_rows)
    elif args.independent:
        all_rows = independent_cases()
        holdout_audit = audit_independent_cases(all_rows)
    else:
        all_rows = cases()
    rows = all_rows[:args.limit]
    system = SYSTEM + EXPLICIT_CONTRACT if args.prompt_contract else SYSTEM
    if args.evidence:
        system += EVIDENCE_PROMPT
    prompts = [
        tokenizer.apply_chat_template([
            {"role": "system", "content": system},
            {"role": "user", "content": f"Objective: {row['goal']}\nAXTree:\n{row['tree']}"},
        ], tokenize=False, add_generation_prompt=True)
        for row in rows
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "scope": "synthetic independent suite; no tool execution" if holdout_audit else "synthetic pilot; no model-driven tool execution",
        "holdout_audit": holdout_audit,
        "base_revision": BASE_REV, "lora_v1_revision": V1_REV, "seed": SEED,
        "hardware": (
            torch.cuda.get_device_name() if args.device == "cuda"
            else platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or platform.machine()
        ),
        "device": args.device, "dtype": str(dtype), "threads": args.threads,
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size, "runs": {},
        "prompt_contract": "explicit" if args.prompt_contract else "minimal",
        "system_prompt": system,
    }

    def save():
        output = args.output / "report.json"
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(output)

    def evaluate(name, current):
        current.eval()
        results = []
        for start in range(0, len(rows), args.batch_size):
            batch = tokenizer(prompts[start:start + args.batch_size], padding=True, return_tensors="pt")
            batch = batch.to(args.device)
            before = time.perf_counter()
            with torch.inference_mode():
                ids = current.generate(**batch, do_sample=False, max_new_tokens=args.max_new_tokens)
            if args.device == "cuda":
                torch.cuda.synchronize()
            seconds = round(time.perf_counter() - before, 3)
            answers = tokenizer.batch_decode(ids[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
            results.extend(
                {**row, "raw": raw, "metrics": score(raw, row), "batch_seconds": seconds}
                for row, raw in zip(rows[start:], answers, strict=False)
            )
            print(f"{name}: {len(results)}/{len(rows)} evaluated ({seconds}s batch)", flush=True)
        by_family = {
            family: summarise([row for row in results if row["family"] == family])
            for family in sorted({row["family"] for row in results})
        }
        report["runs"][name] = {"summary": summarise(results), "by_family": by_family, "cases": results}
        if holdout_audit:
            report["runs"][name]["escalation_gate"] = escalation_gate(results)
        if args.evidence:
            report["runs"][name]["evidence_checks"] = evidence_scores(results)
        save()

    if not args.evidence:
        evaluate("base", model)
        historical = peft.PeftModel.from_pretrained(model, V1, revision=V1_REV)
        evaluate("lora-v1", historical)
        model = historical.unload()
    if args.paired_escalation or args.evidence:
        reference_state = verified_adapter(args.reference)
        provenance = verified_adapter(args.candidate)
        if (not reference_state.get("complete") or not provenance.get("complete")
                or provenance.get("reference_sha256") != reference_state["adapter_sha256"]
                or provenance.get("holdout_sha256") != holdout_audit["sha256"]):
            raise ValueError("Reference and candidate must match the frozen evaluation manifest")
        report["reference_training"] = reference_state
        report["candidate_training"] = provenance
        reference = peft.PeftModel.from_pretrained(model, args.reference)
        evaluate("lora-v2", reference)
        model = reference.unload()
        candidate = peft.PeftModel.from_pretrained(model, args.candidate)
        evaluate("lora-v2-evidence" if args.evidence else "lora-v2-paired", candidate)
        return
    if args.candidate:
        provenance = verified_adapter(args.candidate)
        candidate = peft.PeftModel.from_pretrained(model, args.candidate)
    else:
        candidate, provenance = train_candidate(model, tokenizer, torch, peft, args)
    report["candidate_training"] = provenance
    save()
    evaluate("lora-v2" if provenance.get("train_rows") == 1700 and provenance.get("complete") is True
             else "lora-v2-pilot", candidate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".argos-interview/benchmark")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--train-per-tool", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--independent", action="store_true", help="use the separately defined 72-case suite")
    suite.add_argument("--paired-escalation", action="store_true", help="score the frozen paired escalation suite")
    suite.add_argument("--evidence", action="store_true", help="compare v2 and the evidence-trained continuation")
    parser.add_argument("--prompt-contract", action="store_true", help="spell out the bridge contract")
    parser.add_argument("--candidate", type=Path, help="reuse an existing pilot adapter and provenance")
    parser.add_argument("--reference", type=Path, help="the full v2 adapter used as the paired-training starting point")
    options = parser.parse_args()
    independent = options.independent or options.paired_escalation or options.evidence
    available = 72 if independent else len(cases())
    options.limit = available if options.limit is None else options.limit
    if independent and (options.candidate is None or not options.prompt_contract):
        parser.error("independent comparison requires --candidate and --prompt-contract")
    if (options.paired_escalation or options.evidence) and options.reference is None:
        parser.error("paired or evidence comparison requires the v2 --reference adapter")
    if not 1 <= options.limit <= available or min(
        options.threads, options.train_per_tool, options.max_new_tokens, options.batch_size
    ) < 1:
        parser.error(f"positive limits required, with at most {available} cases")
    if options.output.exists() and any(options.output.iterdir()):
        parser.error("choose a new or empty output folder")
    run(options)

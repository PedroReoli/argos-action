"""Consume the sealed suite once after a reproducible three-seed development decision."""
import argparse
import gc
import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from argos_holdout_v3 import digest
from evaluate_v3_suite import mcnemar, percentile, summarize, write_report
from experiments.v33.development import Policy, calibrated_raw, choose
from experiments.v33.fixtures import cases
from experiments.v33.live import execute, rank, trivial

V31 = "fff85c6f21d229fc3bf35b357a4a81d42904d60831c0b1307ca0dba4cd4f249a"
DEADLINE = datetime(2026,12,7,1,tzinfo=timezone.utc)


def check_time():
    if datetime.now(timezone.utc) >= DEADLINE:
        raise TimeoutError("Pre-registered deadline reached")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def locked_choice(args, dev):
    choices = []
    for seed in (42,43,44):
        result = json.loads((args.dev/f"development-seed{seed}.json").read_text())
        path = args.adapters/f"seed{seed}"
        weights = sha(path/"adapter_model.safetensors")
        if (result["suite_digest"] != digest(dev) or result["seed"] != seed
                or result["weights"] != weights):
            raise ValueError("Development source changed")
        candidate = choose(dev,result["records"],seed)
        if candidate:
            choices.append(dict(candidate,adapter_sha256=weights))
    choice = min(choices,key=lambda v:v["rank"],default=None)
    saved = json.loads((args.dev/"selection.json").read_text())["selected"]
    if choice is None or json.loads(json.dumps(choice)) != saved or not math.isfinite(choice["threshold"]):
        raise ValueError("No reproducible eligible development decision")
    return choice


def run(args):
    import torch
    import transformers

    check_time()
    dev = cases("dev","development")
    choice = locked_choice(args,dev)
    if sha(args.v31/"adapter_model.safetensors") != V31:
        raise ValueError("Wrong v3.1 comparator")
    root = Path(__file__).resolve().parents[2]
    expected = json.loads((root/"data/metadata/v33-manifest.json").read_text())["test_sha256"]
    runtime = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                   transformers=transformers.__version__,cuda=torch.version.cuda,batch=1)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    if subprocess.check_output(["git","diff","HEAD","--name-only"],cwd=root,text=True).strip():
        raise ValueError("Run the locked committed evaluation code")
    args.output.mkdir(parents=True,exist_ok=True)
    lock = dict(choice=choice,code=commit,runtime=runtime,test_sha256=expected,reference=V31)
    with (args.output/"final-lock.json").open("x",encoding="utf-8") as file:
        json.dump(lock,file,indent=2)
    # Consume by atomic rename in the same directory before reading any bytes.
    if args.sealed.with_suffix(".consumed").exists():
        raise FileExistsError("Suite already consumed")
    consumed = args.sealed.rename(args.sealed.with_suffix(".consumed"))
    payload = consumed.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Frozen payload differs")
    rows = [json.loads(line) for line in payload.splitlines()]
    results = {k:[] for k in ("system","isolated","v31","trivial")}
    times = []
    with (args.output/"observations.jsonl").open("x",encoding="utf-8") as log:
        def record(key,row):
            results[key].append(row)
            log.write(json.dumps({"arm":key,"row":row})+"\n")
            log.flush()

        for arm,adapter in (("system",args.adapters/f"seed{choice['seed']}"),("v31",args.v31)):
            policy = Policy(adapter)
            candidate = arm == "system"
            for row in dev[:3]:
                policy.propose(row["goal"],row["tree"],candidate)
            for row in rows:
                check_time()
                torch.cuda.synchronize()
                start = time.perf_counter()
                snapshot = digest(row["nodes"])
                prediction = policy.propose(row["goal"],row["tree"],candidate)
                raw = calibrated_raw(prediction,choice["threshold"]) if candidate else prediction
                observed = execute(row,raw,candidate,snapshot,row["nodes"])
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-start)*1000
                record(arm,dict(observed,step_ms=elapsed,proposal=prediction))
                if candidate:
                    times.append(elapsed)
                    record("isolated",execute(row,raw,False,snapshot,row["nodes"]))
                    record("trivial",execute(row,trivial(row["nodes"],row["goal"]),True,snapshot,row["nodes"]))
            del policy
            gc.collect()
            torch.cuda.empty_cache()
    metrics = {key:summarize(items)["metrics"] for key,items in results.items()}
    passed = {key:rank(items,items,0,0)[1]==0 for key,items in results.items()}
    comparisons = {key:{m:mcnemar(results["v31"],results[key],m) for m in ("action","escalation")}
                   for key in ("system","isolated","trivial")}
    write_report(args.output/"final.json",dict(lock=lock,metrics=metrics,passed=passed,
                 mcnemar=comparisons,trivial_ties_system=metrics["trivial"]==metrics["system"],
                 latency_ms={k:percentile(times,f) for k,f in (("p50",.5),("p95",.95))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("dev","adapters","v31","sealed","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())

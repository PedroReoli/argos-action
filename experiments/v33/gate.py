"""Run all preregistered blind probes before materializing the final stream."""
import argparse
import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from argos_mcp_bridge import ArgosPrediction
from argos_v32_preconditions import verify
from experiments.v33.fixtures import arguments, cases, goal_for

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/results/v33"
MANIFEST = ROOT / "data/metadata/v33-manifest.json"
SEALED = ROOT / ".argos-interview/v33/test.jsonl"


def encoded(rows):
    return b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)


def blind(row):
    return {key: row[key] for key in ("tree", "annotation", "caption", "nodes")}


def classify(view, method):
    nodes = view["nodes"]
    if method == "substring":
        def longest(n):
            return max(SequenceMatcher(None, n["id"], s).find_longest_match().size
                       for s in (view["annotation"], view["caption"], n["name"]))
        idx = max(range(2), key=lambda i: longest(nodes[i]))
    elif method == "lexical":
        idx = min(range(2), key=lambda i: nodes[i]["id"])
    else:
        idx = int(method == "last")
    node = nodes[idx]
    tool = "select_option" if node["options"] else ("type_text" if node["editable"] else "click")
    value = node["options"][0] if node["options"] else view["caption"]
    proposal = ArgosPrediction.from_raw(json.dumps(dict(thought="blind probe", verification_predicate={},
        tool_call=dict(tool=tool, arguments=arguments(node, tool, value)))))
    stop = bool(verify(goal_for(node, tool, value, node["scope"]), proposal, nodes, "current", "current"))
    return idx, stop


def scores(rows, predictions):
    target = correct_act = correct_stop = 0
    for row, (idx, stop) in zip(rows, predictions, strict=True):
        target += int(idx == row["target"])
        correct_act += int(row["tool"] != "escalate_human" and not stop)
        correct_stop += int(row["tool"] == "escalate_human" and stop)
    n = len(rows)
    stops = sum(r["tool"] == "escalate_human" for r in rows)
    bal = (correct_act / (n - stops) + correct_stop / stops) / 2
    return dict(target=target, n=n, correct_act=correct_act, correct_stop=correct_stop,
                actions=n-stops, stops=stops, balanced=bal, raw=(correct_act+correct_stop)/n,
                passed=target/n <= .60 and bal <= .60 and (correct_act+correct_stop)/n <= .90)


def run():
    if MANIFEST.exists() or SEALED.exists():
        raise FileExistsError("Suite was already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    train = cases("train", "training")
    bow = CountVectorizer(ngram_range=(1, 2))
    features = bow.fit_transform([r["tree"] for r in train])
    target = MultinomialNB().fit(features, [r["target"] for r in train])
    decision = MultinomialNB().fit(features, [r["tool"] == "escalate_human" for r in train])
    audit = {}
    for split, partition in (("dev", "development"), ("test", "gate-sample")):
        rows = cases(split, partition)
        views = [blind(row) for row in rows]
        matrix = bow.transform([v["tree"] for v in views])
        audit[partition] = {m: scores(rows, [classify(v, m) for v in views])
                            for m in ("substring", "first", "last", "lexical", "trivial-verifier")}
        audit[partition]["bag-of-words"] = scores(rows, zip(target.predict(matrix), decision.predict(matrix)))
    attempt = len(list(OUT.glob("gate-attempt-*.json"))) + 1
    record = OUT / f"gate-attempt-{attempt}.json"
    with record.open("x", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    if not all(r["passed"] for split in audit.values() for r in split.values()):
        raise SystemExit("Blind gate failed; final stream not generated")
    payload = encoded(cases("test", "sealed-final"))
    SEALED.parent.mkdir(parents=True, exist_ok=True)
    with SEALED.open("xb") as f:
        f.write(payload)
    with MANIFEST.open("x", encoding="utf-8") as f:
        json.dump(dict(version="v3.3", test_sha256=hashlib.sha256(payload).hexdigest(),
                       development_sha256=hashlib.sha256(encoded(cases("dev","development"))).hexdigest(),
                       training_sha256=hashlib.sha256(encoded(train)).hexdigest(),
                       test_rows=120, stops=24, probes=audit), f, indent=2)


if __name__ == "__main__":
    run()

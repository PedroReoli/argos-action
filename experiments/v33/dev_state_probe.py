"""Complementary DEV-only probe. Only the scorer sees the expected tool."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.v33.fixtures import cases


def visible_signals(nodes):
    signals = set()
    roles = defaultdict(set)
    for node in nodes:
        role = node["role"]
        roles[node["name"]].add(role)
        if node.get("enabled", True) is False or node.get("disabled") is True:
            signals.add("disabled")
        if node.get("readonly") is True or (role == "text box" and node.get("editable") is False):
            signals.add("readonly")
        if role in {"list", "combobox", "listbox"} and not node.get("options"):
            signals.add("empty_options")
    if any(len(group) > 1 for group in roles.values()):
        signals.add("role_collision")
    return signals


def measure():
    counts = Counter()
    hits = Counter()
    for row in cases("dev", "development"):
        signals = visible_signals(row["nodes"])
        hits.update(signals)
        expected = row["tool"] == "escalate_human"
        counts[expected, bool(signals)] += 1
    tp, fn = counts[True, True], counts[True, False]
    tn, fp = counts[False, False], counts[False, True]
    return dict(split="dev", n=tp+tn+fp+fn,
                signal_hits={k: hits[k] for k in ("disabled","readonly","empty_options","role_collision")},
                tp=tp, fn=fn, tn=tn, fp=fp, stop_recall=tp/(tp+fn),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2)


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[2] / "docs/results/v33/dev-state-probe.json"
    output.write_text(json.dumps(measure(), indent=2)+"\n", encoding="utf-8")

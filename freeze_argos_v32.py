"""One-shot blind freezer. Pass the historical Kaggle dataset ZIP as argv[1]."""
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

from argos_holdout_v3 import ROOT, make_cases as v3, normal_shape, previous_cases
from argos_holdout_v31 import LABEL_FIELDS, QUOTED_ROLE, make_cases as v31, label_audit
from argos_v32_data import cases
from evaluate_argos import extract_goal_and_axtree

MANIFEST = ROOT / "data/metadata/v32-manifest.json"
SEALED = ROOT / ".argos-interview/v32/test.jsonl"


def encode(rows):
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()


def history(archive):
    sources = {"prior-generators": list(previous_cases())}
    for split in ("train", "dev", "test"):
        sources["v3/" + split] = v3(split)
        sources["v31/" + split] = v31(split)

    def decode(data):
        rows = []
        for line in data.splitlines():
            obj = json.loads(line)
            goal, tree = extract_goal_and_axtree(obj["input"])
            rows.append(dict(goal=goal, tree=tree, id=obj.get("id", "")))
        return rows

    with zipfile.ZipFile(archive) as z:
        for name in ("train.jsonl", "test.jsonl", "holdout_v2.jsonl"):
            data = z.read(name)
            if name.startswith("holdout") and hashlib.sha256(data).hexdigest() != (
                "f60bad965c93a2a43ab0497e659fe057d5268178fc14e99f3b78551729aac46d"
            ):
                raise ValueError("Unexpected historical holdout")
            sources["kaggle/" + name] = decode(data)
    for name in ("data/train.jsonl", "data/test.jsonl"):
        for commit in subprocess.check_output(["git", "rev-list", "v3.2-start", "--", name]).decode().splitlines():
            ref = commit + ":" + name
            sources[ref] = decode(subprocess.check_output(["git", "show", ref]))
    return sources


def signatures(rows):
    ids, labels, shapes = set(), set(), set()
    for row in rows:
        ids.add(row.get("id", ""))
        nodes = row.get("nodes") or row.get("host_controls")
        if nodes:
            labels.update(n["name"] for n in nodes)
            ids.update(n["id"] for n in nodes)
            shapes.add(tuple(n["role"].casefold() for n in nodes))
        else:
            tree = row["tree"]
            labels.update(name for rx in (LABEL_FIELDS, QUOTED_ROLE) for name in rx.findall(tree))
            ids.update(re.findall(r'''(?:id|automationid)["']?\s*[:=]\s*["']([^"']+)''', tree, re.I))
            shapes.add(tuple(n[1] for n in normal_shape(tree)))
    return ids - {""}, labels, shapes


def freeze(archive):
    if SEALED.exists() or MANIFEST.exists():
        raise FileExistsError("Refusing to replace frozen artifacts")
    sources = history(archive)
    prior = [r for rows in sources.values() for r in rows]
    splits = {s: cases(s) for s in ("train", "dev", "test")}
    report = {"sources": {k: len(v) for k, v in sources.items()}, "splits": {}}
    for split, rows in splits.items():
        ids, labels, shapes = signatures(rows)
        old_ids, old_labels, old_shapes = signatures(prior)
        scores = label_audit(labels, old_labels)
        if ids & old_ids or shapes & old_shapes or scores["at_or_above_0_80"]:
            raise ValueError(f"{split} leakage audit failed (aggregate counts): "
                             f"{len(ids & old_ids)}, {len(shapes & old_shapes)}, {scores}")
        cells = Counter((r["domain"], r["family"], r["syntax"], r["state"]) for r in rows)
        assert len(cells) == 120 and len(set(cells.values())) == 1
        report["splits"][split] = dict(sha256=hashlib.sha256(encode(rows)).hexdigest(),
                                       rows=len(rows), stops=sum(r["tool"] == "escalate_human" for r in rows),
                                       factorial_cells=len(cells), id_overlap=0, role_sequence_overlap=0,
                                       label_trigrams=scores)
        prior.extend(rows)
    SEALED.parent.mkdir(parents=True, exist_ok=True)
    with SEALED.open("xb") as f:
        f.write(encode(splits["test"]))
    with MANIFEST.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))

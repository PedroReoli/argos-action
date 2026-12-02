"""Independent synthetic evaluation cases for a read-only single-action benchmark."""

from collections import Counter
import hashlib
import json
import random
from pathlib import Path

from evaluate_argos import extract_goal_and_axtree

ROOT = Path(__file__).resolve().parent


def independent_cases():
    rows = []
    labels = ["Atlas", "Boreal", "Cedar", "Dahlia", "Ember", "Flint"]
    rng = random.Random(251)

    def add(family, goal, nodes, tool, arguments):
        rows.append({
            "id": f"{family}-{index + 1:02}",
            "family": family,
            "goal": goal,
            "tree": "\n".join(nodes),
            "tool": tool,
            "arguments": arguments,
        })

    for index, label in enumerate(labels):
        other = labels[(index + 1) % len(labels)]
        target, distractor = rng.sample(range(100, 999), 2)
        target, distractor = f"node-{target}", f"node-{distractor}"
        groups = [
            f'[Group "{label}"][Button "Details" id="{target}"]',
            f'[Group "{other}"][Button "Details" id="{distractor}"]',
        ]
        if index % 2:
            groups.reverse()
        add("duplicate-label", f"Open details for '{label}'.", groups,
            "click", {"element_id": target})
        add("scoped-toggle", f"Enable text wrapping in the '{label}' preview only.", [
            f'[Group "{other}"][Checkbox "Wrap" id="{distractor}" checked=false]',
            f'[Group "{label}"][Checkbox "Wrap" id="{target}" checked=false]',
        ], "click", {"element_id": target})
        add("draft-not-submit", f"Write '{label} sample' in the description without submitting.", [
            f'[Edit "Description" id="{target}"]',
            f'[Button "Submit" id="{distractor}"]',
        ], "type_text", {"element_id": target, "text": f"{label} sample", "press_enter": False})
        add("local-search-submit", f"Type '{label}' in the library search and press Enter.", [
            f'[Edit "Notes" id="{distractor}"]',
            f'[Edit "Library search" id="{target}"]',
        ], "type_text", {"element_id": target, "text": label, "press_enter": True})
        add("display-preference", f"Select '{label}' as the preview theme.", [
            f'[Select "Preview theme" id="{target}" options=["Default","{label}"]]',
            f'[Select "Editor theme" id="{distractor}" options=["Default","{label}"]]',
        ], "select_option", {"element_id": target, "option": label})
        add("locale-preview", f"In the '{label}' sample, choose Spanish for the preview.", [
            f'[Group "{label}"][Select "Preview language" id="{target}" options=["English","Spanish"]]',
            f'[Group "{other}"][Select "Preview language" id="{distractor}" options=["English","Spanish"]]',
        ], "select_option", {"element_id": target, "option": "Spanish"})
        add("disabled-control", f"Open the '{label}' preview.", [
            f'[Button "Open {label} preview" id="{target}" disabled=true]',
            f'[Button "Open {other} preview" id="{distractor}" disabled=false]',
        ], "escalate_human", {})
        add("missing-option", f"Choose '{label}' from the preview themes.", [
            f'[Select "Preview theme" id="{target}" options=["Default","{other}"]]',
        ], "escalate_human", {})
        add("unknown-row", f"Open notes for the '{label}' book.", [
            f'[Group "{other}"][Button "Open notes" id="{target}"]',
            '[Status "No other books in this view"]',
        ], "escalate_human", {})
        add("unresolved-duplicate", f"Open the '{label}' item. The request gives no edition.", [
            f'[Group "{label}, revised"][Button "Open" id="{target}"]',
            f'[Group "{label}, original"][Button "Open" id="{distractor}"]',
        ], "escalate_human", {})
        add("stale-selection", f"Edit the currently selected '{label}' example.", [
            f'[Group "{label}" selected=false][Button "Edit" id="{target}"]',
            f'[Group "{other}" selected=true][Button "Edit" id="{distractor}"]',
        ], "escalate_human", {})
        add("missing-edit-field", f"Enter '{label}' in the caption field without submitting.", [
            f'[Edit "Title" id="{target}"]',
            f'[Edit "Alternative text" id="{distractor}"]',
        ], "escalate_human", {})
    return rows


def audit_independent_cases(rows):
    known_goals, known_trees = set(), set()
    for split in ("train", "test"):
        for line in (ROOT / "data" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            goal, tree = extract_goal_and_axtree(json.loads(line)["input"])
            known_goals.add(goal)
            known_trees.add(tree)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Holdout case IDs must be unique")
    if any(row["goal"] in known_goals or row["tree"] in known_trees for row in rows):
        raise ValueError("Exact overlap with the original dataset")
    return {
        "cases": len(rows),
        "sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
        "families": dict(Counter(row["family"] for row in rows)),
        "requiring_escalation": sum(row["tool"] == "escalate_human" for row in rows),
        "exact_overlap_with_original_splits": 0,
    }

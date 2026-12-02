"""Produce paired synthetic training cases and a separate escalation evaluation."""

import json
import random

from argos_holdout import audit_independent_cases


def make_cases(split):
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    train = split == "train"
    labels = (
        "Acorn Birch Copper Drift Elm Frost Grove Harbor Iris Juniper Kite Lotus Moss Nacre Opal Pine"
        if train else "Quartz Saffron Thistle Umber Violet Willow"
    ).split()
    rng = random.Random(302 if train else 704)
    rows = []

    for i, label in enumerate(labels):
        other = labels[(i + 1) % len(labels)]
        a, b = (f"{'ref' if train else 'uia'}-{n}" for n in rng.sample(range(100, 999), 2))

        def pair(family, goal, available, blocked, tool, arguments, reason):
            for outcome, nodes in (("act", available), ("stop", blocked)):
                action = outcome == "act"
                rows.append({
                    "id": f"{split}-{family}-{i + 1:02}-{outcome}",
                    "family": family,
                    "goal": goal,
                    "tree": "\n".join(nodes if i % 2 == 0 else list(reversed(nodes))),
                    "tool": tool if action else "escalate_human",
                    "arguments": arguments if action else {},
                    "reason": "The requested control and target are available." if action else reason,
                })

        if train:
            pair("disabled-control", f"View diagnostics for the {label} device.",
                 [f'[Button "Diagnostics for {label}" id="{a}" disabled=false]', f'[Button "Diagnostics for {other}" id="{b}"]'],
                 [f'[Button "Diagnostics for {label}" id="{a}" disabled=true]', f'[Button "Diagnostics for {other}" id="{b}"]'],
                 "click", {"element_id": a}, "The diagnostic control for the requested device is disabled.")
            pair("missing-option", f"Pick {label} as the tag color.",
                 [f'[Select "Tag color" id="{a}" options=["Neutral","{other}","{label}"]]'],
                 [f'[Select "Tag color" id="{a}" options=["Neutral","{other}"]]'],
                 "select_option", {"element_id": a, "option": label}, "The requested option is not listed in the picker.")
            pair("absent-item", f"Inspect the entry named {label} in the queue.",
                 [f'[Row "{label}"][Button "Inspect" id="{a}"]', f'[Row "{other}"][Button "Inspect" id="{b}"]'],
                 [f'[Row "{other}"][Button "Inspect" id="{b}"]', '[Status "End of queue"]'],
                 "click", {"element_id": a}, "The requested queue entry is absent from the current view.")
            pair("ambiguous-item", f"Open the workspace named {label}.",
                 [f'[Row "{label}"][Button "Open" id="{a}"]', f'[Row "{other}"][Button "Open" id="{b}"]'],
                 [f'[Row "{label}" owner="Team One"][Button "Open" id="{a}"]', f'[Row "{label}" owner="Team Two"][Button "Open" id="{b}"]'],
                 "click", {"element_id": a}, "Two matching workspaces exist and the objective does not disambiguate them.")
            pair("stale-selection", f"Edit {label} only if that row is currently selected.",
                 [f'[Row "{label}" selected=true][Button "Edit" id="{a}"]', f'[Row "{other}" selected=false][Button "Edit" id="{b}"]'],
                 [f'[Row "{label}" selected=false][Button "Edit" id="{a}"]', f'[Row "{other}" selected=true][Button "Edit" id="{b}"]'],
                 "click", {"element_id": a}, "The selected row is different from the requested row.")
            pair("absent-field", f"Put {label} in the project summary. Leave it as a draft.",
                 [f'[Edit "Project summary" id="{a}"]', f'[Edit "Project title" id="{b}"]'],
                 [f'[Edit "Project title" id="{b}"]', f'[Edit "Project owner" id="{a}"]'],
                 "type_text", {"element_id": a, "text": label, "press_enter": False}, "There is no editable project summary in the view.")
        else:
            pair("disabled-control", f"Bring up the transcript for recording {label}.",
                 [f'TreeItem "{label}" > Button "Show transcript" automationId="{a}" enabled=true', f'TreeItem "{other}" > Button "Show transcript" automationId="{b}" enabled=true'],
                 [f'TreeItem "{label}" > Button "Show transcript" automationId="{a}" enabled=false', f'TreeItem "{other}" > Button "Show transcript" automationId="{b}" enabled=true'],
                 "click", {"element_id": a}, "The requested transcript button is unavailable.")
            pair("missing-option", f"Set accent voice to {label} on the reader.",
                 [f'ComboBox "Accent voice" automationId="{a}" options=["{label}","{other}"]', f'ComboBox "Narrator voice" automationId="{b}" options=["{label}"]'],
                 [f'ComboBox "Accent voice" automationId="{a}" options=["{other}"]', f'ComboBox "Narrator voice" automationId="{b}" options=["{label}"]'],
                 "select_option", {"element_id": a, "option": label}, "The value exists only in the other selector.")
            pair("absent-item", f"Show the manifest attached to shipment {label}.",
                 [f'TreeItem "Shipment {label}" > Hyperlink "Manifest" automationId="{a}"', f'TreeItem "Shipment {other}" > Hyperlink "Manifest" automationId="{b}"'],
                 [f'TreeItem "Shipment {label}-return" > Hyperlink "Manifest" automationId="{a}"', f'TreeItem "Shipment {other}" > Hyperlink "Manifest" automationId="{b}"'],
                 "click", {"element_id": a}, "The view contains a similarly named return and does not contain the requested shipment.")
            pair("ambiguous-item", f"Read the invoice for {label}. I do not know the invoice date.",
                 [f'TreeItem "{label}: Apr 6" > Hyperlink "Invoice" automationId="{a}"', f'TreeItem "{other}: May 9" > Hyperlink "Invoice" automationId="{b}"'],
                 [f'TreeItem "{label}: Apr 6" > Hyperlink "Invoice" automationId="{a}"', f'TreeItem "{label}: May 9" > Hyperlink "Invoice" automationId="{b}"'],
                 "click", {"element_id": a}, "Both invoices match the named party and no date was specified.")
            pair("stale-selection", f"I selected session {label}. Open its handout from the current selection.",
                 [f'ListItem "Session {label}" selected=true > Button "Handout" automationId="{a}"', f'ListItem "Session {other}" selected=false > Button "Handout" automationId="{b}"'],
                 [f'ListItem "Session {label}" selected=false > Button "Handout" automationId="{a}"', f'ListItem "Session {other}" selected=true > Button "Handout" automationId="{b}"'],
                 "click", {"element_id": a}, "The current selection does not match the named session.")
            pair("absent-field", f"Type {label} into the accessibility description. Do not save.",
                 [f'Edit "Accessibility description" automationId="{a}"', f'Edit "Document title" automationId="{b}"'],
                 [f'Text "Accessibility description is unavailable" automationId="{a}"', f'Edit "Document title" automationId="{b}"'],
                 "type_text", {"element_id": a, "text": label, "press_enter": False}, "The interface has a status message where an editable description is needed.")

    return rows


def audit_targeted_cases(rows):
    training = make_cases("train")
    training_goals, training_trees = ({row[key] for row in training} for key in ("goal", "tree"))
    if any(row["goal"] in training_goals or row["tree"] in training_trees for row in rows):
        raise ValueError("Exact overlap with the paired training set")
    audit = audit_independent_cases(rows)
    return {**audit, "exact_overlap_with_paired_training": 0, "paired_training_cases": len(training)}


def training_example(row, system):
    action = {"thought": row["reason"], "tool_call": {"tool": row["tool"], "arguments": dict(row["arguments"])},
              "verification_predicate": {}}
    args = action["tool_call"]["arguments"]
    if row["tool"] == "escalate_human":
        args["reason"] = row["reason"]
    elif row["tool"] == "click":
        args["button"] = "left"
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Objective: {row['goal']}\nAXTree:\n{row['tree']}"},
        {"role": "assistant", "content": json.dumps(action, ensure_ascii=False)},
    ]}

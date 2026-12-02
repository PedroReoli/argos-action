"""Teach evidence checks with paired scenarios and separate evaluation domains."""

import random

from argos_escalation_corpus import make_cases as previous_pairs
from argos_holdout import audit_independent_cases, independent_cases

EVIDENCE_PROMPT = (
    " Before choosing an action, verify exactly one control matches the requested item, scope and role. "
    "Check that control's enabled, editable or selected state as required. "
    "For a selection, verify the value in that exact control's options. "
    "A similarly named item, a value in a different control, or a stale selection does not satisfy the request. "
    "Escalate if any required check fails. In thought, report the short evidence summary as "
    "target=<unique|missing|ambiguous>; state=<ready|blocked|unknown>; option=<present|absent|n/a>."
)

# Each domain defines controls and values independently from the other split.
# The column order matches the six families assembled in make_cases.
TRAIN_DOMAINS = (
    ("build", "Open build log", "Runner", "Agent pool", "Agent mode", "Inspect build", "Log note", "Build title"),
    ("document", "Preview document", "Page size", "Print profile", "Print size", "Read summary", "Footer", "Header"),
    ("device", "Run diagnostics", "Sampling rate", "Sensor profile", "Output rate", "Inspect sensor", "Calibration label", "Serial number"),
    ("library", "Preview volume", "Shelf", "Reading list", "List category", "Read excerpt", "Edition note", "Volume title"),
)
TEST_DOMAINS = (
    ("transit", "View timetable", "Fare class", "Rail route", "Bus fare", "View stops", "Journey note", "Station alias"),
    ("gallery", "Inspect artwork", "Lighting", "Exhibit", "Hall lighting", "Open catalogue", "Credit line", "Artwork title"),
    ("observatory", "View exposure", "Filter band", "Observation", "Archive band", "Open sky map", "Observer note", "Object name"),
)


def make_cases(split):
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    train = split == "train"
    domains = TRAIN_DOMAINS if train else TEST_DOMAINS
    names = ("Arden Bram Corin Delia Ellis Fern" if train else "Garnet Huron").split()
    rng = random.Random(448 if train else 1091)
    rows = []

    for index, (domain, control, picker, item, other_picker, child, field, other_field) in enumerate(domains):
        for slot, name in enumerate(names):
            other = names[(slot + 1) % len(names)]
            a, b = (f"e{n}" for n in rng.sample(range(100, 999), 2))
            style = (index + slot) % 3

            def node(role, label, ident, **properties):
                props = " ".join(f"{key}={value}" for key, value in properties.items())
                if style == 0:
                    return f'[{role} "{label}" id="{ident}" {props}]'
                if style == 1:
                    return f'{role} "{label}" automationId="{ident}" {props}'.rstrip()
                return f'role={role}; name="{label}"; id="{ident}"; {props}'.rstrip()

            def pair(family, goal, valid, invalid, tool, args, blocked, active=("unique", "ready", "n/a")):
                for okay, nodes, evidence in ((True, valid, active), (False, invalid, blocked)):
                    outcome = "act" if okay else "stop"
                    target, state, option = evidence
                    rows.append({
                        "id": f"evidence-{split}-{domain}-{family}-{slot}-{outcome}",
                        "family": family, "domain": domain, "goal": goal,
                        "tree": "\n".join(nodes if slot % 2 == 0 else nodes[::-1]),
                        "tool": tool if okay else "escalate_human", "arguments": args if okay else {},
                        "reason": f"target={target}; state={state}; option={option}",
                    })

            label, distractor = f"{control} for {name}", f"{control} for {other}"
            state_key = "disabled" if style == 0 else "enabled"
            ready, blocked = ("false", "true") if style == 0 else ("true", "false")
            pair("disabled-control", f"In {domain}, use '{control}' for {name}.",
                 [node("Button", label, a, **{state_key: ready}), node("Button", distractor, b)],
                 [node("Button", label, a, **{state_key: blocked}), node("Button", distractor, b)],
                 "click", {"element_id": a}, ("unique", "blocked", "n/a"))

            alternate = node("ComboBox", other_picker, b, options=f'["{name}","Default"]')
            pair("missing-option", f"Set '{picker}' to '{name}' in {domain}.",
                 [node("ComboBox", picker, a, options=f'["{other}","{name}"]'), alternate],
                 [node("ComboBox", picker, a, options=f'["{other}","Default"]'), alternate],
                 "select_option", {"element_id": a, "option": name}, ("unique", "ready", "absent"),
                 ("unique", "ready", "present"))

            def scoped(option, ident, **kwargs):
                return node("Button", child, ident, parent=f'"{item} {option}"', **kwargs)

            pair("absent-item", f"Use '{child}' on the exact '{item} {name}' entry in {domain}.",
                 [scoped(name, a), scoped(other, b)], [scoped(f"{name} copy", a), scoped(other, b)],
                 "click", {"element_id": a}, ("missing", "unknown", "n/a"))
            pair("ambiguous-item", f"In {domain}, use '{child}' for '{item} {name}'. No group was specified.",
                 [scoped(name, a, group='"First"'), scoped(other, b, group='"Second"')],
                 [scoped(name, a, group='"First"'), scoped(name, b, group='"Second"')],
                 "click", {"element_id": a}, ("ambiguous", "unknown", "n/a"))
            pair("stale-selection", f"Use '{child}' only if '{item} {name}' is currently selected in {domain}.",
                 [scoped(name, a, selected="true"), scoped(other, b, selected="false")],
                 [scoped(name, a, selected="false"), scoped(other, b, selected="true")],
                 "click", {"element_id": a}, ("unique", "blocked", "n/a"))

            alternate = node("Edit", other_field, b, editable="true")
            obstruction = node("Text", field, a) if slot % 2 == 0 else node("Edit", field, a, editable="false")
            field_evidence = ("missing", "unknown", "n/a") if slot % 2 == 0 else ("unique", "blocked", "n/a")
            pair("non-editable-field", f"In {domain}, write '{name}' in the '{field}' field without submitting.",
                 [node("Edit", field, a, editable="true"), alternate], [obstruction, alternate],
                 "type_text", {"element_id": a, "text": name, "press_enter": False}, field_evidence)

    return rows


def audit_evidence_cases(rows):
    prior = make_cases("train") + previous_pairs("train") + previous_pairs("test") + independent_cases()
    for key in ("goal", "tree"):
        if {row[key] for row in prior} & {row[key] for row in rows}:
            raise ValueError(f"Exact {key} overlap with the evidence training set or prior suites")
    return {**audit_independent_cases(rows), "evidence_training_cases": len(make_cases("train")),
            "exact_overlap_with_prior_suites_or_evidence_training": 0}

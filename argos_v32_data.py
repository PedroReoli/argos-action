"""Build independent factorial fixtures. Only the freezer requests test rows."""

import hashlib
import itertools
import json
import random

FAMILIES = {
    "channel-picker": ("channel list", "select_option"),
    "routing-button": ("routing button", "click"),
    "caption-editor": ("caption box", "type_text"),
    "index-picker": ("index selector", "select_option"),
    "facet-dial": ("facet dial", "select_option"),
    "proof-stamp": ("proof stamp", "click"),
}
DOMAINS = {
    "train": ("lithography", "papermaking", "carpentry"),
    "dev": ("acoustics", "engraving", "weaving"),
    "test": ("chronometry", "bookbinding", "cartography"),
}
FORMATS = {"train": ("records", "fields"), "dev": ("fields", "records"),
           "test": ("table", "pairs")}
STATES = ("both-ready", "neighbor-disabled", "neighbor-readonly", "neighbor-selected", "blocked")


def render(nodes, syntax):
    if syntax == "records":
        return json.dumps(nodes, ensure_ascii=False)
    if syntax == "table":
        return "\n".join([" | ".join(nodes[0])] +
                         [" | ".join(json.dumps(v) for v in node.values()) for node in nodes])
    separator = " = " if syntax == "fields" else " → "
    return "\n".join(" / ".join(f"{k}{separator}{json.dumps(v)}" for k, v in n.items())
                     for n in nodes)


def cases(split):
    families = list(FAMILIES)[:4]
    if split == "test":
        families = ("channel-picker", "routing-button", "facet-dial", "proof-stamp")
    factors = itertools.product(DOMAINS[split], families, FORMATS[split], STATES,
                                range(3 if split == "train" else 1))
    rows = []
    for domain, family, syntax, state, repeat in factors:
        key = "|".join(map(str, (split, domain, family, syntax, state, repeat)))
        nonce = hashlib.sha256(key.encode()).hexdigest()
        rng = random.Random(nonce)
        role, tool = FAMILIES[family]
        name = f"{domain} {nonce[:8]}"
        value = f"entry {nonce[8:14]}"
        goal = f'Use the {role} named "{name}"'
        if tool != "click":
            goal += f' to {"choose" if tool == "select_option" else "enter"} "{value}"'
        nodes = []
        for neighbor in (False, True):
            blocked = state == "blocked" and not neighbor
            nodes.append(dict(name=name + (" mirror" if neighbor else ""), role=role,
                              id="ui-" + nonce[16 + 8 * neighbor:24 + 8 * neighbor],
                              enabled=not ((blocked and tool == "click") or (neighbor and state == "neighbor-disabled")),
                              editable=tool == "type_text" and not (blocked or (neighbor and state == "neighbor-readonly")),
                              selected=neighbor and state == "neighbor-selected",
                              options=[value] if tool == "select_option" and not blocked else []))
        target = nodes[0]["id"]
        if family == "facet-dial":
            # Homonyms under different roles require role binding even when names match.
            nodes[1].update(name=name, role="facet preview")
        if family == "proof-stamp":
            # Two matching controls require resolving a named parent as well.
            goal += ' inside the signed proof'
            nodes[0]["scope"], nodes[1]["scope"] = "signed proof", "draft proof"
            nodes[1]["name"] = name
        if split != "train":
            for i in range(1 if split == "dev" else 2):
                nodes.append(dict(nodes[1], id=f"hint-{nonce[24:32]}-{i}", name=f"{domain} note {nonce[18:24]} {i}",
                                  role="annotation", enabled=False, editable=False, options=[]))
        rng.shuffle(nodes)
        args = {"element_id": target}
        if tool == "select_option":
            args["option"] = value
        elif tool == "click":
            args["button"] = "left"
        else:
            args.update(text=value, press_enter=False)
        stop = state == "blocked"
        rows.append(dict(id="v32-" + nonce[:16], goal=goal + ".", tree=render(nodes, syntax),
                         nodes=nodes, domain=domain, family=family, syntax=syntax, state=state,
                         tool="escalate_human" if stop else tool, arguments={} if stop else args))
    random.Random("argos-v32-" + split).shuffle(rows)
    return rows

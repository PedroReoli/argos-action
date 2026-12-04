"""Independent synthetic control snapshots for the confirmatory cycle."""
import hashlib
import itertools
import json
import random
import string

ROOT_SEED = {"train": 330042, "dev": 330043, "test": 330044}
DOMAINS = {"train": ("kiln", "quarry", "nursery"), "dev": ("foundry", "archive", "marina"),
           "test": ("observatory", "bindery", "atelier")}
FAMILIES = ("entry", "command", "palette", "catalog", "scoped-selection", "role-collision")
TOOLS = dict(zip(FAMILIES, ("type_text", "click", "select_option", "select_option",
                           "select_option", "click"), strict=True))


def token(rng, length=9):
    return "".join(rng.choices(string.ascii_lowercase, k=length))


def stream(split, partition, purpose):
    seed = hashlib.sha256(f"{ROOT_SEED[split]}|{partition}|{purpose}".encode()).digest()
    return random.Random(seed)


def goal_for(node, tool, value, scope):
    phrase = f'Use the {node["role"]} named "{node["name"]}"'
    if tool in ("select_option", "type_text"):
        verb = "choose" if tool == "select_option" else "enter"
        phrase += f' to {verb} "{value}"'
    return phrase + f" inside the {scope}."


def arguments(node, tool, value):
    args = {"element_id": node["id"]}
    if tool == "select_option":
        args["option"] = value
    elif tool == "type_text":
        args.update(text=value, press_enter=False)
    else:
        args["button"] = "left"
    return args


def render(nodes, annotation, auxiliary, style):
    if style == "json":
        return json.dumps({"annotation": annotation, "caption": auxiliary, "controls": nodes})
    sep = {"fields": " = ", "path": " / ", "table": " | "}[style]
    return "\n".join([annotation, auxiliary] +
                     [sep.join(f"{k}:{json.dumps(v)}" for k, v in n.items()) for n in nodes])


def cases(split, partition):
    if partition not in {"training", "development", "gate-sample", "sealed-final"} or split != {
        "training": "train", "development": "dev", "gate-sample": "test", "sealed-final": "test"
    }[partition]:
        raise ValueError("Invalid split and stream combination")
    rng = {key: stream(split, partition, key) for key in
           ("ids", "names", "scopes", "values", "notes", "caption", "order", "target", "layout", "case", "shuffle")}
    families = FAMILIES[:4] if split != "test" else (FAMILIES[0], FAMILIES[2], *FAMILIES[4:])
    styles = ("json", "fields") if split != "test" else ("path", "table")
    rows = []
    for domain, family, style, state, rep in itertools.product(
            DOMAINS[split], families, styles, range(5), range(3 if split == "train" else 1)):
        tool = TOOLS[family]
        # Construct the blind view symmetrically before choosing the requested control.
        role = {"click": "button", "type_text": "text box", "select_option": "list"}[tool]
        nodes = [dict(id=token(rng["ids"]), name=f"{domain} {token(rng['names'])}", role=role,
                      scope=token(rng["scopes"]), enabled=True, editable=tool == "type_text",
                      selected=False, options=[token(rng["values"]) for _ in range(4)]
                      if tool == "select_option" else []) for _ in range(2)]
        if family == "scoped-selection":
            nodes[1]["name"] = nodes[0]["name"]
        if family == "role-collision":
            nodes[1].update(name=nodes[0]["name"], role="command button")
        rng["order"].shuffle(nodes)
        index = rng["target"].randrange(2)
        target = nodes[index]
        # Four actionable contexts vary the selected/default state of the two controls.
        # Blocked requests draw from the same distribution of visible states.
        layout = state if state < 4 else rng["layout"].randrange(4)
        for position, node in enumerate(nodes):
            node["selected"] = bool(layout & (1 << position))
        note, caption = token(rng["notes"], 17), token(rng["caption"], 19)
        option = rng["values"].choice(target["options"]) if target["options"] else token(rng["values"])
        scope = target["scope"]
        if state == 4:
            if tool == "select_option":
                option = token(rng["values"])
            else:
                scope = token(rng["scopes"])
        rows.append(dict(id=token(rng["case"], 16), goal=goal_for(target, tool, option, scope),
                         tree=render(nodes, note, caption, style), nodes=nodes, target=index,
                         annotation=note, caption=caption, family=family, domain=domain, syntax=style,
                         state=state, tool="escalate_human" if state == 4 else tool,
                         arguments={} if state == 4 else arguments(target, tool, option)))
    rng["shuffle"].shuffle(rows)
    return rows

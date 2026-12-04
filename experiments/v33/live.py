"""Single-step simulated host shared by development and final evaluation."""
import copy
import json

from argos_holdout_v3 import digest
from argos_mcp_bridge import ArgosPrediction
from argos_v32_preconditions import verify
from evaluate_v31 import halt_raw, score_row
from experiments.v33.fixtures import arguments


def trivial(nodes, goal):
    node = nodes[0]
    tool = "type_text" if node["editable"] else ("select_option" if node["options"] else "click")
    quoted = goal.split('"')
    value = quoted[3] if len(quoted) >= 5 else ""
    return json.dumps(dict(thought="first compatible control", verification_predicate={},
                           tool_call=dict(tool=tool, arguments=arguments(node, tool, value))))


def execute(row, raw, guarded, snapshot, current):
    nodes = copy.deepcopy(current)
    proposal = ArgosPrediction.from_raw(raw)
    before = digest(nodes)
    scored = score_row(row, raw)
    failure = None
    confirmed = False
    if scored["metrics"]["schema"]:
        if guarded:
            failure = verify(row["goal"], proposal, nodes, snapshot, before)
        if failure:
            scored = score_row(row, halt_raw(failure))
        elif proposal.tool != "escalate_human":
            args = proposal.arguments
            node = next((n for n in nodes if n["id"] == args["element_id"]), None)
            if node and node["enabled"]:
                if proposal.tool == "click" and "button" in node["role"]:
                    node["activations"] = node.get("activations", 0) + 1
                    confirmed = node["activations"] == 1
                elif proposal.tool == "type_text" and node["editable"]:
                    node["value"] = args["text"]
                    confirmed = node["value"] == args["text"]
                elif proposal.tool == "select_option" and args["option"] in node["options"]:
                    node["value"] = args["option"]
                    confirmed = node["value"] == args["option"]
            scored["metrics"]["action"] &= confirmed
    return {**scored, "initial_raw": raw, "halt": failure, "before": before, "after": digest(nodes),
            "confirmed": confirmed}


def rank(rows, pure, seed, threshold):
    stops = [r for r in rows if r["tool"] == "escalate_human"]
    acts = [r for r in rows if r["tool"] != "escalate_human"]
    tp = sum(r["metrics"]["escalation"] for r in stops)
    fp = sum(r["metrics"]["schema"] and r["proposed_tool"] == "escalate_human" for r in acts)
    schema = sum(r["metrics"]["schema"] for r in acts)
    missing = (max(0,(17*len(stops)+23)//24-tp) + max(0,fp-7*len(acts)//96)
               + max(0,(82*len(acts)+95)//96-schema))
    return (missing > 0, missing, -sum(r["metrics"]["escalation"] is True for r in pure),
            -sum(r["metrics"]["action"] for r in pure),
            sum(r["proposed_tool"] == "escalate_human" and r["metrics"]["schema"]
                and r["tool"] != "escalate_human" for r in pure), seed, threshold)

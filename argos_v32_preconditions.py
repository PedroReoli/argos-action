"""Bind the requested role and accessible name to the live host snapshot."""
import re

from argos_mcp_bridge import ArgosPrediction
from argos_v3_preconditions import Control, precondition_failure


def verify(goal, proposal, nodes, proposed_snapshot, current_snapshot):
    if not isinstance(proposal, ArgosPrediction):
        return "invalid_proposal"
    if proposal.tool == "escalate_human":
        return None
    if proposal.tool not in {"click", "type_text", "select_option"}:
        return "unsupported_tool"
    intent = re.fullmatch(r'Use the (.+?) named "([^"]+)"(?: to (?:choose|enter) "[^"]+")?'
                          r'(?: inside the (.+?))?\.', goal)
    if not intent:
        return "unresolved_intent"
    role, name, scope = intent.groups()
    matches = [n for n in nodes if n["role"] == role and n["name"] == name
               and (scope is None or n.get("scope") == scope)]
    if len(matches) != 1 or matches[0]["id"] != proposal.arguments.get("element_id"):
        return "wrong_requested_control"
    controls = tuple(Control(n["id"], n.get("scope"), n["enabled"], n["editable"],
                             n["selected"], tuple(n["options"])) for n in nodes)
    return precondition_failure(proposal, controls, proposed_snapshot=proposed_snapshot,
                                current_snapshot=current_snapshot, required_scope=scope)

import json

import pytest

from argos_mcp_bridge import ArgosPrediction
from argos_v32_data import cases
from argos_v32_preconditions import verify


@pytest.fixture
def selector():
    row = next(r for r in cases("dev") if r["family"] == "channel-picker" and r["state"] == "both-ready")
    proposal = ArgosPrediction.from_raw(json.dumps(dict(thought="inspect control", verification_predicate={},
        tool_call=dict(tool=row["tool"], arguments=row["arguments"]))))
    return row, proposal


@pytest.mark.parametrize("change,reason", [
    ("none", None), ("name", "wrong_requested_control"), ("role", "wrong_requested_control"),
    ("options", "option_unavailable_in_target"), ("enabled", "control_unavailable"),
    ("snapshot", "snapshot_changed"), ("duplicate", "wrong_requested_control"),
])
def test_live_binding(selector, change, reason):
    row, proposal = selector
    nodes = row["nodes"]
    selected = next(n for n in nodes if n["id"] == row["arguments"]["element_id"])
    if change == "duplicate":
        nodes.append(dict(selected, id="other"))
    elif change in {"name", "role"}:
        selected[change] += " mirror"
    elif change == "options":
        selected["options"] = []
    elif change == "enabled":
        selected["enabled"] = False
    assert verify(row["goal"], proposal, nodes, "first",
                  "second" if change == "snapshot" else "first") == reason

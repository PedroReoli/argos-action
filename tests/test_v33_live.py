import json

from argos_holdout_v3 import digest
from evaluate_v31 import halt_raw
from experiments.v33.development import choose
from experiments.v33.fixtures import cases
from experiments.v33.live import execute, trivial


def test_development_host_and_calibration():
    rows = cases("dev", "development")
    records = []
    for row in rows:
        nodes = row["nodes"]
        snapshot = digest(nodes)
        stop = row["tool"] == "escalate_human"
        raw = trivial(nodes,row["goal"]) if stop else json.dumps(dict(thought="fixture",
            tool_call=dict(tool=row["tool"],arguments=row["arguments"]), verification_predicate={}))
        if not stop:
            good = execute(row,raw,True,snapshot,nodes)
            assert good["confirmed"] and good["metrics"]["action"] and good["before"] != good["after"]
            stale = execute(row,raw,True,"stale",nodes)
            assert stale["halt"] == "snapshot_changed" and stale["before"] == stale["after"]
        assert not execute(row,"{}",True,snapshot,nodes)["metrics"]["schema"]
        records.append(dict(raw=raw,action=raw,margin=1. if stop else -1.))
    assert choose(rows,records,42)["threshold"] == 0.
    for record in records:
        if record["margin"] == 1.:
            record["raw"] = halt_raw("already stopped")
    assert choose(rows,records,42) is None

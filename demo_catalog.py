"""Serve the fixed, loopback-only Argos catalog demonstration."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from argos_mcp_bridge import ArgosMCPBridge, ArgosPrediction
from benchmark_argos import V1, V1_REV

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "demo/catalog.html"
REPLAY_PAGE = ROOT / "demo/replay.html"
REPORT = ROOT / "docs/results/argos-pilot-explicit.json"
GOAL = "Mostrar apenas as canecas no catálogo."
AXTREE = '[Region "Catálogo fictício"]\n  [Button "Filtrar por Canecas" id="filter-mugs"]'
PROPOSAL = {
    "thought": "O botão de filtro corresponde à categoria solicitada.",
    "tool_call": {"tool": "click", "arguments": {"element_id": "filter-mugs", "button": "left"}},
    "verification_predicate": {"expected_element": "filter-applied", "timeout_ms": 1500},
}


def recorded_action():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report["lora_v1_revision"] != V1_REV:
        raise ValueError("Unexpected adapter revision")
    case = next(row for row in report["runs"]["lora-v1"]["cases"] if row["id"] == "same-name-0")
    prediction = ArgosPrediction.from_raw(case["raw"])
    wire, escalated = ArgosMCPBridge().to_mcp_wire(prediction, ui_context=case["tree"])
    return {
        "case": case["id"],
        "model": V1,
        "revision": V1_REV,
        "goal": case["goal"],
        "tree": case["tree"],
        "raw": case["raw"],
        "wire": wire,
        "escalated": escalated,
    }


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.reply("text/html; charset=utf-8", PAGE.read_bytes())
        elif self.path == "/replay":
            self.reply("text/html; charset=utf-8", REPLAY_PAGE.read_bytes())
        elif self.path == "/recording":
            try:
                data = recorded_action()
            except (OSError, ValueError, KeyError, StopIteration):
                self.send_error(500, "Benchmark recording unavailable")
                return
            self.reply("application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        elif self.path == "/fixture":
            prediction = ArgosPrediction.from_raw(json.dumps(PROPOSAL))
            wire, escalated = ArgosMCPBridge().to_mcp_wire(prediction, ui_context=AXTREE)
            data = {"goal": GOAL, "tree": AXTREE, "proposal": PROPOSAL, "wire": wire, "escalated": escalated}
            self.reply("application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
        else:
            self.send_error(404)

    def reply(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8766), DemoHandler) as server:
        print("Catalog demo: http://127.0.0.1:8766/", flush=True)
        server.serve_forever()

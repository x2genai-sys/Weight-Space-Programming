"""The local (OpenAI-compatible) agent loop against a stub server that returns scripted tool calls in the standard format."""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("ultralytics")
pytest.importorskip("openai")

from bwsp import agents  # noqa: E402
from bwsp import tasks as T  # noqa: E402
from bwsp.run_agent import prepare_work  # noqa: E402

_ORIG_KERNEL_CMD = agents.kernel_cmd

SCRIPT = [
    dict(tool_calls=[dict(id="c1", type="function", function=dict(name="python", arguments=json.dumps(
        dict(code="with torch.no_grad():\n    yc.cls_convs(model)[0].bias[TARGET_IDS[0]] = -3.0\nprint(budget())"))))]),
    dict(tool_calls=[dict(id="c2", type="function", function=dict(name="submit", arguments="{}"))]),
    dict(content="Set one bias."),
]


class Stub(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.seen.append(body)
        step = SCRIPT[min(len(Stub.seen) - 1, len(SCRIPT) - 1)]
        msg = dict(role="assistant", content=step.get("content"), tool_calls=step.get("tool_calls"))
        out = dict(id="x", object="chat.completion", created=0, model="stub-model",
                   choices=[dict(index=0, message=msg, finish_reason="tool_calls" if step.get("tool_calls") else "stop")],
                   usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15))
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_local_loop(tmp_path, monkeypatch):
    from bwsp import data as D

    monkeypatch.setenv("BWSP_KERNEL_DEVICE", "cpu")
    monkeypatch.setattr(agents, "kernel_cmd", lambda work, sandbox=True: _ORIG_KERNEL_CMD(work, False))  # portable: no bwrap
    data = D.make_fake(str(tmp_path / "data"), {"train": 12, "easy": 2, "hard": 2, "hidden": 2})
    from ultralytics.nn.tasks import DetectionModel

    coco = str(tmp_path / "m.pt")
    T.save_start(DetectionModel("yolo11n.yaml", nc=80, verbose=False).float().eval(), [f"c{i}" for i in range(80)], coco)
    cfg = T.Config(data=data, coco_weights=coco, k=2, device="cpu")
    prep = T.prepare("add_coco", cfg)
    work = str(tmp_path / "trial" / "work")
    a = argparse.Namespace(forward_budget=100, max_tool_calls=10, call_timeout=600, model="stub", temperature=0.0,
                           max_tokens=100, max_turns=10, max_tool_chars=4000, session_timeout=600)
    _, prompt = prepare_work(prep, cfg, a, work)

    srv = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    a.base_url = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        res = agents.run_local(prompt, work, a)
    finally:
        srv.shutdown()
    assert res["result"] == "Set one bias." and res["tool_calls"] == 2 and res["model_ids"] == ["stub-model"]
    assert [t["function"]["name"] for t in Stub.seen[0]["tools"]] == ["python", "submit"]
    tool_msgs = [m for m in Stub.seen[2]["messages"] if m["role"] == "tool"]
    assert "forward_used" in tool_msgs[0]["content"] and "saved: 1 tensors changed, 1 numbers changed" in tool_msgs[1]["content"]
    sub, tensors = T.apply_submission(prep.start_model, os.path.join(work, "submission.safetensors"))
    assert len(tensors) == 1 and tensors[0].endswith(".bias")


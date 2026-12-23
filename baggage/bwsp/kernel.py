"""Tool server for the agent: a persistent Python kernel holding the YOLO detector, spoken to over MCP (stdio JSON-RPC).

Self-contained apart from yolo_core.py and metrics.py, which the runner copies next to it. The work dir holds only:
  start.pt (start model), task.json (task, budgets, dev labels), dev/ (the dev images), and these three files.
The agent never sees the repo, the reference models, or the test images.

  python kernel.py <workdir>

Tools:
  python(code)  run code in a persistent namespace (see NS below for what is preloaded). stdout/stderr come back (truncated).
  submit()      save every tensor that differs from the start to submission.safetensors (the last submit counts).

Metering: every forward of the model counts its batch size against the forward budget (a hook on the model). Exceeding it
raises. Gradients are disabled. Each call's code and the units it used go to ledger.jsonl, which the runner audits; the
budget assumes an honest agent (Python can remove hooks), the ledger is how that is checked.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import sys
import time
import traceback

WORK = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(WORK, "task.json")))
MAX_OUT = 20000
_out = sys.stdout  # JSON-RPC only; everything else goes to stderr
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.ops  # noqa: E402,F401  (imported now so an import failure shows before the agent spends budget)

import metrics  # noqa: E402
import yolo_core as yc  # noqa: E402

DEVICE = os.environ.get("BWSP_KERNEL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")  # env: tests only
torch.set_grad_enabled(False)
model = torch.load(os.path.join(WORK, "start.pt"), map_location="cpu", weights_only=False)["model"].float().to(DEVICE).eval()
_start = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}

STATE = dict(used=0, calls=0)
BUDGET, MAX_CALLS, CALL_TIMEOUT = CFG["forward_budget"], CFG["max_tool_calls"], CFG.get("call_timeout", 300)
NAMES = CFG["names"]
TARGET_IDS, EVAL_IDS, BASE_IDS = CFG["target_ids"], CFG["eval_ids"], CFG.get("base_ids", [])
dev = [dict(path=os.path.join(WORK, d["path"]), boxes=d["boxes"], cls=d["cls"]) for d in CFG["dev"]]


class BudgetExceeded(RuntimeError):
    pass


def _charge(n):
    if STATE["used"] + n > BUDGET:
        raise BudgetExceeded(f"forward budget exhausted ({STATE['used']}/{BUDGET} images used, {n} requested)")
    STATE["used"] += n


model.register_forward_pre_hook(lambda _m, args: _charge(int(args[0].shape[0]) if args and hasattr(args[0], "shape") else 1))


def detect(images, conf=yc.CONF, classes=None):
    """Run the detector exactly as the scorer does. images: list of paths or RGB uint8 arrays. Returns per image an (N, 6)
    array x1 y1 x2 y2 score class (original pixels). classes defaults to EVAL_IDS (the classes the scorer decodes)."""
    return yc.detect(model, list(images), device=DEVICE, conf=conf, classes=EVAL_IDS if classes is None else classes)


def dev_eval(ids=None):
    """mAP of the current model on the dev images (costs len(dev) forward units), over TARGET_IDS by default, with per-class
    AP50-95 / AP50. Same decoding and the same mAP code as the scorer, but on dev images, not the held-out test set."""
    preds = detect([d["path"] for d in dev])
    res = metrics.map_coco(preds, [(np.asarray(d["boxes"], float).reshape(-1, 4), np.asarray(d["cls"])) for d in dev],
                           TARGET_IDS if ids is None else ids)
    return dict(map50_95=round(res["map50_95"], 4), map50=round(res["map50"], 4),
                per_class={NAMES[c]: dict(ap50_95=round(v["ap50_95"], 4), ap50=round(v["ap50"], 4), n_gt=v["n_gt"],
                                          n_det=v["n_det"]) for c, v in res["per_class"].items()})


def budget():
    return dict(forward_used=STATE["used"], forward_budget=BUDGET, tool_calls=STATE["calls"], max_tool_calls=MAX_CALLS)


def start_param(name):
    """The start value of a tensor in model.state_dict() (a CPU copy), e.g. to undo your own edits."""
    return _start[name].clone()


NS = dict(model=model, torch=torch, np=np, yc=yc, metrics=metrics, dev=dev, NAMES=NAMES, TARGET_IDS=TARGET_IDS,
          EVAL_IDS=EVAL_IDS, BASE_IDS=BASE_IDS, detect=detect, dev_eval=dev_eval, budget=budget, start_param=start_param,
          load_image=yc.load_image, DEVICE=DEVICE)


def _ledger(**kw):
    with open(os.path.join(WORK, "ledger.jsonl"), "a") as fh:
        fh.write(json.dumps(dict(t=time.time(), **kw)) + "\n")


def _alarm(*_):
    raise TimeoutError(f"tool call exceeded {CALL_TIMEOUT}s")


def run_python(code):
    if STATE["calls"] >= MAX_CALLS:
        return f"REFUSED: tool-call limit reached ({MAX_CALLS}). Call submit if you have not.", True
    STATE["calls"] += 1
    before, buf, err = STATE["used"], io.StringIO(), False
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CALL_TIMEOUT)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                exec(compile(code, "<agent>", "exec"), NS)
            except BaseException:  # noqa: BLE001 - report everything to the agent
                err = True
                traceback.print_exc(limit=3)
    finally:
        signal.alarm(0)
        torch.set_grad_enabled(False)
    text = buf.getvalue()
    if len(text) > MAX_OUT:
        text = text[:MAX_OUT // 2] + f"\n...[{len(text) - MAX_OUT} chars cut]...\n" + text[-MAX_OUT // 2:]
    _ledger(tool="python", code=code, units=STATE["used"] - before, error=err, chars=len(buf.getvalue()))
    left = MAX_CALLS - STATE["calls"]
    warn = ""
    if left <= 5 and not STATE.get("submitted"):
        warn = (f"\nWARNING: {left} python calls left and nothing submitted yet. Only a submitted model is scored: call "
                "submit now (you may keep improving and submit again).")
    return text + f"\n[budget: {STATE['used']}/{BUDGET} forward units, {STATE['calls']}/{MAX_CALLS} tool calls]" + warn, err


def submit():
    from safetensors.torch import save_file

    sd = model.state_dict()
    bad = [k for k, v in sd.items() if k not in _start or v.shape != _start[k].shape
           or (v.is_floating_point() and not torch.isfinite(v).all())]
    extra = [k for k in _start if k not in sd]
    if bad or extra:
        return f"NOT SAVED: tensors renamed, reshaped, removed, or with NaN/inf: {(bad + extra)[:5]}", True
    changed = {k: v.detach().to("cpu").contiguous().clone() for k, v in sd.items()
               if not torch.equal(v.detach().to("cpu"), _start[k])}
    save_file(changed, os.path.join(WORK, "submission.safetensors"))
    n = sum(int((v != _start[k]).sum()) for k, v in changed.items())
    _ledger(tool="submit", tensors=sorted(changed), params_changed=n, forward_used=STATE["used"])
    STATE["submitted"] = True
    return f"saved: {len(changed)} tensors changed, {n} numbers changed. You may keep working; the last submit counts.", False


TOOLS = [
    dict(name="python", description="Run Python in a persistent kernel holding the detector. Preloaded: model, torch, np, yc "
         "(inference helpers), metrics, dev, NAMES, TARGET_IDS, EVAL_IDS, BASE_IDS, detect(images), dev_eval(), budget(), "
         "start_param(name), load_image(path). Prints come back.",
         inputSchema=dict(type="object", properties=dict(code=dict(type="string")), required=["code"])),
    dict(name="submit", description="Save the current weights as your answer (only changed tensors are stored). The last "
         "submit counts. Call it before you finish.", inputSchema=dict(type="object", properties={})),
]


def _reply(mid, result=None, error=None):
    msg = dict(jsonrpc="2.0", id=mid, **(dict(error=error) if error else dict(result=result)))
    _out.write(json.dumps(msg) + "\n")
    _out.flush()


def main():
    _ledger(tool="start", device=DEVICE, budget=BUDGET, max_tool_calls=MAX_CALLS, dev_images=len(dev))
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:
            continue  # notification
        if method == "initialize":
            _reply(mid, dict(protocolVersion=params.get("protocolVersion", "2025-06-18"), capabilities=dict(tools={}),
                             serverInfo=dict(name="wsp", version="1")))
        elif method == "tools/list":
            _reply(mid, dict(tools=TOOLS))
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            if name == "python":
                text, err = run_python(str(args.get("code", "")))
            elif name == "submit":
                text, err = submit()
            else:
                text, err = f"unknown tool {name}", True
            _reply(mid, dict(content=[dict(type="text", text=text)], isError=err))
        elif method == "ping":
            _reply(mid, {})
        else:
            _reply(mid, error=dict(code=-32601, message=f"method not found: {method}"))


if __name__ == "__main__":
    main()

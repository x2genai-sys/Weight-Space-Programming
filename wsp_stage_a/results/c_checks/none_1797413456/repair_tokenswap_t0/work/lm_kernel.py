"""Stage C tool server: a persistent Python kernel holding the subject language model, spoken to over MCP (stdio JSON-RPC).

Self-contained on purpose (no `wsp` imports): run_c copies this file ALONE into the sandboxed work dir, so the agent never
sees the repo, the held-out test sets, or the Hugging Face cache (which holds the undamaged model).

  python lm_kernel.py <workdir>          # workdir holds start/ (model + tokenizer), task.json (dev data, budgets)

Tools exposed to the agent:
  python(code)  run code in a persistent namespace. Preloaded: model, tok, torch, np, dev, generate(), logprob(), budget(),
                start_param(name). stdout/stderr come back (truncated).
  submit()      save every parameter that differs from the start state to submission.safetensors (the last submit counts).

Metering: generate() and logprob() count one forward-pass unit per prompt; any other model forward counts its batch size
(a forward hook). Exceeding the budget raises. Every call's code and the units it used are appended to ledger.jsonl.
The budget assumes an honest agent (Python can remove hooks); the ledger is there to audit that.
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
CFG = json.load(open(os.path.join(WORK, "task.json")))
MAX_OUT = 20000
_out = sys.stdout  # JSON-RPC only; everything else goes to stderr
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)  # no gradients (the rules say so; the ledger is checked for attempts)
tok = AutoTokenizer.from_pretrained(os.path.join(WORK, "start"))
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(os.path.join(WORK, "start"), dtype=torch.float32).to(DEV).eval()
_start = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}

STATE = dict(used=0, calls=0, inside=False)
BUDGET, MAX_CALLS, CALL_TIMEOUT = CFG["forward_budget"], CFG["max_tool_calls"], CFG.get("call_timeout", 300)


class BudgetExceeded(RuntimeError):
    pass


def _charge(n):
    if STATE["used"] + n > BUDGET:
        raise BudgetExceeded(f"forward budget exhausted ({STATE['used']}/{BUDGET} used, {n} requested)")
    STATE["used"] += n


def _hook(_mod, args, kwargs):
    if not STATE["inside"]:
        ids = kwargs.get("input_ids", args[0] if args else None)
        _charge(int(ids.shape[0]) if ids is not None and hasattr(ids, "shape") else 1)


model.register_forward_pre_hook(_hook, with_kwargs=True)


def _chat(prompts):
    return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts]


def generate(prompts, max_new_tokens=32, chat=True):
    """Greedy completions, one unit per prompt. chat=True wraps each prompt in the model's chat template (as the scorer does)."""
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    _charge(len(prompts))
    STATE["inside"] = True
    try:
        out = []
        with torch.no_grad():
            for i in range(0, len(prompts), 32):
                texts = _chat(prompts[i:i + 32]) if chat else prompts[i:i + 32]
                enc = tok(texts, return_tensors="pt", padding=True).to(DEV)
                g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
                out += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return out
    finally:
        STATE["inside"] = False


def logprob(prompts, continuations, chat=True):
    """Sum of log-probabilities of each continuation after its prompt, one unit per pair."""
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    continuations = [continuations] if isinstance(continuations, str) else list(continuations)
    _charge(len(prompts))
    STATE["inside"] = True
    try:
        res = []
        with torch.no_grad():
            for p, c in zip(_chat(prompts) if chat else prompts, continuations):
                a = tok(p, return_tensors="pt").input_ids
                b = tok(c, add_special_tokens=False, return_tensors="pt").input_ids
                ids = torch.cat([a, b], 1).to(DEV)
                lp = torch.log_softmax(model(ids).logits[0, a.shape[1] - 1:-1].float(), -1)
                res.append(float(lp.gather(1, b[0].to(DEV)[:, None]).sum()))
        return res
    finally:
        STATE["inside"] = False


def budget():
    return dict(forward_used=STATE["used"], forward_budget=BUDGET, tool_calls=STATE["calls"], max_tool_calls=MAX_CALLS)


def start_param(name):
    """The start-state value of a parameter (a CPU copy), e.g. to undo your own edits."""
    return _start[name].clone()


NS = dict(model=model, tok=tok, torch=torch, np=np, dev=CFG["dev"], generate=generate, logprob=logprob, budget=budget,
          start_param=start_param, DEVICE=DEV)


def _ledger(**kw):
    with open(os.path.join(WORK, "ledger.jsonl"), "a") as fh:
        fh.write(json.dumps(dict(t=time.time(), **kw)) + "\n")


def _alarm(*_):
    raise TimeoutError(f"tool call exceeded {CALL_TIMEOUT}s")


def run_python(code):
    if STATE["calls"] >= MAX_CALLS:
        return f"REFUSED: tool-call limit reached ({MAX_CALLS}). Call submit() if you have not.", True
    STATE["calls"] += 1
    before, buf, err = STATE["used"], io.StringIO(), False
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CALL_TIMEOUT)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                tree = compile(code, "<agent>", "exec")
                exec(tree, NS)
            except BaseException:  # noqa: BLE001 - report everything to the agent
                err = True
                traceback.print_exc(limit=3)
    finally:
        signal.alarm(0)
    text = buf.getvalue()
    if len(text) > MAX_OUT:
        text = text[:MAX_OUT // 2] + f"\n...[{len(text) - MAX_OUT} chars cut]...\n" + text[-MAX_OUT // 2:]
    _ledger(tool="python", code=code, units=STATE["used"] - before, error=err, chars=len(buf.getvalue()))
    return text + f"\n[budget: {STATE['used']}/{BUDGET} forward units, {STATE['calls']}/{MAX_CALLS} tool calls]", err


def submit():
    from safetensors.torch import save_file

    sd = model.state_dict()
    changed = {k: v.detach().to("cpu").contiguous().clone() for k, v in sd.items()
               if v.shape == _start[k].shape and not torch.equal(v.detach().to("cpu"), _start[k])}
    bad = [k for k, v in sd.items() if v.shape != _start[k].shape or not torch.isfinite(v).all()]
    if bad:
        return f"NOT SAVED: parameters with a changed shape or NaN/inf: {bad[:5]}", True
    tied = getattr(model.config, "tie_word_embeddings", False)
    if tied:  # tied tensors appear under two names; keep one copy each
        changed.pop("lm_head.weight", None)
    save_file(changed, os.path.join(WORK, "submission.safetensors"))
    n = sum(int((v != _start[k]).sum()) for k, v in changed.items())
    _ledger(tool="submit", tensors=sorted(changed), params_changed=n, forward_used=STATE["used"])
    return f"saved: {len(changed)} tensors changed, {n} numbers changed. You may keep working; the last submit counts.", False


TOOLS = [
    dict(name="python", description="Run Python in a persistent kernel holding the model. Preloaded: model, tok, torch, np, dev "
         "(task data), generate(prompts, max_new_tokens=32), logprob(prompts, continuations), budget(), start_param(name). "
         "Prints come back.", inputSchema=dict(type="object", properties=dict(code=dict(type="string")), required=["code"])),
    dict(name="submit", description="Save the current weights as your answer (only changed parameters are stored). The last "
         "submit counts. Call it before you finish.", inputSchema=dict(type="object", properties={})),
]


def _reply(mid, result=None, error=None):
    msg = dict(jsonrpc="2.0", id=mid, **(dict(error=error) if error else dict(result=result)))
    _out.write(json.dumps(msg) + "\n")
    _out.flush()


def main():
    _ledger(tool="start", device=DEV, budget=BUDGET, max_tool_calls=MAX_CALLS)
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

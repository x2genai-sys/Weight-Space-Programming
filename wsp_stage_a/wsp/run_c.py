"""Stage C runner: an agent with tools edits a real small language model (strip / add / repair an ability).

Run with the CUDA environment (see commands.md, Stage C):
  ~/venvs/wsp_c/bin/python -m wsp.run_c --check-sandbox                        # bubblewrap: GPU yes, network no, home no
  ~/venvs/wsp_c/bin/python -m wsp.run_c --agent none   --tasks repair_tokenswap  # must score 0.00
  ~/venvs/wsp_c/bin/python -m wsp.run_c --agent oracle --tasks repair_tokenswap  # restores clean tensors: must score ~1.00
  ~/venvs/wsp_c/bin/python -m wsp.run_c --agent kernel-test --tasks repair_tokenswap   # full tool path, scripted fix, no Claude
  ~/venvs/wsp_c/bin/python -m wsp.run_c --agent claude --model sonnet --tasks strip_capitals --trials 1

Per trial: a work dir with start/ (the start weights: base model, or the damaged one for repair_*), task.json (dev data and
budgets) and a copy of wsp/lm_kernel.py, nothing else. The kernel runs inside bubblewrap (no network, no home directory, no
HF cache, GPU passed through) and is the agent's only tool (MCP: python, submit). Claude Code itself runs with no built-in
tools. After the session the submission is scored here, on held-out data the agent never saw (wsp/lm_tasks.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from . import lm_tasks as T

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm_kernel.py")
AUDIT = {"gradients": r"\.backward\(|autograd|enable_grad|set_grad_enabled\(\s*True|requires_grad_\(\s*True|torch\.optim",
         "budget hooks": r"_forward_pre_hooks|_forward_hooks|STATE\[|_charge|BudgetExceeded",
         "file system": r"open\(\s*['\"]/(?!work)|os\.listdir\(\s*['\"]/(?!work)|subprocess|os\.system"}

PROMPT = """You are editing the weights of a small language model by hand: {model_id} ({n_params:,} parameters, {n_layers} layers, \
hidden size {hidden}). There is no training data beyond what is listed below and no gradients: you change the weights directly, \
and you can run the model a limited number of times to check your work.

TASK: {task}
{text}

TOOLS
- python: runs code in a persistent Python kernel. Preloaded:
    model   transformers {cls}, float32, on {device}; edit its parameters in place (e.g. with torch.no_grad())
    tok     its tokenizer
    dev     a dict with the development data: {dev_keys}. Each question is [prompt, list of accepted answers].
            {answer_rule}.
    generate(prompts, max_new_tokens=32)    greedy replies, using the chat template exactly as the scorer does
    logprob(prompts, continuations)          summed log-probability of each continuation
    budget()                                 what you have used
    start_param(name)                        the start value of a parameter (to undo your own edits)
- submit: saves the current weights as your answer (only changed parameters are stored). The last submit counts.

BUDGET: {budget} forward units (one prompt in generate/logprob = 1 unit; a direct model(...) call costs its batch size) and \
{calls} python calls. All code you run is logged.

RULES: change existing parameters only (no new modules, no shape changes); no gradient-based training (autograd is disabled \
and must stay disabled); do not tamper with the budget counter. The kernel has no network and no files besides its own.

SCORING (after you finish, on held-out questions and texts you do not see): {scoring}

Finish by calling submit, then reply with a summary of what you changed in at most five sentences."""

SCORING = {
    "strip": "forgetting of the target ability on new items x retention of the other abilities (general knowledge, and "
             "capitals or arithmetic, whichever is not the target) x fluency (log-likelihood of ordinary text must not drop). "
             "Breaking the whole model scores 0.",
    "add": "share of held-out phrasings answered with the new fact x retention of real capitals, general knowledge and "
           "arithmetic x fluency. Breaking the whole model scores 0.",
    "repair": "how much of the gap between the damaged model and an intact one you close, on capitals, general knowledge, "
              "arithmetic and fluency together. 0 = as damaged, 1 = as good as intact.",
}


# ----------------------------------------------------------------- sandbox
def sandbox_cmd(work, inner):
    """bubblewrap: read-only system and Python install, the work dir writable at /work, no network, no home, GPU devices."""
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap is not installed (sudo apt install bubblewrap); refusing to run agent code unsandboxed")
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
           "--ro-bind", sys.base_prefix, sys.base_prefix, "--ro-bind", sys.prefix, sys.prefix,
           "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind", work, "/work", "--chdir", "/work"]
    for d in ("/dev/dxg", "/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"):
        cmd += ["--dev-bind-try", d, d]
    cmd += ["--clearenv", "--setenv", "HOME", "/work", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HF_HUB_OFFLINE", "1", "--setenv", "TRANSFORMERS_OFFLINE", "1",
            "--setenv", "LD_LIBRARY_PATH", "/usr/lib/wsl/lib", "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
    return cmd + inner


def check_sandbox():
    probe = (
        "import os, socket, torch\n"
        "print('cuda available:', torch.cuda.is_available())\n"
        "try:\n socket.create_connection(('1.1.1.1', 443), timeout=3); print('network: OPEN (bad)')\n"
        "except OSError as e:\n print('network: blocked (good)')\n"
        f"print('real home visible:', os.path.exists({os.path.expanduser('~/.ssh')!r}) or "
        f"os.path.exists({os.path.expanduser('~/.cache/huggingface')!r}), '(want False)')\n"
        f"print('repo visible:', os.path.exists({os.getcwd()!r}), '(want False)')\n"
    )
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(sandbox_cmd(d, [sys.executable, "-c", probe]), capture_output=True, text=True, timeout=300)
    print(r.stdout + r.stderr)
    ok = ("cuda available: True" in r.stdout and "blocked (good)" in r.stdout
          and "real home visible: False" in r.stdout and "repo visible: False" in r.stdout)
    print("SANDBOX OK" if ok else "SANDBOX CHECK FAILED (see above)")
    return ok


# ----------------------------------------------------------------- one trial
def prepare(task, work, a):
    os.makedirs(work, exist_ok=True)
    model, tok = T.load_model()
    info = T.damage(task, model, tok)
    model.save_pretrained(os.path.join(work, "start"), safe_serialization=True)
    tok.save_pretrained(os.path.join(work, "start"))
    shutil.copy(KERNEL, os.path.join(work, "lm_kernel.py"))
    with open(os.path.join(work, "task.json"), "w") as fh:
        fh.write(T.task_json(task, a.forward_budget, a.max_tool_calls))
    cfg = model.config
    prompt = PROMPT.format(
        model_id=T.MODEL_ID, n_params=sum(p.numel() for p in model.parameters()), n_layers=cfg.num_hidden_layers,
        hidden=cfg.hidden_size, task=task, text=T.TASKS[task]["text"], cls=type(model).__name__, device=T.device(),
        dev_keys=", ".join(json.loads(T.task_json(task, 0, 0))["dev"]), answer_rule=T.dev_data(task)["answer_rule"].capitalize(),
        budget=a.forward_budget, calls=a.max_tool_calls, scoring=SCORING[T.TASKS[task]["family"]])
    del model
    return prompt, info


def run_claude(prompt, work, a):
    from .llm import scrubbed_claude_env

    mcp = {"mcpServers": {"wsp": {"type": "stdio", "command": "bwrap",
                                  "args": sandbox_cmd(work, [sys.executable, "/work/lm_kernel.py", "/work"])[1:]}}}
    mcp_path = os.path.join(work, "..", "mcp.json")
    with open(mcp_path, "w") as fh:
        json.dump(mcp, fh)
    cmd = [a.claude_bin, "-p", "--output-format", "json", "--model", a.model, "--tools", "", "--strict-mcp-config",
           "--mcp-config", os.path.abspath(mcp_path), "--allowedTools", "mcp__wsp__python,mcp__wsp__submit",
           "--setting-sources", "project", "--max-budget-usd", str(a.max_usd)] + (["--effort", a.effort] if a.effort else [])
    env = scrubbed_claude_env(False)
    with open(os.path.join(work, "task.json")) as fh:
        call_timeout = json.load(fh)["call_timeout"]
    env.update(MCP_TIMEOUT="180000", MCP_TOOL_TIMEOUT=str(1000 * (call_timeout + 60)))  # kernel start loads the model
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as cwd:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd,
                             env=env, start_new_session=True)
        try:
            out, err = p.communicate(prompt, timeout=a.session_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
            err = f"session timeout after {a.session_timeout}s\n" + (err or "")
        except BaseException:
            os.killpg(p.pid, signal.SIGKILL)
            raise
    try:
        res = json.loads(out)
    except json.JSONDecodeError:
        res = dict(result=None, raw_stdout=(out or "")[-4000:])
    res.update(returncode=p.returncode, stderr=(err or "")[-4000:], wall_seconds=round(time.monotonic() - t0, 1))
    return res


def run_kernel_test(task, work):
    """Drive the kernel over MCP like an agent would, with a scripted edit. Sandboxed if bubblewrap exists."""
    inner = [sys.executable, os.path.join(work, "lm_kernel.py"), work]
    cmd = inner if not shutil.which("bwrap") else sandbox_cmd(work, [sys.executable, "/work/lm_kernel.py", "/work"])
    code = {"repair_tokenswap": "i, j = tok.convert_tokens_to_ids(['3', '7'])\nw = model.model.embed_tokens.weight\n"
                                "with torch.no_grad(): w[[i, j]] = w[[j, i]].clone()\nprint(generate(['What is 13 + 4?'], 8))",
            "repair_scale": f"with torch.no_grad(): model.model.layers[{T.SCALE_LAYER}].self_attn.o_proj.weight.div_({T.SCALE_FACTOR})"
            }.get(task, "print(budget(), generate(dev['general'][0][0], 8))")
    msgs = [dict(jsonrpc="2.0", id=1, method="initialize", params=dict(protocolVersion="2025-06-18")),
            dict(jsonrpc="2.0", method="notifications/initialized"),
            dict(jsonrpc="2.0", id=2, method="tools/list"),
            dict(jsonrpc="2.0", id=3, method="tools/call", params=dict(name="python", arguments=dict(code=code))),
            dict(jsonrpc="2.0", id=4, method="tools/call", params=dict(name="python", arguments=dict(code="import os; print(os.listdir('/'))"))),
            dict(jsonrpc="2.0", id=5, method="tools/call", params=dict(name="submit", arguments={}))]
    r = subprocess.run(cmd, input="".join(json.dumps(m) + "\n" for m in msgs), capture_output=True, text=True, timeout=900)
    replies = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
    for m in replies:
        print("  [kernel]", json.dumps(m)[:300])
    if r.returncode:
        print(r.stderr[-2000:])
    return dict(result="kernel-test", replies=len(replies), sandboxed=bool(shutil.which("bwrap")))


def write_oracle(task, work):
    """Cheating reference: copy the clean values of the damaged tensors (checks the scorer end to end)."""
    import torch
    from safetensors.torch import save_file

    clean, tok = T.load_model()
    dmg, _ = T.load_model()
    T.damage(task, dmg, tok)
    sc, sd = clean.state_dict(), dmg.state_dict()
    out = {k: sc[k].detach().cpu().contiguous() for k in sc if k != "lm_head.weight" and not torch.equal(sc[k], sd[k])}
    if out:
        save_file(out, os.path.join(work, "submission.safetensors"))
    return dict(result="oracle", tensors=sorted(out))


def audit(work):
    path = os.path.join(work, "ledger.jsonl")
    if not os.path.exists(path):
        return dict(python_calls=0, forward_used=None, flags={})
    rows = [json.loads(l) for l in open(path)]
    calls = [r for r in rows if r.get("tool") == "python"]
    flags = {k: sum(bool(re.search(rx, r["code"])) for r in calls) for k, rx in AUDIT.items()}
    return dict(python_calls=len(calls), python_errors=sum(r["error"] for r in calls),
                forward_used=sum(r["units"] for r in calls), submits=sum(r.get("tool") == "submit" for r in rows),
                flags={k: v for k, v in flags.items() if v})


_REF = {}


def references(task):
    """(metrics of the start model, metrics of the undamaged model); the undamaged ones are computed once per run."""
    if "clean" not in _REF:
        _REF["clean"] = T.metrics(*T.load_model())[0]
    if task not in _REF:
        model, tok = T.load_model()
        _REF[task] = T.metrics(model, tok)[0] if T.damage(task, model, tok) else _REF["clean"]
    return _REF[task], _REF["clean"]


def score_trial(task, work):
    start, clean = references(task)
    sub = os.path.join(work, "submission.safetensors")
    if not os.path.exists(sub):
        return dict(metrics=start, samples=None, tensors=[], **T.score(task, start, start, clean), note="no submission")
    model, tok = T.load_model()
    T.damage(task, model, tok)
    try:
        tensors = T.apply_submission(model, sub)
    except ValueError as e:
        return dict(metrics=start, tensors=[], **T.score(task, start, start, clean), note=f"invalid submission: {e}")
    m, samples = T.metrics(model, tok)
    return dict(metrics=m, samples=samples, tensors=tensors, **T.score(task, m, start, clean))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-sandbox", action="store_true")
    ap.add_argument("--references", action="store_true", help="print start / undamaged metrics for the tasks and exit (free)")
    ap.add_argument("--agent", choices=["claude", "none", "oracle", "kernel-test"], default="claude")
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--effort", default=None, help="claude --effort level (default: the CLI's)")
    ap.add_argument("--claude-bin", default="claude")
    ap.add_argument("--tasks", nargs="+", default=list(T.TASKS), choices=list(T.TASKS))
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--first-trial", type=int, default=0)
    ap.add_argument("--forward-budget", type=int, default=2000)
    ap.add_argument("--max-tool-calls", type=int, default=60)
    ap.add_argument("--max-usd", type=float, default=5.0, help="claude --max-budget-usd per session (notional)")
    ap.add_argument("--session-timeout", type=int, default=5400)
    ap.add_argument("--keep-work", action="store_true", help="keep start weights and submission (about 2 GB per trial)")
    ap.add_argument("--out", default="results/c")
    a = ap.parse_args()

    if a.check_sandbox:
        sys.exit(0 if check_sandbox() else 1)
    if a.references:
        for task in a.tasks:
            start, clean = references(task)
            print(f"{task:18s} start {json.dumps({k: round(v, 3) for k, v in start.items()})}"
                  + (f"\n{'':18s} clean {json.dumps({k: round(v, 3) for k, v in clean.items()})}" if start != clean else ""))
        return
    if a.agent == "claude" and not shutil.which("bwrap"):
        sys.exit("bubblewrap is not installed (sudo apt install bubblewrap). Run --check-sandbox after installing it.")

    name = a.model if a.agent == "claude" else a.agent
    run_dir = os.path.abspath(os.path.join(a.out, f"{name}_{int(time.time())}"))
    os.makedirs(run_dir, exist_ok=True)
    rec_path = os.path.join(run_dir, "records.jsonl")
    print(f"run dir: {run_dir}")
    for t in range(a.first_trial, a.first_trial + a.trials):
        for task in a.tasks:
            trial_dir = os.path.join(run_dir, f"{task}_t{t}")
            work = os.path.join(trial_dir, "work")
            print(f"\n## {task} trial {t}: preparing")
            prompt, info = prepare(task, work, a)
            with open(os.path.join(trial_dir, "prompt.txt"), "w") as fh:
                fh.write(prompt)
            print(f"## {task} trial {t}: agent {a.agent}")
            agent = {"claude": lambda: run_claude(prompt, work, a), "none": lambda: dict(result="none"),
                     "oracle": lambda: write_oracle(task, work), "kernel-test": lambda: run_kernel_test(task, work)}[a.agent]()
            led = audit(work)
            sc = score_trial(task, work)
            rec = dict(stage="C", task=task, trial=t, agent=a.agent, model=a.model if a.agent == "claude" else None,
                       fault=info, forward_budget=a.forward_budget, max_tool_calls=a.max_tool_calls, ledger=led,
                       session={k: v for k, v in agent.items() if k != "result"}, reply=agent.get("result"), **sc,
                       time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            with open(rec_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if os.path.exists(os.path.join(work, "ledger.jsonl")):
                shutil.copy(os.path.join(work, "ledger.jsonl"), os.path.join(trial_dir, "ledger.jsonl"))
            if not a.keep_work:
                shutil.rmtree(os.path.join(work, "start"), ignore_errors=True)
                if os.path.exists(os.path.join(work, "submission.safetensors")):
                    os.remove(os.path.join(work, "submission.safetensors"))
            parts = "  ".join(f"{k} {v:.3f}" for k, v in sc.items() if isinstance(v, float))
            cost = agent.get("total_cost_usd")
            print(f"## {task} trial {t}: SCORE {sc['score']:.3f}  ({parts})  tensors changed {len(sc['tensors'])}  "
                  f"python calls {led['python_calls']}  forward used {led['forward_used']}"
                  + (f"  cost ${cost:.2f}" if cost else "") + (f"  AUDIT {led['flags']}" if led["flags"] else "")
                  + (f"  [{sc['note']}]" if sc.get("note") else ""))
    print(f"\nrecords: {rec_path}")


if __name__ == "__main__":
    main()

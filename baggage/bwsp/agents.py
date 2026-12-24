"""Programmer agents for the agent tasks. All of them reach the detector only through the sandboxed kernel (MCP over stdio).

  claude   `claude -p` + the kernel as its only MCP server; built-in tools off; subscription login (see llm.claude_env)
  codex    `codex exec` + the kernel as its MCP server; isolated CODEX_HOME, model_provider openai (ChatGPT login), its own
           shell tool and other extras off (llm.codex_base_cmd). Any shell command it still runs is recorded
           (`codex_commands`); it would run read-only in an empty temp dir that holds nothing of the task.
  local    our own tool-calling loop against an OpenAI-compatible server (llama.cpp `llama-server --jinja`)
  scripted fixed Python code sent through the same MCP path (no LLM): the `imprint` baseline and the plumbing test
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from .llm import Timeout, claude_env, codex_base_cmd, codex_env, make_codex_home, parse_codex_events, run_killable

GPU_DEVICES = ("/dev/dxg", "/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset")


def sandbox_cmd(work: str, inner: list, die_with_parent: bool = True) -> list:
    """bubblewrap: read-only system and Python install, the work dir writable at /work, no network, no home, GPU devices.

    die_with_parent must be False when a multi-threaded program starts the sandbox (Codex): Linux sends the parent-death signal
    when the *thread* that forked exits, and Codex starts MCP servers from short-lived worker threads, so the kernel was killed
    seconds into every Codex run ("Transport closed"). Without it the kernel still ends when its stdin closes."""
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap is not installed (sudo apt install bubblewrap); refusing to run agent code unsandboxed")
    cmd = ["bwrap", "--unshare-all", *(["--die-with-parent"] if die_with_parent else []), "--new-session",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
           "--ro-bind", sys.base_prefix, sys.base_prefix, "--ro-bind", sys.prefix, sys.prefix,
           "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind", work, "/work", "--chdir", "/work"]
    for d in GPU_DEVICES:
        cmd += ["--dev-bind-try", d, d]
    cmd += ["--clearenv", "--setenv", "HOME", "/work", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "LD_LIBRARY_PATH", "/usr/lib/wsl/lib", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "YOLO_CONFIG_DIR", "/tmp/ultralytics", "--setenv", "YOLO_OFFLINE", "1",
            "--setenv", "MPLCONFIGDIR", "/tmp/mpl",
            # no /etc/passwd in the sandbox: getpass.getuser() (torch's inductor cache dir, pulled in by torchvision.ops) reads these
            "--setenv", "USER", "agent", "--setenv", "LOGNAME", "agent",
            "--setenv", "TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor"]
    return cmd + inner


def kernel_cmd(work: str, sandbox: bool = True, die_with_parent: bool = True) -> list:
    if sandbox:
        return sandbox_cmd(work, [sys.executable, "/work/kernel.py", "/work"], die_with_parent)
    return [sys.executable, os.path.join(work, "kernel.py"), work]


def check_sandbox() -> bool:
    probe = (
        "import os, socket, torch\n"
        "print('cuda available:', torch.cuda.is_available())\n"
        "try:\n socket.create_connection(('1.1.1.1', 443), timeout=3); print('network: OPEN (bad)')\n"
        "except OSError:\n print('network: blocked (good)')\n"
        f"print('real home visible:', os.path.exists({os.path.expanduser('~/.ssh')!r}) or "
        f"os.path.exists({os.path.expanduser('~/.codex')!r}), '(want False)')\n"
        f"print('repo visible:', os.path.exists({os.getcwd()!r}), '(want False)')\n"
        "import ultralytics; print('ultralytics importable: True')\n"
    )
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(sandbox_cmd(d, [sys.executable, "-c", probe]), capture_output=True, text=True, timeout=300)
    print(r.stdout + r.stderr[-2000:])
    ok = all(s in r.stdout for s in ("blocked (good)", "real home visible: False", "repo visible: False",
                                     "ultralytics importable: True"))
    if "cuda available: True" not in r.stdout:
        print("note: no GPU inside the sandbox; the kernel will run on CPU (slow but correct)")
    print("SANDBOX OK" if ok else "SANDBOX CHECK FAILED (see above)")
    return ok


# ----------------------------------------------------------------- MCP client (local + scripted agents)
class Kernel:
    """Minimal MCP stdio client for kernel.py."""

    def __init__(self, cmd, startup_timeout=300):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  start_new_session=True)
        self._id = 0
        self.request("initialize", dict(protocolVersion="2025-06-18", capabilities={}, clientInfo=dict(name="bwsp")))
        self.p.stdin.write(json.dumps(dict(jsonrpc="2.0", method="notifications/initialized")) + "\n")
        self.p.stdin.flush()
        self.tools = self.request("tools/list")["tools"]

    def request(self, method, params=None):
        self._id += 1
        self.p.stdin.write(json.dumps(dict(jsonrpc="2.0", id=self._id, method=method, params=params or {})) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"kernel exited (code {self.p.poll()}): {self.p.stderr.read()[-3000:]}")
            msg = json.loads(line)
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    def call(self, name, args=None):
        r = self.request("tools/call", dict(name=name, arguments=args or {}))
        return "".join(c.get("text", "") for c in r["content"]), bool(r.get("isError"))

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.p.kill()


def run_scripted(work, codes, sandbox=True, submit=True):
    k = Kernel(kernel_cmd(work, sandbox))
    outs = []
    try:
        for code in codes:
            text, err = k.call("python", dict(code=code))
            outs.append(text)
            print("  [kernel]", text.strip()[-400:])
            if err:
                break
        if submit:
            outs.append(k.call("submit")[0])
    finally:
        k.close()
    return dict(result="scripted", outputs=outs)


def program_steps(trial_dir):
    """The kept program of an agent trial: its kernel calls in order, [(tool, code or None, failed originally)], from the ledger."""
    with open(os.path.join(trial_dir, "ledger.jsonl")) as fh:
        rows = [json.loads(l) for l in fh]
    steps = [(r["tool"], r.get("code"), bool(r.get("error"))) for r in rows if r.get("tool") in ("python", "submit")]
    if not any(t == "submit" for t, _, _ in steps):
        raise ValueError(f"{trial_dir}: this trial never submitted, there is no program to rerun")
    return steps


def run_replay(work, trial_dir, sandbox=True):
    """Rerun a kept program without the LLM (WeightCode, arXiv 2611.25476, Sec. 3.2): the same kernel calls, unchanged, on the
    start model and dev images now in `work`, so every number is recomputed there. Calls that failed originally are sent too
    (they may have defined things before failing); calls that fail only now are counted in new_errors."""
    k = Kernel(kernel_cmd(work, sandbox))
    new_errors, n = [], 0
    try:
        for tool, code, failed in program_steps(trial_dir):
            text, err = k.call(tool, dict(code=code) if tool == "python" else None)
            n += 1
            if err and not failed:
                new_errors.append(dict(step=n, error=text.strip()[-300:]))
    finally:
        k.close()
    return dict(result=f"replay of {trial_dir}", program=os.path.abspath(trial_dir), steps=n, new_errors=new_errors)


# ----------------------------------------------------------------- claude
def run_claude(prompt, work, a):
    mcp = {"mcpServers": {"wsp": {"type": "stdio", "command": "bwrap", "args": kernel_cmd(work)[1:]}}}
    mcp_path = os.path.join(os.path.dirname(work), "mcp.json")
    with open(mcp_path, "w") as fh:
        json.dump(mcp, fh)
    cmd = [a.claude_bin, "-p", "--output-format", "json", "--model", a.model or "sonnet", "--tools", "", "--strict-mcp-config",
           "--mcp-config", os.path.abspath(mcp_path), "--allowedTools", "mcp__wsp__python,mcp__wsp__submit",
           "--setting-sources", "project", "--max-budget-usd", str(a.max_usd)] + (["--effort", a.effort] if a.effort else [])
    env = claude_env()
    env.update(MCP_TIMEOUT="300000", MCP_TOOL_TIMEOUT=str(1000 * (a.call_timeout + 60)))
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as cwd:
        try:
            rc, out, err = run_killable(cmd, prompt, cwd, env, a.session_timeout)
        except Timeout as e:
            return dict(result=None, error=str(e), wall_seconds=round(time.monotonic() - t0, 1))
    try:
        res = json.loads(out)
    except json.JSONDecodeError:
        res = dict(result=None, raw_stdout=out[-4000:])
    res.update(returncode=rc, stderr=err[-4000:], wall_seconds=round(time.monotonic() - t0, 1),
               model_ids=sorted((res.get("modelUsage") or {}).keys()))
    return res


# ----------------------------------------------------------------- codex
def _toml_list(xs):
    return "[" + ", ".join(json.dumps(x) for x in xs) + "]"


def run_codex(prompt, work, a):
    kc = kernel_cmd(work, die_with_parent=False)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        cwd = os.path.join(d, "cwd")
        os.makedirs(cwd)
        cmd = codex_base_cmd(a.codex_bin, a.model, cwd) + [
            "-c", f"mcp_servers.wsp.command={json.dumps(kc[0])}",
            "-c", f"mcp_servers.wsp.args={_toml_list(kc[1:])}",
            "-c", "mcp_servers.wsp.startup_timeout_sec=300",
            "-c", f"mcp_servers.wsp.tool_timeout_sec={a.call_timeout + 60}",
            # `codex exec` has no one to ask: without this every MCP call is "user cancelled" (codex issues #24135,
            # #29857; reproduced with codex-cli 0.146). Approving only our own kernel server; the sandbox flags are unchanged.
            "-c", 'mcp_servers.wsp.default_tools_approval_mode="approve"',
            "-c", 'mcp_servers.wsp.tools.python.approval_mode="approve"',
            "-c", 'mcp_servers.wsp.tools.submit.approval_mode="approve"',
            "-"]
        try:
            rc, out, err = run_killable(cmd, prompt, cwd, codex_env(make_codex_home(d)), a.session_timeout)
        except Timeout as e:
            return dict(result=None, error=str(e), wall_seconds=round(time.monotonic() - t0, 1))
    ev = parse_codex_events(out)
    with open(os.path.join(os.path.dirname(work), "codex_events.jsonl"), "w") as fh:
        fh.write(out)
    return dict(result=ev["final"], returncode=rc, stderr=err[-4000:], wall_seconds=round(time.monotonic() - t0, 1),
                codex_commands=ev["commands"], mcp_calls=ev["mcp_calls"], usage=ev["usage"], errors=ev["errors"],
                infra_failure="kernel connection lost (Transport closed)" if "Transport closed" in out else None,
                model_ids=ev["models"])


# ----------------------------------------------------------------- local (OpenAI-compatible tool loop)
def _openai_tools(mcp_tools):
    return [dict(type="function", function=dict(name=t["name"], description=t["description"], parameters=t["inputSchema"]))
            for t in mcp_tools]


def run_local(prompt, work, a):
    """Chat loop with tool calls. Each tool result is truncated to a.max_tool_chars to fit a local context window. Ends when
    the model replies without a tool call, or at the tool-call limit (the kernel also enforces it)."""
    from openai import OpenAI

    from .llm import DEFAULT_LOCAL_URL, strip_think

    client = OpenAI(base_url=a.base_url or DEFAULT_LOCAL_URL, api_key=os.environ.get("BWSP_LOCAL_KEY", "sk-local"),
                    timeout=a.call_timeout + 600)
    k = Kernel(kernel_cmd(work))
    tools = _openai_tools(k.tools)
    msgs = [dict(role="user", content=prompt)]
    t0, turns, n_tool, final, model_ids, usage = time.monotonic(), 0, 0, None, set(), dict(prompt=0, completion=0)
    transcript = open(os.path.join(os.path.dirname(work), "local_transcript.jsonl"), "w")
    try:
        while turns < a.max_turns and time.monotonic() - t0 < a.session_timeout:
            turns += 1
            r = client.chat.completions.create(model=a.model or "local", messages=msgs, tools=tools,
                                               temperature=a.temperature, max_tokens=a.max_tokens)
            model_ids.add(r.model)
            if r.usage:
                usage["prompt"] += r.usage.prompt_tokens or 0
                usage["completion"] += r.usage.completion_tokens or 0
            m = r.choices[0].message
            calls = m.tool_calls or []
            msgs.append(dict(role="assistant", content=m.content or "",
                             **(dict(tool_calls=[c.model_dump() for c in calls]) if calls else {})))
            transcript.write(json.dumps(dict(turn=turns, content=m.content, tool_calls=[c.model_dump() for c in calls])) + "\n")
            if not calls:
                final = strip_think(m.content or "")
                break
            for c in calls:
                n_tool += 1
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    text = f"ERROR: tool arguments are not valid JSON ({e})"
                else:
                    text, _ = k.call(c.function.name, args)
                if len(text) > a.max_tool_chars:
                    text = text[:a.max_tool_chars // 2] + "\n...[cut]...\n" + text[-a.max_tool_chars // 2:]
                msgs.append(dict(role="tool", tool_call_id=c.id, content=text))
                transcript.write(json.dumps(dict(turn=turns, tool=c.function.name, result=text[:4000])) + "\n")
    finally:
        k.close()
        transcript.close()
    return dict(result=final, turns=turns, tool_calls=n_tool, wall_seconds=round(time.monotonic() - t0, 1),
                model_ids=sorted(model_ids), usage=usage, ended="reply" if final is not None else "limit")

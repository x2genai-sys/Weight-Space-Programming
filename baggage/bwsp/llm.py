"""Text-completion providers for the programmer LLM (used by the text-only task; agents live in agents.py).

  claude-cli : `claude -p` with your Claude subscription login (no API key). Empty temp dir, no tools, no MCP, user settings
               ignored, ANTHROPIC_* routing variables stripped (a settings.json env block or a local gateway would otherwise
               answer instead of Claude). Same setup as wsp_stage_a.
  codex      : `codex exec` with your ChatGPT login (`codex login` first). Each call gets a fresh temporary CODEX_HOME that
               holds only a link to ~/.codex/auth.json, so your config (which sets model_provider = "llamacpp" and would send
               the prompt to local Qwen), skills, memories and rules are not loaded; --ignore-user-config and
               model_provider="openai" as well; OPENAI_BASE_URL / OPENAI_API_KEY stripped; apps, browser, computer use,
               plugins, multi-agent, hooks, image generation, web search and the shell tool switched off. What remains is
               Codex's own system prompt and its bundled system skills list (generic, not yours).
  openai     : any OpenAI-compatible server, e.g. llama.cpp `llama-server --jinja` (--base-url, default $BWSP_LOCAL_URL or
               http://127.0.0.1:8000/v1).
  mock       : offline stand-in for tests (a function of the prompt).
Replies are cached on disk by (provider, model, prompt, sample index, ...), so re-running a finished command is free.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import tempfile
import time
from typing import Callable, Optional

DEFAULT_LOCAL_URL = os.environ.get("BWSP_LOCAL_URL", "http://127.0.0.1:8000/v1")
DEFAULT_LOCAL_MODEL = os.environ.get("BWSP_LOCAL_MODEL", "local")
DEFAULT_CLAUDE_MODEL = os.environ.get("BWSP_CLAUDE_MODEL", "sonnet")
DEFAULT_CLAUDE_ARGS = '--tools "" --strict-mcp-config --setting-sources project'
_RETRY_HINTS = ("429", "rate limit", "503", "overloaded", "timed out", "timeout", "Connection")

_CLAUDE_ROUTING_EXACT = ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
                         "CLAUDE_CODE_SKIP_BEDROCK_AUTH", "CLAUDE_CODE_SKIP_VERTEX_AUTH", "AWS_BEARER_TOKEN_BEDROCK")
_CODEX_ROUTING = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")


def claude_env() -> dict:
    """os.environ without anything that would route `claude` away from the subscription login, and without the markers of a
    parent Claude Code session (when this harness is itself launched from one)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_") and k not in _CLAUDE_ROUTING_EXACT}
    for k in list(env):
        if k in ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT") or k.startswith("CLAUDE_CODE_"):
            env.pop(k, None)
    env["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false"
    return env


CODEX_DISABLE = ("apps", "browser_use", "browser_use_external", "browser_use_full_cdp_access", "computer_use", "goals", "hooks",
                 "image_generation", "in_app_browser", "multi_agent", "plugins", "remote_plugin", "plugin_sharing", "skill_search",
                 "skill_mcp_dependency_install", "tool_suggest", "memories", "personality", "workspace_dependencies",
                 "shell_tool", "unified_exec", "code_mode_host", "shell_snapshot", "request_permissions_tool")


def codex_auth_file() -> str:
    return os.path.join(os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"), "auth.json")


def codex_env(home: str) -> dict:
    """Environment for one codex call: routing variables stripped, CODEX_HOME = `home` (see make_codex_home)."""
    env = {k: v for k, v in os.environ.items() if k not in _CODEX_ROUTING}
    env["CODEX_HOME"] = home
    return env


def make_codex_home(parent: str) -> str:
    """A fresh CODEX_HOME holding only a link to the real auth.json (a link, so token refreshes are kept)."""
    auth = codex_auth_file()
    if not os.path.exists(auth):
        raise RuntimeError(f"{auth} not found: log in first with `codex login` (ChatGPT account). bwsp never falls back to "
                           "another provider.")
    home = os.path.join(parent, "codex_home")
    os.makedirs(home, exist_ok=True)
    os.symlink(auth, os.path.join(home, "auth.json"))
    return home


def codex_base_cmd(codex_bin: str, model: Optional[str], cwd: str) -> list:
    """Flags shared by the text provider and the codex agent (see module doc)."""
    cmd = [codex_bin, "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
           "-s", "read-only", "-C", cwd, "-c", 'model_provider="openai"', "-c", 'web_search="disabled"']
    for f in CODEX_DISABLE:
        cmd += ["--disable", f]
    return cmd + (["-m", model] if model else [])


def parse_codex_events(stdout: str) -> dict:
    """Summarise `codex exec --json` output: final message, commands it ran, MCP calls, usage, errors."""
    final, commands, mcp_calls, usage, errors, models = None, [], 0, {}, [], set()
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("type", "")
        item = ev.get("item") or {}
        if t == "item.completed":
            if item.get("type") == "agent_message":
                final = item.get("text", final)
            elif item.get("type") == "command_execution":
                commands.append(item.get("command"))
            elif item.get("type") == "mcp_tool_call":
                mcp_calls += 1
        elif t == "turn.completed":
            usage = ev.get("usage") or usage
        elif t in ("error", "turn.failed"):
            errors.append(str(ev.get("message") or ev.get("error"))[:500])
        for k in ("model", "model_slug"):
            if isinstance(ev.get(k), str):
                models.add(ev[k])
    return dict(final=final, commands=commands, mcp_calls=mcp_calls, usage=usage, errors=errors, models=sorted(models))


class Timeout(RuntimeError):
    pass


def run_killable(cmd, stdin_text, cwd, env, timeout):
    """Run in its own process group; on timeout or Ctrl-C kill the whole group (children included)."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd,
                         env=env, start_new_session=True)
    try:
        out, err = p.communicate(stdin_text, timeout=timeout or None)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise Timeout(f"{cmd[0]} gave no answer within {timeout:.0f}s")
    except BaseException:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        raise
    return p.returncode, out, err


class LLM:
    def __init__(self, provider, model=None, base_url=None, rpm=10.0, max_tokens=16000, cache_dir=".bwsp_cache",
                 mock_fn: Optional[Callable[[str], str]] = None, claude_bin="claude", claude_args=DEFAULT_CLAUDE_ARGS,
                 codex_bin="codex", timeout=900.0):
        self.provider = provider
        self.model = model or {"claude-cli": DEFAULT_CLAUDE_MODEL, "openai": DEFAULT_LOCAL_MODEL, "mock": "mock"}.get(provider)
        self.base_url = base_url or DEFAULT_LOCAL_URL
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self.max_tokens, self.cache_dir, self.mock_fn = max_tokens, cache_dir, mock_fn
        self.claude_bin, self.claude_args, self.codex_bin, self.timeout = claude_bin, claude_args, codex_bin, timeout
        self.calls = self.cache_hits = 0
        self.notional_cost = 0.0
        self.last_meta = None
        self._last, self._client = None, None
        if provider != "mock":
            os.makedirs(cache_dir, exist_ok=True)

    @property
    def label(self):
        return f"{self.provider}_{(self.model or 'default').replace('/', '_')}"

    def complete(self, prompt: str, temperature: float = 0.0, sample_idx: int = 0) -> str:
        if self.provider == "mock":
            return self.mock_fn(prompt)
        key_parts = [self.provider, self.model, self.base_url if self.provider == "openai" else None, prompt, temperature,
                     sample_idx, self.max_tokens, self.claude_args if self.provider == "claude-cli" else None]
        path = os.path.join(self.cache_dir, hashlib.sha256(json.dumps(key_parts).encode()).hexdigest() + ".json")
        if os.path.exists(path):
            self.cache_hits += 1
            entry = json.load(open(path))
            self.last_meta = entry.get("meta")
            return entry["text"]
        text = self._with_retries(prompt, temperature)
        with open(path, "w") as fh:
            json.dump(dict(provider=self.provider, model=self.model, text=text, meta=self.last_meta), fh)
        return text

    def _with_retries(self, prompt, temperature, tries=6):
        for i in range(tries):
            if self._last is not None:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
            self._last = time.monotonic()
            try:
                self.calls += 1
                return self._call(prompt, temperature)
            except Exception as e:  # noqa: BLE001
                if i < tries - 1 and any(h.lower() in str(e).lower() for h in _RETRY_HINTS):
                    delay = min(90, 4 * 2 ** i)
                    print(f"  [llm] transient error ({str(e)[:100]}), retrying in {delay}s")
                    time.sleep(delay)
                    continue
                raise

    def _call(self, prompt, temperature):
        utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if self.provider == "openai":
            from openai import OpenAI

            if self._client is None:
                self._client = OpenAI(base_url=self.base_url, api_key=os.environ.get("BWSP_LOCAL_KEY", "sk-local"), timeout=3600)
            r = self._client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}],
                                                     temperature=temperature, max_tokens=self.max_tokens)
            self.last_meta = dict(model=r.model, usage=r.usage.model_dump() if r.usage else None, utc=utc,
                                  finish_reason=r.choices[0].finish_reason)
            return r.choices[0].message.content or ""
        if self.provider == "claude-cli":
            cmd = [self.claude_bin, "-p", "--output-format", "json", "--model", self.model] + shlex.split(self.claude_args)
            with tempfile.TemporaryDirectory() as d:
                rc, out, err = run_killable(cmd, prompt, d, claude_env(), self.timeout)
            if rc != 0:
                raise RuntimeError(f"claude exited {rc}: {err[:800]} {out[:800]}")
            obj = json.loads(out)
            if obj.get("is_error") or obj.get("stop_reason") == "refusal" or obj.get("safety_stops"):
                raise RuntimeError(f"claude returned no usable answer: {str(obj.get('result'))[:400]}")
            self.notional_cost += float(obj.get("total_cost_usd") or 0)
            self.last_meta = dict(model_ids=sorted((obj.get("modelUsage") or {}).keys()), utc=utc,
                                  cost_usd=obj.get("total_cost_usd"), duration_ms=obj.get("duration_ms"))
            return obj.get("result") or ""
        if self.provider == "codex":
            with tempfile.TemporaryDirectory() as d:
                cwd = os.path.join(d, "cwd")
                os.makedirs(cwd)
                rc, out, err = run_killable(codex_base_cmd(self.codex_bin, self.model, cwd) + ["-"], prompt, cwd,
                                            codex_env(make_codex_home(d)), self.timeout)
            ev = parse_codex_events(out)
            if rc != 0 or ev["final"] is None:
                raise RuntimeError(f"codex exited {rc}: {ev['errors'] or err[-800:]}")
            self.last_meta = dict(models=ev["models"], usage=ev["usage"], commands=ev["commands"], utc=utc)
            if ev["commands"]:
                print(f"  [llm] WARNING: codex ran {len(ev['commands'])} shell command(s) although its shell is off (recorded)")
            return ev["final"]
        raise ValueError(self.provider)


def add_llm_args(ap):
    ap.add_argument("--provider", choices=["claude-cli", "codex", "openai", "mock"], default="mock")
    ap.add_argument("--model", default=None, help="claude-cli: sonnet | opus | full id; codex: e.g. gpt-5.x (default: codex's "
                    "own default); openai: the llama-server alias")
    ap.add_argument("--base-url", default=None, help=f"OpenAI-compatible endpoint (default {DEFAULT_LOCAL_URL})")
    ap.add_argument("--rpm", type=float, default=10.0)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--cache-dir", default=".bwsp_cache")
    ap.add_argument("--claude-bin", default="claude")
    ap.add_argument("--claude-args", default=DEFAULT_CLAUDE_ARGS)
    ap.add_argument("--codex-bin", default="codex")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per call")


def make_llm(a, mock_fn=None) -> LLM:
    return LLM(a.provider, a.model, a.base_url, a.rpm, a.max_tokens, a.cache_dir, mock_fn, a.claude_bin, a.claude_args,
               a.codex_bin, a.timeout)


def strip_think(text: str) -> str:
    """Drop <think>...</think> blocks some local reasoning models put in the content."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

"""Provider-agnostic LLM client with disk cache, rate limiting and retry/backoff.

  gemini     : google-genai SDK, key in GEMINI_API_KEY (or GOOGLE_API_KEY)
  openai     : any OpenAI-compatible server, e.g. llama.cpp llama-server (--base-url .../v1)
  claude-cli : drives `claude -p` (Claude Code) with your *subscription login*, no API key
  manual     : writes prompts to files; you paste them into claude.ai and save the replies
  mock       : offline stand-in (see wsp/mock.py) for testing the harness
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

DEFAULT_GEMINI_MODEL = os.environ.get("WSP_GEMINI_MODEL", "gemini-2.5-flash")  # change with --model
DEFAULT_LOCAL_URL = os.environ.get("WSP_LOCAL_URL", "http://10.1.1.210:8000/v1")
DEFAULT_LOCAL_MODEL = os.environ.get("WSP_LOCAL_MODEL", "qwen3-next-80b")
DEFAULT_CLAUDE_MODEL = os.environ.get("WSP_CLAUDE_MODEL", "opus")  # Claude Code alias, or a full model id
DEFAULT_CLAUDE_ARGS = '--tools "" --strict-mcp-config --setting-sources project'

_RETRY_HINTS = ("429", "RESOURCE_EXHAUSTED", "rate limit", "503", "UNAVAILABLE", "overloaded", "timed out", "timeout")


# Env vars that redirect Claude Code away from your claude.ai subscription login (local gateways, cloud providers, keys).
_ROUTING_PREFIXES = ("ANTHROPIC_",)   # API_KEY, AUTH_TOKEN, BASE_URL, MODEL, DEFAULT_*_MODEL, CUSTOM_HEADERS, ...
_ROUTING_EXACT = ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
                  "CLAUDE_CODE_SKIP_BEDROCK_AUTH", "CLAUDE_CODE_SKIP_VERTEX_AUTH", "AWS_BEARER_TOKEN_BEDROCK")


def routing_env_vars(env=None) -> list:
    env = os.environ if env is None else env
    return sorted(k for k in env if k.startswith(_ROUTING_PREFIXES) or k in _ROUTING_EXACT)


def scrubbed_claude_env(keep_api_key: bool = False) -> dict:
    """Copy of os.environ without anything that would route `claude` to a local server, a cloud provider or an API key."""
    env = dict(os.environ)
    if not keep_api_key:
        for k in routing_env_vars(env):
            env.pop(k, None)
    # If this harness is itself launched from inside a Claude Code session (e.g. a `!` command or Claude's Bash tool),
    # the parent session's markers/IPC sockets are inherited. Drop them so the child is a plain, independent run.
    # CLAUDE_CONFIG_DIR is kept on purpose: it says where the subscription login lives.
    for k in list(env):
        if k == "CLAUDECODE" or k == "CLAUDE_PID" or k == "CLAUDE_EFFORT" or (
                k.startswith("CLAUDE_CODE_") and k not in _ROUTING_EXACT):
            env.pop(k, None)
    env["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false"  # belt and braces: do not fetch claude.ai connectors (Docs, Gmail, ...)
    return env


class ClaudeTimeout(RuntimeError):
    """One `claude -p` call exceeded --claude-timeout (the whole process group was killed)."""


# Reply text `claude -p` hands back when a safety classifier stopped the response. It is not a model answer.
_BLOCKED_REPLY = re.compile(r"\A\s*My previous response\b.{0,80}?stopped by a safety classifier", re.DOTALL)


class Blocked(Exception):
    """The reply was stopped by a safety classifier: no result to score. Never retried."""

    def __init__(self, text: str, meta: Optional[dict] = None):
        super().__init__("response stopped by a safety classifier")
        self.text = text
        self.meta = meta or {}  # raw CLI metadata; empty for replies cached before it was kept


class PendingManual(Exception):
    """Raised by the manual provider when a prompt has no saved response yet."""


class LLM:
    def __init__(
        self,
        provider: str,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        rpm: float = 10.0,
        max_tokens: int = 16000,
        cache_dir: str = ".wsp_cache",
        mock_fn: Optional[Callable[[str], str]] = None,
        manual_dir: str = "manual",
        claude_bin: str = "claude",
        claude_args: str = DEFAULT_CLAUDE_ARGS,
        keep_api_key: bool = False,
        claude_timeout: float = 900.0,
    ):
        self.provider = provider
        defaults = {"gemini": DEFAULT_GEMINI_MODEL, "claude-cli": DEFAULT_CLAUDE_MODEL, "manual": "manual", "mock": "mock"}
        self.model = model or defaults.get(provider, DEFAULT_LOCAL_MODEL)
        if provider == "mock":
            self.model = "mock"
        self.base_url = base_url or DEFAULT_LOCAL_URL
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self.max_tokens = max_tokens
        self.cache_dir = cache_dir
        self.mock_fn = mock_fn
        self.manual_dir = manual_dir
        self.claude_bin, self.claude_args, self.keep_api_key = claude_bin, claude_args, keep_api_key
        self.claude_timeout = claude_timeout
        self._last = None  # time.monotonic() of the previous request (wall clock can jump on WSL2)
        self._client = None
        self.calls = 0
        self.cache_hits = 0
        self.notional_cost = 0.0   # claude-cli only: what the calls would have cost at API prices
        self.pending: list = []    # manual only
        self.last_meta = None      # provenance of the last reply: model ids, CLI version, UTC time (claude-cli only)
        self._call_meta = None
        self._cli_version = None
        if provider not in ("mock", "manual"):
            os.makedirs(cache_dir, exist_ok=True)

    # ------------------------------------------------------------------ public
    def complete(self, prompt: str, system: Optional[str] = None, temperature: float = 0.0, sample_idx: int = 0) -> str:
        if self.provider == "mock":
            assert self.mock_fn is not None, "mock provider needs mock_fn"
            return self.mock_fn(prompt)
        if self.provider == "manual":
            return self._manual(prompt, sample_idx)
        key_parts = [self.provider, self.model, self.base_url, system, prompt, temperature, sample_idx, self.max_tokens]
        if self.provider == "claude-cli" and self.claude_args != DEFAULT_CLAUDE_ARGS:
            key_parts.append(self.claude_args)  # different flags (tools/MCP/settings) = a different experiment
        key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()
        path = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(path):
            self.cache_hits += 1
            with open(path) as f:
                entry = json.load(f)
            # the text match also catches blocks that older versions cached as ordinary answers
            self.last_meta = entry.get("provenance")  # None for replies cached before provenance was kept
            if entry.get("blocked") or (self.provider == "claude-cli" and _BLOCKED_REPLY.match(entry["text"])):
                raise Blocked(entry["text"], entry.get("meta"))
            return entry["text"]
        self._call_meta = None
        try:
            text = self._with_retries(prompt, system, temperature)
        except Blocked as e:  # remember it, so a re-run does not send the same blocked prompt again
            self.last_meta = self._call_meta
            with open(path, "w") as f:
                json.dump({"model": self.model, "text": e.text, "blocked": True, "meta": e.meta,
                           "provenance": self._call_meta}, f)
            raise
        self.last_meta = self._call_meta
        with open(path, "w") as f:
            json.dump({"model": self.model, "text": text, "provenance": self._call_meta}, f)
        return text

    def cli_version(self) -> str:
        if self._cli_version is None:
            try:
                self._cli_version = subprocess.run([self.claude_bin, "--version"], capture_output=True, text=True,
                                                   timeout=60, env=scrubbed_claude_env(self.keep_api_key)).stdout.strip()
            except Exception as e:  # noqa: BLE001 - provenance must never break a run
                self._cli_version = f"unknown ({type(e).__name__})"
        return self._cli_version

    # ------------------------------------------------------------ manual mode
    def _manual(self, prompt: str, sample_idx: int) -> str:
        pdir, rdir = os.path.join(self.manual_dir, "prompts"), os.path.join(self.manual_dir, "responses")
        os.makedirs(pdir, exist_ok=True)
        os.makedirs(rdir, exist_ok=True)
        h = hashlib.sha256(json.dumps([prompt, sample_idx]).encode()).hexdigest()[:12]
        idx_path = os.path.join(self.manual_dir, "index.json")
        index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
        if h not in index:
            index[h] = f"{len(index) + 1:03d}_{h}.txt"
            with open(os.path.join(pdir, index[h]), "w") as f:
                f.write(prompt)
            with open(idx_path, "w") as f:
                json.dump(index, f, indent=1)
        rpath = os.path.join(rdir, index[h])
        if os.path.exists(rpath) and open(rpath).read().strip():
            self.cache_hits += 1
            return open(rpath).read()
        self.pending.append(index[h])
        raise PendingManual(index[h])

    # ---------------------------------------------------------------- internals
    def _with_retries(self, prompt, system, temperature, tries: int = 7) -> str:
        timeouts = 0
        for i in range(tries):
            # monotonic, NOT time.time(): on WSL2 the wall clock can jump by minutes (timesyncd vs host sync),
            # which used to turn a 6 s rate-limit pause into a silent ~10 min "hang".
            if self._last is not None:
                wait = min(self.min_interval, self.min_interval - (time.monotonic() - self._last))
                if wait > 0:
                    time.sleep(wait)
            self._last = time.monotonic()
            try:
                self.calls += 1
                return self._call(prompt, system, temperature)
            except Blocked:
                raise
            except ClaudeTimeout as e:
                timeouts += 1
                if timeouts >= 2:  # a second timeout on the same prompt: give up instead of burning hours
                    raise
                print(f"  [llm] {e}; retrying once")
                continue
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if i < tries - 1 and any(h.lower() in msg.lower() for h in _RETRY_HINTS):
                    delay = min(90, 4 * 2**i)
                    print(f"  [llm] transient error ({msg[:80]}...), retrying in {delay}s")
                    time.sleep(delay)
                    continue
                raise
        raise RuntimeError("unreachable")

    def _call(self, prompt, system, temperature) -> str:
        if self.provider == "claude-cli":
            return self._call_claude_cli(prompt)
        if self.provider == "gemini":
            from google import genai
            from google.genai import types

            if self._client is None:
                key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                if not key:
                    raise RuntimeError("set GEMINI_API_KEY (free key from Google AI Studio)")
                self._client = genai.Client(api_key=key)
            cfg = types.GenerateContentConfig(
                system_instruction=system, temperature=temperature, max_output_tokens=self.max_tokens
            )
            resp = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
            return resp.text or ""
        if self.provider == "openai":
            from openai import OpenAI

            if self._client is None:
                self._client = OpenAI(base_url=self.base_url, api_key=os.environ.get("OPENAI_API_KEY", "sk-local"), timeout=1800)
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            r = self._client.chat.completions.create(
                model=self.model, messages=msgs, temperature=temperature, max_tokens=self.max_tokens
            )
            return r.choices[0].message.content or ""
        raise ValueError(self.provider)

    def _call_claude_cli(self, prompt: str) -> str:
        """One headless Claude Code call. Runs in an empty temp dir (so no CLAUDE.md / project memory leaks
        into the experiment) and strips API-key env vars so the CLI uses your subscription login.
        NOTE: do not add --bare: bare mode skips the subscription login and needs an API key."""
        env = scrubbed_claude_env(self.keep_api_key)
        cmd = [self.claude_bin, "-p", "--output-format", "json", "--model", self.model] + shlex.split(self.claude_args or "")
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as d:
            # Own process group so a timeout kills claude AND anything it spawned. With plain subprocess.run(timeout=...)
            # only the direct child is killed; a grandchild still holding stdout makes communicate() block forever.
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 cwd=d, env=env, start_new_session=True)
            try:
                out, err = p.communicate(prompt, timeout=self.claude_timeout or None)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    p.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                raise ClaudeTimeout(f"claude -p gave no answer within {self.claude_timeout:.0f}s (--claude-timeout)")
            except BaseException:  # Ctrl-C etc.: do not leave an orphaned claude running
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
        dt = time.monotonic() - t0
        if dt > 120:
            print(f"  [llm] slow claude call: {dt:.0f}s")
        if p.returncode != 0:
            raise RuntimeError(f"claude exited {p.returncode}\n--- stderr ---\n{err[:1500]}\n--- stdout ---\n{out[:1500]}")
        try:
            obj = json.loads(out)
        except json.JSONDecodeError:
            return out  # plain-text fallback
        result = obj.get("result", "") or ""
        # safety_stops > 0: a response was stopped and the CLI continued once. Whatever came after (even weights) is not a result.
        blocked = bool(obj.get("safety_stops")) or obj.get("stop_reason") == "refusal" or bool(_BLOCKED_REPLY.match(str(result)))
        if obj.get("is_error") and not blocked:
            raise RuntimeError(f"claude reported an error: {str(obj.get('result'))[:400]}")
        self.notional_cost += float(obj.get("total_cost_usd") or 0.0)
        # Provenance: the alias (--model opus) can point at different snapshots over time, and the CLI's system prompt
        # changes between versions. Both were invisible when the 2026-12-15 LeNet resample came out much worse.
        self._call_meta = dict(model_ids=sorted((obj.get("modelUsage") or {}).keys()), cli_version=self.cli_version(),
                               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               cost_usd=obj.get("total_cost_usd"), duration_ms=obj.get("duration_ms"))
        if blocked:
            raise Blocked(str(result), {k: v for k, v in obj.items() if k != "result"})
        return result


def add_llm_args(ap):
    ap.add_argument("--provider", choices=["gemini", "openai", "claude-cli", "manual", "mock"], default="gemini")
    ap.add_argument("--model", default=None, help="gemini: see AI Studio; openai: server alias; claude-cli: opus | sonnet | haiku | full id")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint, e.g. http://10.1.1.210:8000/v1")
    ap.add_argument("--rpm", type=float, default=10.0, help="max requests/minute (free tiers are low; 0 = unlimited)")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--cache-dir", default=".wsp_cache")
    ap.add_argument("--manual-dir", default="manual", help="manual provider: prompts/ and responses/ live here")
    ap.add_argument("--claude-bin", default="claude")
    ap.add_argument("--claude-args", default=DEFAULT_CLAUDE_ARGS,
                    help="extra flags for `claude -p`. Default: no built-in tools, no MCP servers/claude.ai connectors, and "
                         "user-level settings files ignored (a local-gateway `env` block there overrides your login)")
    ap.add_argument("--claude-timeout", type=float, default=900.0,
                    help="claude-cli: seconds before one call is killed (retried once). 0 = no limit")
    ap.add_argument("--keep-api-key", action="store_true", help="claude-cli: do NOT strip ANTHROPIC_API_KEY (bills the API)")


def make_llm(a, mock_fn=None) -> LLM:
    return LLM(a.provider, a.model, a.base_url, a.rpm, a.max_tokens, a.cache_dir, mock_fn=mock_fn,
               manual_dir=a.manual_dir, claude_bin=a.claude_bin, claude_args=a.claude_args, keep_api_key=a.keep_api_key,
               claude_timeout=a.claude_timeout)


MANUAL_HELP = (
    "\n{n} prompt(s) need a response. For each file in {d}/prompts/:\n"
    "  1. open a NEW chat (incognito or memory off; web search, code execution and file tools OFF),\n"
    "  2. paste the file's full contents, send, wait for the final reply,\n"
    "  3. save the complete reply to {d}/responses/<same file name>.\n"
    "Then re-run the exact same command; finished prompts are skipped and scoring runs when none are pending."
)

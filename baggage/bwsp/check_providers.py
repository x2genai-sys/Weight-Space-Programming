"""Check a programmer provider BEFORE running experiments with it (two tiny calls; never answered from the cache).

  python -m bwsp.check_providers --provider claude-cli --model sonnet
  python -m bwsp.check_providers --provider codex                     # optionally --model <name>
  python -m bwsp.check_providers --provider openai --base-url http://127.0.0.1:8000/v1

Prints: the binary / endpoint, a basic call (want READY), a tools probe (want NONE for the text task), and for codex the
shell commands it ran (want none: its shell is off) and the model names seen in its events, plus a note if your config would
route it elsewhere (bwsp does not load it).
Then confirm billing yourself: Claude on claude.ai usage (not platform.claude.com); Codex on your ChatGPT usage page.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile

from .llm import add_llm_args, make_llm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_llm_args(ap)
    a = ap.parse_args()
    if a.provider == "mock":
        ap.error("pick a real provider")
    a.cache_dir = tempfile.mkdtemp(prefix="bwsp_check_")
    if a.provider == "claude-cli":
        print(f"claude: {shutil.which(a.claude_bin)}  "
              + subprocess.run([a.claude_bin, "--version"], capture_output=True, text=True).stdout.strip())
        sp = os.path.expanduser("~/.claude/settings.json")
        if os.path.exists(sp):
            env_keys = [k for k in (json.load(open(sp)).get("env") or {}) if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))]
            if env_keys:
                print(f"note: ~/.claude/settings.json sets {env_keys}; the default --setting-sources project ignores it")
    elif a.provider == "codex":
        print(f"codex: {shutil.which(a.codex_bin)}  "
              + subprocess.run([a.codex_bin, "--version"], capture_output=True, text=True).stdout.strip())
        cfgp = os.path.join(os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex")), "config.toml")
        if os.path.exists(cfgp):
            txt = open(cfgp).read()
            if "model_provider" in txt:
                line = next(l for l in txt.splitlines() if l.strip().startswith("model_provider"))
                print(f"note: {cfgp} has `{line.strip()}`; bwsp passes --ignore-user-config and model_provider=openai, "
                      "so it is not used")
        st = subprocess.run([a.codex_bin, "login", "status"], capture_output=True, text=True)
        print(f"login status: {(st.stdout + st.stderr).strip()[:200]}")
        from .llm import codex_auth_file

        if not os.path.exists(codex_auth_file()):
            raise SystemExit(f"{codex_auth_file()} missing: run `codex login` (ChatGPT account) first")
    else:
        from openai import OpenAI

        from .llm import DEFAULT_LOCAL_URL

        url = a.base_url or DEFAULT_LOCAL_URL
        try:
            models = [m.id for m in OpenAI(base_url=url, api_key="sk-local", timeout=20).models.list().data]
            print(f"endpoint {url}: models {models}")
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"endpoint {url} not reachable: {e}")
    llm = make_llm(a)
    r1 = llm.complete("Reply with exactly the single word: READY", sample_idx=-1)
    print(f"[1] basic call  -> {r1.strip()[:80]!r}   provenance {llm.last_meta}")
    r2 = llm.complete("List every tool you can call in this session, one per line. If you have none, reply exactly: NONE",
                      sample_idx=-2)
    print(f"[2] tools probe -> {r2.strip()[:300]!r}")
    if "NONE" not in r2.upper()[:40]:
        print("WARNING: the model reports tools. claude-cli: check --claude-args; codex: check llm.CODEX_DISABLE against "
              "`codex features list` (feature names change between versions).")
    if llm.notional_cost:
        print(f"notional API-equivalent cost: ${llm.notional_cost:.4f}")


if __name__ == "__main__":
    main()

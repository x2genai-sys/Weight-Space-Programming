"""Smoke test for the claude-cli provider. Run this BEFORE any experiment:

  python -m wsp.check_claude --model opus
"""
from __future__ import annotations

import argparse
import sys
import shutil
import subprocess

import json
import os
import tempfile

from .llm import add_llm_args, make_llm, routing_env_vars


def main():
    sys.stdout.reconfigure(line_buffering=True)  # show progress live even when piped (| tee)
    ap = argparse.ArgumentParser()
    add_llm_args(ap)
    a = ap.parse_args()
    a.provider = "claude-cli"
    a.model = a.model or "opus"
    path = shutil.which(a.claude_bin)
    print(f"claude binary: {path or 'NOT FOUND (npm install -g @anthropic-ai/claude-code, then `claude` to log in)'}")
    if not path:
        raise SystemExit(1)
    print(subprocess.run([a.claude_bin, "--version"], capture_output=True, text=True).stdout.strip())
    found = routing_env_vars()
    print(f"routing env vars in your shell (stripped for the child process): {found or 'none'}")
    sp = os.path.expanduser("~/.claude/settings.json")
    if os.path.exists(sp):
        try:
            st = json.load(open(sp))
        except Exception:  # noqa: BLE001
            st = {}
        env_keys = [k for k in (st.get("env") or {}) if k.startswith("ANTHROPIC_") or k.startswith("CLAUDE_CODE_USE_")]
        if env_keys or "apiKeyHelper" in st:
            print(f"WARNING: ~/.claude/settings.json sets {env_keys + (['apiKeyHelper'] if 'apiKeyHelper' in st else [])}.\n"
                  "  Claude Code applies these itself, so stripping the shell env cannot override them.\n"
                  "  The default --setting-sources project already skips user settings; if you overrode --claude-args, add it back.")
    a.cache_dir = tempfile.mkdtemp(prefix="wsp_check_")  # never answer the probes from cache: they must test the CURRENT setup
    llm = make_llm(a)
    r1 = llm.complete("Reply with exactly the single word: READY", sample_idx=-1)
    print(f"[1] basic call      -> {r1.strip()[:80]!r}")
    r2 = llm.complete("List every tool you can call in this session, one per line. If you have none, reply exactly: NONE", sample_idx=-2)
    print(f"[2] tools probe     -> {r2.strip()[:200]!r}   (want NONE for 'no tools' experiments)")
    if "NONE" not in r2.upper()[:40]:
        print("WARNING: the model still sees tools. Check --claude-args includes --tools \"\" and --strict-mcp-config.")
    print(f"notional API-equivalent cost of these calls: ${llm.notional_cost:.4f}")
    print("\nNow confirm billing: the calls should show against your subscription's Agent SDK credit on claude.ai,\n"
          "NOT as API usage on platform.claude.com (a bug report exists where -p billed as API despite OAuth login).")


if __name__ == "__main__":
    main()

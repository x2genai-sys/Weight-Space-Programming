"""Collect every record under results/ into the tables of results.md.

  python -m bwsp.collect                 # rewrite the generated part of results.md; everything outside the markers is kept

One row per condition: records are pooled only when task, agent, model, prompt version, guide, dev seed, k, start networks, test
subset and replayed program all agree. Trials whose tools broke (infrastructure failures) are listed as void and left out of
the means, as WeightBench does; a model that simply never submitted scores 0 and stays in.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics as st

BEGIN, END = "<!-- BEGIN GENERATED (python -m bwsp.collect) -->", "<!-- END GENERATED -->"
GRADIENT = {"gradlinear", "finetune"}


def infra_failure(rec, trial_dir):
    if rec.get("infra_failure"):
        return rec["infra_failure"]
    ev = os.path.join(trial_dir, "codex_events.jsonl")   # records from before the field existed
    if os.path.exists(ev):
        text = open(ev).read()
        if "Transport closed" in text:
            return "kernel connection lost"
        if "user cancelled" in text:
            return "tool calls cancelled by codex"
        if "out of credits" in text:
            return "codex workspace out of credits (no model run)"
    return None


def load(root):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "agent", "*", "records.jsonl"))):
        run = os.path.dirname(path)
        for line in open(path):
            r = json.loads(line)
            r["_run"], r["_void"] = os.path.basename(run), infra_failure(r, os.path.join(run, f"{r['task']}_t{r['trial']}"))
            if os.path.exists(os.path.join(run, f"{r['task']}_t{r['trial']}", "ledger.jsonl")):
                from .run_agent import audit   # flags recomputed with the current patterns, the same for old and new runs
                r["ledger"] = audit(os.path.join(run, f"{r['task']}_t{r['trial']}"))
            out.append(r)
    return out


def label(r):
    a = r["agent"]
    if a == "replay":
        return f"replay of `{os.path.relpath(r['replay'], 'results/agent')}`"
    if a == "finetune":
        s = r.get("reply") or ""
        a += " (kept rows)" if "kept class rows" in s else ""
    s = a + (f" {r['model']}" if r.get("model") else "")
    return s + (f" + guide:{r['guide']}" if r.get("guide", "none") != "none" else "")


def key(r):
    c = r["config"]
    return (r["task"], label(r), r.get("prompt_version") if r["agent"] in ("claude", "codex", "local") else "-", c["dev_seed"],
            c["k"], c["refs"], c.get("test_limit") or "all")


def num(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def mean_of(rows, field):
    v = [r[field] for r in rows if r.get(field) is not None]
    return st.mean(v) if v else None


def tables(recs):
    groups = collections.defaultdict(list)
    for r in recs:
        groups[key(r)].append(r)
    lines = []
    for task in sorted({k[0] for k in groups}):
        lines += [f"### `{task}`", "", "| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | "
                  "min - max | retention | of intact | cost per trial |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for k, rs in groups.items():
            if k[0] != task:
                continue
            ok = [r for r in rs if not r["_void"]]
            s = [r["score"] for r in ok]
            cost = st.mean(c) if (c := [r["session"]["total_cost_usd"] for r in ok if r["session"].get("total_cost_usd")]) else None
            name = k[1] + (" (gradients)" if rs[0]["agent"] in GRADIENT else "")
            limit = "all" if k[6] == "all" else f"{k[6]}/split"
            none = sum(r.get("note") == "no submission" for r in ok)
            rows.append((-(st.mean(s) if s else -1), f"| {name} | {k[2]} | {k[3]} | {k[5]} | {limit} | {len(ok)} ({len(rs) - len(ok)})"
                         f"{f', {none} without submission' if none else ''} | {num(st.mean(s), 4) if s else 'void'} | "
                         f"{f'{min(s):.4f} - {max(s):.4f}' if len(s) > 1 else '-'} | {num(mean_of(ok, 'retention'))} | "
                         f"{num(mean_of(ok, 'of_intact'))} | {f'${cost:.2f}' if cost else '-'} |"))
        lines += [r for _, r in sorted(rows)] + [""]
    flagged = [f"- `{r['_run']}/{r['task']}_t{r['trial']}`: {r['ledger']['flags']}" for r in recs if (r.get("ledger") or {}).get("flags")]
    void = collections.Counter((r["_run"], r["task"], r["_void"]) for r in recs if r["_void"])
    if void:
        lines += ["### Void trials (infrastructure failures, not scores)", ""]
        lines += [f"- `{run}` {task}: {n} trial(s), {why}" for (run, task, why), n in sorted(void.items())] + [""]
    if flagged:
        lines += ["### Audit flags (a pattern matched the code; read it before using the score)", ""] + flagged + [""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results.md")
    a = ap.parse_args()
    recs = load(a.results)
    block = f"{BEGIN}\n\n{tables(recs)}\n{END}"
    text = open(a.out).read() if os.path.exists(a.out) else f"# Results\n\n{BEGIN}\n{END}\n"
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise SystemExit(f"{a.out} must contain the two marker lines exactly once; not touching it")
    head, rest = text.split(BEGIN)
    with open(a.out, "w") as fh:
        fh.write(head + block + rest.split(END)[1])
    print(f"{a.out}: {len(recs)} records, {sum(bool(r['_void']) for r in recs)} void")


if __name__ == "__main__":
    main()

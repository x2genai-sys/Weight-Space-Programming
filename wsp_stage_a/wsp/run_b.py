"""Stage B: repair a damaged network vs write it from scratch, same feedback budget, one session.

  python -m wsp.run_b --provider mock --datasets lenet_mnist text_agnews --rounds 1 --trials 1     # free plumbing check
  python -m wsp.run_b --provider claude-cli --model sonnet --datasets lenet_mnist --rounds 4 --trials 3

For every dataset the conditions are
  scratch             : the Stage A task (e.g. lenet_mnist), prompt unchanged
  repair_<fault>_...  : the same spec plus a damaged trained network to fix (faults in wsp/repair.py)
Every condition gets `--rounds` written attempts, each evaluated on the feedback data; the best (picked on feedback data) is
reported on test data, exactly as in Stage A. Repair prompts additionally show the damaged net and its feedback score.

Conditions are interleaved: trial t of every condition runs before trial t+1 of any, so a drift during the session hits all
conditions alike. The default cache is .wsp_cache_b, NOT the Stage A cache, so scratch trials are new same-session samples
rather than replays from an older session (pass --cache-dir .wsp_cache to reuse old ones on purpose).
Non-LLM baselines from the same damaged starts: python -m wsp.control_repair (free).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from . import repair
from . import write_lenet as lenet
from . import write_text as text_tasks
from .llm import MANUAL_HELP, add_llm_args, make_llm
from .mock import mock_write
from .run_a2 import round_stats, run_trial
from .write_tasks import PROMPT_VERSION

DATASETS = list(lenet.LENET_TASKS) + text_tasks.TEXT_TASKS
DEFAULT_FAULTS = ["conv2zero", "fcswap", "noise", "swap"]


def conditions(datasets, faults, scratch=True):
    """[(dataset, condition name, fault or None)], scratch first. Faults that do not apply to a dataset are skipped."""
    out = []
    for d in datasets:
        if scratch:
            out.append((d, d, None))
        out += [(d, repair.task_name(d, f), f) for f in faults if f in repair.faults_for(d)]
    return out


def summarize(curves, recs, start=None):
    means, n_scored = round_stats(curves)
    final = [None if np.isnan(c[-1]) else float(c[-1]) for c in curves]
    s = dict(mean_best_by_round=means, scored_trials_by_round=n_scored, per_trial_final=final,
             blocked_trials=sum(v is None for v in final), invalid_replies=sum(r["status"] == "invalid" for r in recs))
    if start is not None:
        done = [v for v in final if v is not None]
        s.update(start=start, per_trial_gain=[None if v is None else v - start["test"] for v in final],
                 trials_below_start=sum(v < start["test"] for v in done))
    return s


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_llm_args(ap)
    ap.set_defaults(cache_dir=".wsp_cache_b")
    ap.add_argument("--datasets", nargs="+", default=list(lenet.LENET_TASKS), choices=DATASETS)
    ap.add_argument("--faults", nargs="+", default=DEFAULT_FAULTS, choices=list(repair.LENET_FAULTS) + list(repair.TEXT_FAULTS),
                    help="LeNet: conv2zero fcswap scale noise; text: swap. Faults are applied only where they fit.")
    ap.add_argument("--no-scratch", action="store_true", help="repair conditions only (scratch run separately)")
    ap.add_argument("--source-net", type=int, default=0, help="which trained nets_lenet_e10 net per dataset is damaged")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--first-trial", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default="results/b")
    a = ap.parse_args()
    repair.SOURCE_NET = a.source_net

    conds = conditions(a.datasets, a.faults, scratch=not a.no_scratch)
    if not conds:
        ap.error("no conditions: the chosen faults do not apply to the chosen datasets")

    print("## Damaged starts (free; the repair prompt shows the 'feedback' score, test is never shown)")
    starts = {}
    for d, c, f in conds:
        if f:
            starts[c] = repair.start_record(c)
            s = starts[c]
            info = {k: v for k, v in s.items() if k not in ("feedback", "test", "clean_feedback", "clean_test", "fault")}
            print(f"  {c:32s} feedback {s['feedback']:.3f}  test {s['test']:.3f}  | undamaged test {s['clean_test']:.3f}  {info}")

    llm = make_llm(a, mock_fn=mock_write if a.provider == "mock" else None)
    run_dir = os.path.join(a.out, f"{a.provider}_{llm.model.replace('/', '_')}_{int(time.time())}")
    os.makedirs(run_dir, exist_ok=True)
    records_path = os.path.join(run_dir, "records.jsonl")
    open(records_path, "w").close()

    def saver(dataset, fault):
        def save(rec):
            rec.update(stage="B", dataset=dataset, condition="scratch" if fault is None else "repair", fault=fault,
                       source_net=a.source_net if fault and dataset in lenet.LENET_TASKS else None)
            with open(records_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return save

    curves = {c: [] for _, c, _ in conds}
    recs = {c: [] for _, c, _ in conds}
    waiting = False
    for t in range(a.first_trial, a.first_trial + a.trials):
        for d, c, f in conds:
            print(f"\n## trial {t}: {c}")
            curve, r = run_trial(llm, c, a.rounds, a.temperature, t, saver(d, f))
            recs[c] += r
            if curve is None:
                waiting = True
            else:
                curves[c].append(curve)

    summary = {c: summarize(curves[c], recs[c], starts.get(c)) for _, c, _ in conds if len(curves[c]) == a.trials}
    with open(os.path.join(run_dir, "summary.json"), "w") as fh:
        json.dump(dict(stage="B", provider=a.provider, model=llm.model, rounds=a.rounds, trials=a.trials,
                       first_trial=a.first_trial, source_net=a.source_net, prompt_version=PROMPT_VERSION,
                       complete=not waiting and len(summary) == len(conds), tasks=summary), fh, indent=1)
    if waiting or llm.pending:
        print(MANUAL_HELP.format(n=len(llm.pending), d=a.manual_dir))
        return

    print("\n=== Stage B summary: test accuracy of the best attempt so far (picked on feedback data), mean over trials ===")
    print(f"provider={a.provider} model={llm.model} rounds={a.rounds} trials={a.trials} source net={a.source_net}  "
          f"LLM calls={llm.calls} cache hits={llm.cache_hits}"
          + (f"  notional API-equivalent cost ${llm.notional_cost:.2f}" if llm.notional_cost else ""))
    for d in a.datasets:
        print(f"\n{d}")
        for dd, c, f in conds:
            if dd != d or c not in summary:
                continue
            s = summary[c]
            curve = " -> ".join("BLOCKED" if v is None else f"{v:.3f}" for v in s["mean_best_by_round"])
            finals = ", ".join("blk" if v is None else f"{v:.3f}" for v in s["per_trial_final"])
            line = f"  {'scratch' if f is None else f:10s} {curve}   finals [{finals}]"
            if f:
                st = s["start"]
                line += f"   start {st['test']:.3f} (undamaged {st['clean_test']:.3f}); below start {s['trials_below_start']}/{a.trials}"
            if s["invalid_replies"]:
                line += f"  [{s['invalid_replies']} invalid]"
            if s["blocked_trials"]:
                line += f"  [{s['blocked_trials']} blocked]"
            print(line)
    print("\nRead: repair beats scratch if its final is higher; repair *helps* only if it also beats its own start and the "
          "non-LLM search from the same start (python -m wsp.control_repair).")
    print(f"logs: {run_dir}")


if __name__ == "__main__":
    main()

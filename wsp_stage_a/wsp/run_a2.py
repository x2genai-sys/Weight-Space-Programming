"""A2 (WRITE): the programmer LLM hand-writes weights from a spec; we score them by running them.

  python -m wsp.run_a2 --provider gemini --tasks xor2d circle2d cartpole --rounds 1 --trials 3
  python -m wsp.run_a2 --provider openai --rounds 6          # feedback budget (= 'forward passes')

--rounds 1  : zero-shot, no environment feedback (paper's 0-forward-pass regime)
--rounds k  : after each attempt the harness runs the net, reports the score, and the LLM revises
"""
from __future__ import annotations

import argparse
import sys
import json
import os
import time

import numpy as np

from . import repair
from . import write_lenet as lenet
from . import write_text as text_tasks
from .llm import MANUAL_HELP, Blocked, PendingManual, add_llm_args, make_llm
from .mock import mock_write
from .make_nets import MIN_ACC, accuracy, sample, train_mlp_np  # noqa: F401
from .nets import init_mlp
from .serialize import parse_written_weights
from .write_tasks import PROMPT_VERSION, TASKS, base_prompt, compact_json, evaluate, feedback_section, spec


def held_out_module(task):
    """The module of a task with separate feedback and test data (LeNet, text, Stage B repair), else None (2D and CartPole)."""
    if task in repair.REPAIR_TASKS:
        return repair.adapter(task)
    if task in lenet.LENET_TASKS:
        return lenet
    return text_tasks if task in text_tasks.TEXT_TASKS else None


def score_attempt(task, text):
    """(state, error, score used for feedback and choosing the best, detail, reported score, compact json)."""
    mod = held_out_module(task)
    if mod is lenet:
        state, err = lenet.parse(text)
    elif mod is text_tasks:
        state, err = text_tasks.parse(task, text)
    elif mod is not None:  # Stage B repair: parsed as the underlying task
        state, err = mod.parse(text)
    else:
        state, err = parse_written_weights(text, spec(task))
    if state is None:
        return None, err, 0.0, "invalid", 0.0, None
    if mod:
        score, detail, held_out = mod.evaluate(task, state)
        return state, None, score, detail, held_out, mod.compact_json(state)
    score, detail = evaluate(task, state)
    return state, None, score, detail, score, compact_json(state)


def run_trial(llm, task, rounds, temperature, trial, save=lambda rec: None):
    """Returns (best-so-far curve, records). A blocked reply ends the trial: that round and later ones are NaN.
    The curve holds the reported score of the best attempt; for LeNet and text that is test accuracy, while "best" is chosen on
    the feedback data."""
    mod = held_out_module(task)
    prompt_of, feedback_of = (mod.base_prompt, mod.feedback_section) if mod else (base_prompt, feedback_section)
    history, best_curve, best, best_reported, records = [], [], 0.0, 0.0, []
    for r in range(1, rounds + 1):
        prompt = prompt_of(task) + feedback_of(history)
        try:
            text = llm.complete(prompt, temperature=temperature, sample_idx=trial * 100 + r)
        except PendingManual:
            return None, records  # manual mode: stop this trial until its response file exists
        except Blocked as e:
            records.append(dict(task=task, trial=trial, round=r, status="blocked", score=None, detail="blocked",
                                error=str(e), prompt=prompt, response=e.text, meta=e.meta,
                                provenance=getattr(llm, "last_meta", None)))
            save(records[-1])
            print(f"  {task} trial {trial} round {r}: BLOCKED by a safety classifier; not scored, trial stopped")
            return best_curve + [float("nan")] * (rounds - r + 1), records
        state, err, score, detail, reported, js = score_attempt(task, text)
        if score > best:
            best, best_reported = score, reported
        best_curve.append(best_reported)
        history.append(dict(json=js, score=score, detail=detail, error=err))
        records.append(dict(task=task, trial=trial, round=r, status="invalid" if err else "ok", score=score, detail=detail,
                            error=err, prompt=prompt, response=text, provenance=getattr(llm, "last_meta", None),
                            **(dict(test_score=reported) if mod else {})))
        if mod is text_tasks and state is not None:
            records[-1].update(text_tasks.extras(task, state))
        save(records[-1])
        shown = f"feedback acc {score:.3f}, test acc {reported:.3f}" if mod else detail
        print(f"  {task} trial {trial} round {r}: {'ERROR ' + err if err else shown}  (best {best_reported:.3f})")
    return best_curve, records


def trained_reference(task):
    """Gradient-trained net with the same architecture, scored by the same evaluator (a practical ceiling for hand-writing)."""
    t = TASKS[task]
    if t["kind"] != "cls":
        return None
    rng = np.random.default_rng(7)
    X, y = sample(t["target"], 4000, rng)
    return float(evaluate(task, train_mlp_np(X, y, t["layers"], 3000, 1e-2, rng))[0])


def round_stats(curves):
    """Per round: mean over the trials that were not blocked by then (None if all were), and how many those are."""
    c = np.asarray(curves, dtype=float)
    n = (~np.isnan(c)).sum(0)
    means = [float(np.nansum(c[:, i]) / n[i]) if n[i] else None for i in range(c.shape[1])]
    return means, n.tolist()


def main():
    sys.stdout.reconfigure(line_buffering=True)  # show progress live even when piped (| tee)
    ap = argparse.ArgumentParser()
    add_llm_args(ap)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS),
                    choices=list(TASKS) + list(lenet.LENET_TASKS) + text_tasks.TEXT_TASKS,
                    help="default: the 2D and CartPole tasks; LeNet tasks (need torch) and text_* tasks (flan-t5-small; need "
                         "transformers and datasets) must be named")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--first-trial", type=int, default=0,
                    help="index of the first trial. Trial k uses its own cached samples, so --first-trial 12 gives fresh samples "
                         "that do not reuse trials 0-11 (e.g. a same-session control)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default="results/a2")
    a = ap.parse_args()

    llm = make_llm(a, mock_fn=mock_write if a.provider == "mock" else None)
    run_dir = os.path.join(a.out, f"{a.provider}_{llm.model.replace('/', '_')}_{int(time.time())}")
    os.makedirs(run_dir, exist_ok=True)
    summary = {}
    records_path = os.path.join(run_dir, "records.jsonl")
    open(records_path, "w").close()

    def save(rec):  # written round by round, so a crash keeps everything finished so far
        with open(records_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def write_summary(complete):
        with open(os.path.join(run_dir, "summary.json"), "w") as fh:
            json.dump(dict(provider=a.provider, model=llm.model, rounds=a.rounds, trials=a.trials, first_trial=a.first_trial,
                           prompt_version=PROMPT_VERSION, complete=complete,
                           tasks=summary), fh, indent=1)

    for task in a.tasks:
        print(f"\n## {task}")
        curves, invalid, controls = [], 0, []
        for t in range(a.first_trial, a.first_trial + a.trials):
            c, recs = run_trial(llm, task, a.rounds, a.temperature, t, save)
            invalid += sum(r["status"] == "invalid" for r in recs)
            if c is not None:
                curves.append(c)
            if task in text_tasks.TEXT_TASKS:  # keyword control of the attempt that was picked as best
                ok = [r for r in recs if r["status"] == "ok"]
                picked = max(ok, key=lambda r: r["score"]) if ok and not np.isnan(c[-1] if c else np.nan) else None
                controls.append(picked and picked["keyword_test_score"])
        if len(curves) < a.trials:
            continue  # some trials still waiting on manual responses
        # baselines: random nets (same scale as standard init)
        extra = {}
        if task in lenet.LENET_TASKS:
            rnd, reference = lenet.random_baseline(task), lenet.trained_reference(task)
        elif task in text_tasks.TEXT_TASKS:
            b = text_tasks.baselines(task)
            rnd, reference = b["random"], b["trained_head"]
            extra = dict(label_word_baseline=b["label_words"], per_trial_keyword_control=controls)
        else:
            rng = np.random.default_rng(0)
            rnd = [evaluate(task, init_mlp(TASKS[task]["layers"], rng))[0] for _ in range(20)]
            reference = trained_reference(task)
        means, n_scored = round_stats(curves)
        final = [None if np.isnan(c[-1]) else c[-1] for c in curves]
        summary[task] = dict(mean_best_by_round=means, scored_trials_by_round=n_scored, per_trial_final=final,
                             blocked_trials=sum(v is None for v in final), invalid_replies=invalid,
                             random_baseline_mean=float(np.mean(rnd)), random_baseline_max=float(np.max(rnd)),
                             trained_reference=reference, **extra)
        write_summary(complete=False)
    if llm.pending:
        print(MANUAL_HELP.format(n=len(llm.pending), d=a.manual_dir))
        return
    write_summary(complete=True)

    print("\n=== A2 summary (score in [0,1]; best-so-far, mean over trials; LeNet/text = test accuracy) ===")
    print(f"provider={a.provider} model={llm.model} prompt=v{PROMPT_VERSION}  LLM calls={llm.calls} cache hits={llm.cache_hits}"
          + (f"  notional API-equivalent cost ${llm.notional_cost:.2f}" if llm.notional_cost else ""))
    for task, s in summary.items():
        nd = 3 if held_out_module(task) else 2
        curve = " -> ".join("BLOCKED" if v is None else f"{v:.{nd}f}" for v in s["mean_best_by_round"])
        if s["invalid_replies"]:
            curve += f"  [{s['invalid_replies']} invalid replies]"
        if s["blocked_trials"]:
            curve += f"  [{s['blocked_trials']}/{a.trials} trials blocked; scored per round: {s['scored_trials_by_round']}]"
        rnd_name = "random word lists" if task in text_tasks.TEXT_TASKS else "random nets"
        print(f"{task:10s} by round: {curve}   | {rnd_name}: mean {s['random_baseline_mean']:.2f}, max {s['random_baseline_max']:.2f}"
              + (f", gradient-trained {s['trained_reference']:.2f}" if s.get("trained_reference") is not None else ""))
        if "label_word_baseline" in s:
            kw = [v for v in s["per_trial_keyword_control"] if v is not None]
            print(f"{'':10s} label words only {s['label_word_baseline']:.3f}"
                  + (f" | written lists as plain keywords, no T5: {np.mean(kw):.3f}" if kw else ""))
    print(f"logs: {run_dir}")


if __name__ == "__main__":
    main()

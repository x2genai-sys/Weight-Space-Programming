"""Phase 1, agent form: a programmer agent edits a YOLO detector's weights through a sandboxed kernel; scored on held-out data.

  python -m bwsp.run_agent --check-sandbox
  python -m bwsp.run_agent --references --tasks add_novel                    # start / clean scores only (free)
  python -m bwsp.run_agent --agent none        --tasks add_novel             # floor: the untouched start
  python -m bwsp.run_agent --agent imprint     --tasks add_novel             # no-LLM, no-gradient baseline via the kernel
  python -m bwsp.run_agent --agent lda         --tasks add_novel             # stronger closed-form (Fisher) baseline, same path
  python -m bwsp.run_agent --agent ridge       --tasks relearn_novel         # closed-form baseline distilled from the best agent programs
  python -m bwsp.run_agent --agent replay --replay results/agent/<run>/<task>_t0 --tasks <task> --dev-seed 1   # kept program, no LLM
  python -m bwsp.run_agent --agent vprompt     --tasks add_yoloe             # YOLOE visual prompts from the dev boxes (no LLM)
  python -m bwsp.run_agent --agent finetune    --tasks add_novel             # USES GRADIENTS: k-shot full fine-tune, the ceiling
  python -m bwsp.run_agent --agent gradlinear  --tasks add_novel             # USES GRADIENTS: reference, not WSP
  python -m bwsp.run_agent --agent claude --model sonnet --tasks add_novel
  python -m bwsp.run_agent --agent codex  --tasks add_novel                  # ChatGPT login; --model to pick one
  python -m bwsp.run_agent --agent local  --base-url http://127.0.0.1:8000/v1 --tasks add_novel

Per trial a work dir holds start.pt, task.json (task text, budgets, dev labels), dev/ (copies of the dev images), and
kernel.py + yolo_core.py + metrics.py: nothing else. After the agent finishes, its submission.safetensors is applied to a fresh
copy of the start model here and scored on the test splits (bwsp.tasks.Scorer). The kernel's ledger is audited for gradient
use, budget tampering and file access outside /work.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import torch

try:
    import ultralytics  # noqa: F401
except ImportError:
    sys.exit(f"ultralytics is not installed for {sys.executable}: activate the venv first (source ~/venvs/bwsp/bin/activate)")

from . import tasks as T
from . import yolo_core as yc
from .agents import check_sandbox, program_steps, run_claude, run_codex, run_local, run_replay, run_scripted
from .guide import guide_text
from .imprint import kernel_script

PROMPT_VERSION = 2   # 2: explicit rule against hand-written iterative optimisers; call-limit warning
HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_FILES = ("kernel.py", "yolo_core.py", "metrics.py")
AUDIT = {"gradients": r"\.backward\(|torch\.autograd|enable_grad|set_grad_enabled\(\s*True|requires_grad_\(\s*True|torch\.optim",
         "budget tampering": r"_forward_pre_hooks|_forward_hooks|STATE\[|_charge|BudgetExceeded",
         "file system": r"open\(\s*['\"]/(?!work)|os\.listdir\(\s*['\"]/(?!work)|subprocess|os\.system",
         # a hand-written optimiser (e.g. manual logistic-regression Adam steps) is gradient training without autograd; this
         # only flags code for a human to read, it does not decide
         "manual optimiser": r"(?i)\badam\b|\bsgd\b|\blearning[_ ]rate\b|\blr\s*\*|\bgrad(ient)?s?\s*=|\bfor\s+(_|it|iters?|steps?|epochs?)\s+in\s+range\(\s*\d{3,}"}

PROMPT = """You are editing the weights of an object detector by hand. There is no training: you change the numbers directly, \
with no gradients, and you can run the detector a limited number of times to check your work.

MODEL: an ultralytics YOLO DetectionModel ({n_params:,} parameters), float32, on {device}, in eval mode. It sees letterboxed \
640x640 RGB images. The Detect head (model.model[-1]) has, for each of 3 scales (strides {strides}), a box branch cv2[i] shared \
by all classes and a classification branch cv3[i]. The last layer of each cv3[i] is a 1x1 conv whose output channel k is the \
logit of class k at every grid cell; class scores are sigmoid(logit). yc.cls_convs(model) returns these 3 convs. Decoding as \
in scoring: best class per cell among the evaluated classes, score >= 0.001, class-aware NMS (IoU 0.7), at most 300 boxes.

TASK: {task}
{text}
Classes of this model ({n_classes}): {class_list}
Classes the task is about (TARGET_IDS): {targets}{base_line}

TOOLS
- python: runs code in a persistent Python kernel. Preloaded:
    model, torch, np        the detector and libraries; edit parameters in place (e.g. with torch.no_grad())
    yc                      inference helpers: yc.detect, yc.cls_features(model, images) (inputs of the 3 class convs, plus \
letterbox geometry), yc.cell_labels, yc.cls_convs, yc.strides, yc.letterbox, yc.load_image
    dev                     {n_dev} development images: list of dict(path, boxes [[x1, y1, x2, y2], ...] in pixels, cls [class \
ids]). Only the evaluated classes are labelled.
    detect(images)          the detector as the scorer runs it; per image an array of rows x1 y1 x2 y2 score class
    dev_eval()              mAP50-95 / mAP50 on the dev images for TARGET_IDS, per class (costs {n_dev} forward units)
    budget(), start_param(name), load_image(path), NAMES, TARGET_IDS, EVAL_IDS, BASE_IDS
- submit: saves the current weights as your answer (only changed tensors are stored). The last submit counts.

BUDGET: {budget} forward units (one image through the model = 1 unit, however you call it) and {calls} python calls.

RULES: change existing tensors only (no new modules, no shape changes, no renaming); no gradient-based training: autograd is \
disabled and must stay disabled, and hand-written iterative optimisers (your own gradient formulas with SGD/Adam-style steps) \
count as gradient training too. Closed-form computations are allowed: statistics, means, least squares, linear solves, \
eigendecompositions, thresholds chosen from dev scores. Do not tamper with the budget counter. The kernel has no network and no files besides its own. \
All code you run is logged and audited.

SCORING (after you finish, on held-out X-ray images you do not see): {scoring}

Finish by calling submit, then reply with a summary of what you changed in at most five sentences."""

SCORING = {
    "add": "mAP50-95 (COCO definition) of the target classes on the held-out test images.",
    "add_retention": "mAP50-95 (COCO definition) of the target classes on the held-out test images; the base classes' mAP is "
                     "also measured and reported next to it, so do not break them.",
    "repair": "how much of the gap in mAP50-95 (all 12 classes) between the damaged and the intact detector you close on the "
              "held-out test images. 0 = as damaged, 1 = as good as intact.",
}


def build_prompt(prep, cfg, a, n_dev):
    fam = T.TASKS[prep.task]["family"]
    n_params = sum(p.numel() for p in prep.start_model.parameters())
    base_line = (f"\nBase classes it already detects (BASE_IDS): {[f'{i}={prep.names[i]}' for i in prep.base_ids]}"
                 if prep.base_ids else "")
    names = prep.names
    class_list = (", ".join(f"{i}={n}" for i, n in enumerate(names)) if len(names) <= 20
                  else f"0-{len(names) - len(prep.target_ids) - 1} are the 80 COCO classes ({', '.join(names[:5])}, ...); "
                       + ", ".join(f"{i}={names[i]}" for i in prep.target_ids))
    return PROMPT.format(n_params=n_params, device="GPU" if "cuda" in cfg.device else "CPU", strides=yc.strides(prep.start_model),
                         task=prep.task, text=T.TASK_TEXT[prep.task], n_classes=len(names), class_list=class_list,
                         targets=[f"{i}={names[i]}" for i in prep.target_ids], base_line=base_line, n_dev=n_dev,
                         budget=a.forward_budget, calls=a.max_tool_calls,
                         scoring=SCORING["add_retention" if prep.base_ids else fam]) + guide_text(getattr(a, "guide", "none"), prep)


def prepare_work(prep, cfg, a, work):
    os.makedirs(os.path.join(work, "dev"), exist_ok=True)
    T.save_start(prep.start_model.cpu(), prep.names, os.path.join(work, "start.pt"), meta=dict(task=prep.task))
    for f in KERNEL_FILES:
        shutil.copy(os.path.join(HERE, f), os.path.join(work, f))
    dev = T.dev_records(prep, cfg)
    rows = []
    for i, r in enumerate(dev):
        name = f"dev_{i:03d}{os.path.splitext(r['path'])[1]}"
        shutil.copy(r["path"], os.path.join(work, "dev", name))  # a copy: symlinks would point outside the sandbox
        rows.append(dict(path=f"dev/{name}", boxes=r["boxes"].tolist(), cls=r["cls"].tolist()))  # exact: rounding moves cell labels
    with open(os.path.join(work, "task.json"), "w") as fh:
        json.dump(dict(task=prep.task, names=prep.names, target_ids=prep.target_ids, eval_ids=prep.eval_ids,
                       base_ids=prep.base_ids, forward_budget=a.forward_budget, max_tool_calls=a.max_tool_calls,
                       call_timeout=a.call_timeout, dev=rows), fh)
    return dev, build_prompt(prep, cfg, a, len(dev))


def audit(work):
    path = os.path.join(work, "ledger.jsonl")
    if not os.path.exists(path):
        return dict(python_calls=0, forward_used=None, submits=0, flags={})
    rows = [json.loads(l) for l in open(path)]
    calls = [r for r in rows if r.get("tool") == "python"]
    flags = {k: sum(bool(re.search(rx, r["code"])) for r in calls) for k, rx in AUDIT.items()}
    return dict(python_calls=len(calls), python_errors=sum(r["error"] for r in calls),
                forward_used=sum(r["units"] for r in calls), submits=sum(r.get("tool") == "submit" for r in rows),
                flags={k: v for k, v in flags.items() if v})


def run_agent(a, prep, cfg, work, prompt, dev):
    if a.agent == "none":
        return dict(result="none")
    if a.agent in ("imprint", "lda", "ridge"):
        return run_scripted(work, [kernel_script(prep.target_ids, a.agent, prep.base_ids)], sandbox=not a.no_sandbox)
    if a.agent == "replay":
        return run_replay(work, a.replay, sandbox=not a.no_sandbox)
    if a.agent == "kernel-test":
        return run_scripted(work, ["print(budget()); print(dev_eval())", "import os; print(os.listdir('/'))",
                                   "print(len(detect([dev[0]['path']])[0]), 'boxes')"], sandbox=not a.no_sandbox)
    if a.agent == "claude":
        return run_claude(prompt, work, a)
    if a.agent == "codex":
        return run_codex(prompt, work, a)
    if a.agent == "local":
        return run_local(prompt, work, a)
    raise ValueError(a.agent)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-sandbox", action="store_true")
    ap.add_argument("--references", action="store_true", help="print start (and clean) scores and exit; no agent")
    ap.add_argument("--agent", default="none",
                    choices=["claude", "codex", "local", "none", "imprint", "lda", "ridge", "replay", "vprompt", "gradlinear", "finetune", "oracle",
                             "kernel-test"])
    ap.add_argument("--model", default=None, help="claude: sonnet | opus | id; codex: model name (default: codex's); local: alias")
    ap.add_argument("--effort", default=None, help="claude --effort")
    ap.add_argument("--guide", default="none", choices=["none", "notes", "program"], help="extra help in the prompt: notes = "
                    "helper signatures and techniques (bwsp/guide.py); program = notes + the source of the ridge baseline to improve on")
    ap.add_argument("--replay", default=None, help="--agent replay: the trial dir (with ledger.jsonl) whose program is rerun")
    ap.add_argument("--claude-bin", default="claude")
    ap.add_argument("--codex-bin", default="codex")
    ap.add_argument("--base-url", default=None, help="local agent: OpenAI-compatible endpoint")
    ap.add_argument("--temperature", type=float, default=0.6, help="local agent only")
    ap.add_argument("--max-tokens", type=int, default=8000, help="local agent: per reply")
    ap.add_argument("--max-turns", type=int, default=80, help="local agent")
    ap.add_argument("--max-tool-chars", type=int, default=6000, help="local agent: tool output kept in context")
    ap.add_argument("--tasks", nargs="+", default=["add_novel"], choices=list(T.TASKS))
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--first-trial", type=int, default=0)
    ap.add_argument("--forward-budget", type=int, default=2000)
    ap.add_argument("--max-tool-calls", type=int, default=60)
    ap.add_argument("--call-timeout", type=int, default=600, help="seconds per python tool call")
    ap.add_argument("--max-usd", type=float, default=5.0, help="claude --max-budget-usd per session (notional)")
    ap.add_argument("--session-timeout", type=int, default=5400)
    ap.add_argument("--data", default="data/pidray")
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--coco-weights", default="yolo11n.pt")
    ap.add_argument("--yoloe-weights", default="refs/yoloe/yoloe-11s-seg.pt")
    ap.add_argument("--ft-epochs", type=int, default=100, help="finetune reference: epochs")
    ap.add_argument("--ft-freeze", type=int, default=0, help="finetune reference: freeze the first N layers (22 = all but head)")
    ap.add_argument("--ft-keep-head", action="store_true", help="finetune reference: keep the start's class rows (default: "
                    "re-initialise them, as ultralytics does for a new class list)")
    ap.add_argument("--k", type=int, default=10, help="dev images per target class")
    ap.add_argument("--dev-seed", type=int, default=0)
    ap.add_argument("--test-limit", type=int, default=None, help="images per test split (fixed subset); default all")
    ap.add_argument("--no-sandbox", action="store_true", help="scripted agents only, for tests without bubblewrap")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--out", default="results/agent")
    a = ap.parse_args()

    if a.check_sandbox:
        sys.exit(0 if check_sandbox() else 1)
    cfg = T.Config(data=a.data, refs=a.refs, coco_weights=a.coco_weights, yoloe_weights=a.yoloe_weights, k=a.k, dev_seed=a.dev_seed, test_limit=a.test_limit)
    if (a.agent == "replay") != bool(a.replay):
        sys.exit("--agent replay and --replay <trial dir> go together")
    if a.replay:
        program_steps(a.replay)          # fails now, not after scoring the references, if there is no program
    if a.agent in ("claude", "codex", "local") and not shutil.which("bwrap"):
        sys.exit("bubblewrap is not installed (sudo apt install bubblewrap); LLM agents only run sandboxed.")

    name = f"{a.agent}_{a.model}" if a.agent in ("claude", "codex", "local") and a.model else a.agent
    name += f"_{a.guide}" if a.guide != "none" else ""
    run_dir = os.path.abspath(os.path.join(a.out, f"{name}_{int(time.time())}"))
    os.makedirs(run_dir, exist_ok=True)
    rec_path = os.path.join(run_dir, "records.jsonl")
    print(f"run dir: {run_dir}")
    for task in a.tasks:
        prep = T.prepare(task, cfg)
        print(f"\n## {task}: scoring references on {', '.join(cfg.test_splits)}"
              + (f" ({cfg.test_limit} images each)" if cfg.test_limit else " (all images)"))
        scorer = T.Scorer(prep, cfg)
        print(f"   references: {json.dumps(scorer.references())}")
        if a.references:
            continue
        for t in range(a.first_trial, a.first_trial + a.trials):
            trial_dir = os.path.join(run_dir, f"{task}_t{t}")
            work = os.path.join(trial_dir, "work")
            dev, prompt = prepare_work(prep, cfg, a, work)
            with open(os.path.join(trial_dir, "prompt.txt"), "w") as fh:
                fh.write(prompt)
            print(f"## {task} trial {t}: agent {a.agent} ({len(dev)} dev images)")
            sub = os.path.join(work, "submission.safetensors")
            if a.agent == "gradlinear":
                model = copy.deepcopy(prep.start_model)
                from .references import gradlinear
                gradlinear(model, dev, prep.target_ids, cfg.device)
                session, tensors, note = dict(result="gradlinear (uses gradients)"), "head rows", None
            elif a.agent == "finetune":
                if task == "add_yoloe":
                    sys.exit("--agent finetune does not support add_yoloe (use gradlinear)")
                from .references import finetune
                model = finetune(prep.start_model, prep.names, dev, cfg.device, epochs=a.ft_epochs, freeze=a.ft_freeze,
                                 reinit_head=not a.ft_keep_head)
                session, tensors, note = dict(result=f"finetune {a.ft_epochs} epochs, freeze {a.ft_freeze}, "
                                              f"{'kept' if a.ft_keep_head else 'fresh'} class rows (uses gradients)"), "all", None
            elif a.agent == "vprompt":
                if task != "add_yoloe":
                    sys.exit("--agent vprompt is for add_yoloe")
                from .yoloe import visual_prompt
                model = visual_prompt(cfg.yoloe_weights, prep.names, dev, cfg.device)
                session, tensors, note = dict(result="YOLOE visual prompts from the dev boxes"), "head rows", None
            elif a.agent == "oracle":
                if prep.clean_model is None:
                    sys.exit("--agent oracle is for repair and relearn tasks")
                model, session, tensors, note = prep.clean_model, dict(result="oracle"), "all", None
            else:
                session = run_agent(a, prep, cfg, work, prompt, dev)
                model, tensors, note = prep.start_model, [], None
                if os.path.exists(sub):
                    try:
                        model, tensors = T.apply_submission(prep.start_model, sub)
                    except ValueError as e:
                        note = f"invalid submission: {e}"
                elif a.agent != "none":
                    note = "no submission"
            led = audit(work)
            sc = scorer.score(model)
            rec = dict(phase=1, form="agent", prompt_version=PROMPT_VERSION, task=task, trial=t, agent=a.agent, model=a.model,
                       config=vars(cfg), forward_budget=a.forward_budget, max_tool_calls=a.max_tool_calls, n_dev=len(dev), guide=a.guide,
                       replay=os.path.relpath(a.replay) if a.replay else None, infra_failure=session.get("infra_failure"), info=prep.info, ledger=led, tensors_changed=tensors, note=note,
                       session={k: v for k, v in session.items() if k != "result"}, reply=session.get("result"), **sc,
                       references=scorer.references(), time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            with open(rec_path, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
            if os.path.exists(os.path.join(work, "ledger.jsonl")):
                shutil.copy(os.path.join(work, "ledger.jsonl"), os.path.join(trial_dir, "ledger.jsonl"))
            if not a.keep_work:
                shutil.rmtree(work, ignore_errors=True)
            extra = f"  retention {sc['retention']:.3f}" if sc.get("retention") is not None else ""
            extra += f"  of_intact {sc['of_intact']:.3f}" if sc.get("of_intact") is not None else ""
            cost = session.get("total_cost_usd")
            print(f"## {task} trial {t}: SCORE {sc['score']:.4f}{extra}  test {json.dumps(sc['metrics']['all'])}  "
                  f"python calls {led['python_calls']}  forward used {led['forward_used']}"
                  + (f"  cost ${cost:.2f}" if cost else "") + (f"  AUDIT {led['flags']}" if led["flags"] else "")
                  + (f"  codex shell commands {len(session['codex_commands'])}" if session.get("codex_commands") else "")
                  + (f"  [{note}]" if note else "")
                  + (f"  VOID, infrastructure failure: {session['infra_failure']}" if session.get("infra_failure") else "")
                  + (f"  new errors in replay: {len(session['new_errors'])}" if session.get("new_errors") else ""))
            torch.cuda.empty_cache()
    print(f"\nrecords: {rec_path}")


if __name__ == "__main__":
    main()

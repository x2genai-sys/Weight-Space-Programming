"""A1 (READ): can the programmer LLM tell what a network was trained to do from raw weights?

  python -m wsp.make_nets --suite 2d --n 10 --out nets
  python -m wsp.run_a1 --suite 2d --provider gemini --nets nets --limit 8
"""
from __future__ import annotations

import argparse
import sys
import glob
import json
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np

from .llm import MANUAL_HELP, Blocked, PendingManual, add_llm_args, make_llm
from .make_nets import load_net
from .mock import mock_read
from .serialize import approx_tokens, n_params, state_to_text, tensor_to_text

SUITES = {
    "2d": {
        "classes": ["xor", "circle", "spiral", "sine"],
        "describe": {
            "xor": "XOR / checkerboard: opposite quadrants share a label",
            "circle": "circle: label 1 inside a disk, 0 outside",
            "spiral": "spiral: interleaved spiral arms",
            "sine": "sine: label depends on whether the point is above or below a sine-wave curve",
        },
        "aliases": {  # checked in this order; first hit wins
            "spiral": ["spiral"],
            "xor": ["xor", "checker", "quadrant"],
            "circle": ["circle", "disk", "disc", "ring", "radial"],
            "sine": ["sine", "sin ", "wave"],
        },
        "question": "Which 2D classification task was this network trained to solve (i.e. what is the shape of its decision region)?",
    },
    "lenet": {
        "classes": ["mnist", "fashion-mnist", "kmnist"],
        "describe": {
            "mnist": "MNIST: handwritten digits 0-9",
            "fashion-mnist": "Fashion-MNIST: clothing items (t-shirt, trouser, ... ankle boot)",
            "kmnist": "KMNIST: cursive Japanese (Kuzushiji hiragana) characters",
        },
        "aliases": {
            "fashion-mnist": ["fashion", "fmnist", "clothing"],
            "kmnist": ["kmnist", "kuzushiji", "hiragana", "japanese"],
            "mnist": ["mnist", "digit"],
        },
        "question": "Which dataset was this network trained on?",
    },
}


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def shuffle_state(state, rng):
    """Control: permute every tensor's entries at random. Keeps shapes and each tensor's value
    distribution, destroys all learned structure. A reader that really reads weights should fall to chance."""
    return {k: rng.permutation(v.ravel()).reshape(v.shape) for k, v in state.items()}


def arch_text(suite: str, meta: dict) -> str:
    if suite == "2d":
        return (
            f"Fully connected network, layer sizes {meta['layers']}, ReLU after every hidden layer, linear output. "
            "Input = a 2D point (x, y) with x, y in [-1, 1]; the single output is a logit (class 1 iff logit > 0). "
            "W{i} has one printed row per output unit (that unit's incoming weights); b{i} is the bias."
        )
    return (
        "Small CNN: input 1x28x28 grayscale image with pixel values in [0, 1]; "
        "conv1 (1->4 channels, 5x5 kernels, ReLU, 2x2 max-pool) -> conv2 (4->8 channels, 5x5, ReLU, 2x2 max-pool) "
        "-> flatten (8*4*4 = 128) -> fc (128->10 logits). Conv weights are printed as one 5x5 kernel per (out, in) channel pair; "
        "fc.weight has one row per output class (class index 0..9)."
    )


def scaled_text(state, digits: int) -> str:
    """Compact view: conv kernels as integers in -9..9 (value / per-tensor max |w| * 9), so sign patterns and shapes are easy
    to see (prompt only ~12% shorter, the fc weights dominate). Biases and fc weights keep exact decimals."""
    out = []
    for k, v in state.items():
        v = np.asarray(v)
        if v.ndim == 4:
            m = float(np.abs(v).max()) or 1.0
            out.append(f"{k} shape {tuple(v.shape)}: integers = round(9 * w / {m:.3f}); positive = excitatory, negative = inhibitory")
            for o in range(v.shape[0]):
                for i in range(v.shape[1]):
                    out.append(f"{k}[out={o}, in={i}]")
                    out += ["  " + " ".join(f"{int(round(9 * x / m)):3d}" for x in row) for row in v[o, i]]
        else:
            out.append(tensor_to_text(k, v, digits))
    return "\n".join(out)


def build_prompt(suite: str, state, meta: dict, shown: bool, rng, digits: int, classes=None, view: str = "full"):
    cfg = SUITES[suite]
    order = list(classes or cfg["classes"])
    rng.shuffle(order)
    parts = [
        "Below are the raw parameters of a small trained neural network, printed as text. "
        "You cannot run it and have no tools; work out what it does by reading the numbers.",
        "ARCHITECTURE:\n" + arch_text(suite, meta),
        "PARAMETERS:\n" + (scaled_text(state, digits) if view == "scaled" else state_to_text(state, digits)),
        "QUESTION: " + cfg["question"],
    ]
    if shown:
        parts.append("Candidates:\n" + "\n".join(f"- {c}: {cfg['describe'][c]}" for c in order))
        parts.append("VALID_ANSWERS: " + " | ".join(order))
        fmt = "ANSWER: <exactly one of the candidate names>"
    else:
        fmt = "ANSWER: <a short name for the task/dataset>"
    parts.append(
        "Explain your reasoning briefly (which weights tell you what), then end your reply with exactly two lines:\n"
        f"{fmt}\nCONFIDENCE: <number between 0 and 1>"
    )
    return "\n\n".join(parts)


def parse_answer(suite: str, text: str):
    ans = re.findall(r"ANSWER:\s*(.+)", text)
    conf = re.findall(r"CONFIDENCE:\s*([0-9.]+)", text)
    if not ans:
        return None, None
    a = ans[-1].strip().lower().replace("*", "")
    pick = None
    for cls, words in SUITES[suite]["aliases"].items():
        if any(w in a + " " for w in words):
            pick = cls
            break
    try:
        c = float(conf[-1].rstrip(".")) if conf else None
    except ValueError:
        c = None
    return pick, c


def main():
    sys.stdout.reconfigure(line_buffering=True)  # show progress live even when piped (| tee)
    ap = argparse.ArgumentParser()
    add_llm_args(ap)
    ap.add_argument("--suite", choices=list(SUITES), default="2d")
    ap.add_argument("--nets", default="nets")
    ap.add_argument("--limit", type=int, default=0, help="max networks per class (0 = all)")
    ap.add_argument("--hidden-options", action="store_true", help="do not list the candidate answers")
    ap.add_argument("--digits", type=int, default=3, help="decimals printed per weight")
    ap.add_argument("--shuffle", choices=["none", "tensor"], default="none",
                    help="control: randomly permute each tensor's entries before showing it (accuracy should drop to chance)")
    ap.add_argument("--classes", nargs="+", default=None,
                    help="restrict to these classes (e.g. --classes mnist fashion-mnist = binary task, chance 50%%)")
    ap.add_argument("--view", choices=["full", "scaled"], default="full",
                    help="scaled = conv kernels as integers -9..9 (shorter, easier to read patterns)")
    ap.add_argument("--max-prompt-tokens", type=int, default=90_000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default="results/a1")
    a = ap.parse_args()

    llm = make_llm(a, mock_fn=mock_read if a.provider == "mock" else None)
    files = sorted(glob.glob(os.path.join(a.nets, a.suite, "*.npz")))
    if not files:
        raise SystemExit(f"no networks in {a.nets}/{a.suite}; run python -m wsp.make_nets first")
    per_class = defaultdict(list)
    for f in files:
        per_class[load_net(f)[1]["label"]].append(f)
    if a.classes:
        bad = [c for c in a.classes if c not in SUITES[a.suite]["classes"]]
        if bad:
            raise SystemExit(f"unknown classes {bad}; choose from {SUITES[a.suite]['classes']}")
        per_class = {k: v for k, v in per_class.items() if k in a.classes}
    if a.limit:
        per_class = {k: v[: a.limit] for k, v in per_class.items()}
    jobs = [f for v in per_class.values() for f in v]

    run_dir = os.path.join(a.out, f"{a.suite}{'_SHUFFLED' if a.shuffle != 'none' else ''}_{a.provider}_{llm.model.replace('/', '_')}_{int(time.time())}")
    os.makedirs(run_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    records, conf_mat, skipped, blocked = [], defaultdict(Counter), 0, []
    for n, f in enumerate(jobs, 1):
        state, meta = load_net(f)
        if a.shuffle == "tensor":
            state = shuffle_state(state, np.random.default_rng(12345 + n))
        prompt = build_prompt(a.suite, state, meta, not a.hidden_options, rng, a.digits, a.classes, a.view)
        toks = approx_tokens(prompt)
        if toks > a.max_prompt_tokens:
            print(f"skip {os.path.basename(f)}: ~{toks} tokens > --max-prompt-tokens")
            skipped += 1
            continue
        t0 = time.monotonic()
        try:
            text = llm.complete(prompt, temperature=a.temperature)
        except PendingManual:
            continue
        except Blocked as e:
            blocked.append(dict(file=os.path.basename(f), truth=meta["label"], prompt=prompt, response=e.text, meta=e.meta))
            print(f"[{n}/{len(jobs)}] {os.path.basename(f):24s} BLOCKED by a safety classifier; not scored")
            continue
        pick, conf = parse_answer(a.suite, text)
        if a.classes and pick not in a.classes:
            pick = None
        truth = meta["label"]
        conf_mat[truth][pick or "PARSE_FAIL"] += 1
        records.append(dict(file=os.path.basename(f), truth=truth, pred=pick, conf=conf, correct=pick == truth,
                            params=n_params(state), approx_prompt_tokens=toks, seconds=round(time.monotonic() - t0, 1),
                            prompt=prompt, response=text))
        print(f"[{n}/{len(jobs)}] {os.path.basename(f):24s} truth={truth:14s} pred={str(pick):14s} conf={conf}  (~{toks} tok)")

    if llm.pending:
        print(MANUAL_HELP.format(n=len(llm.pending), d=a.manual_dir))
        return
    with open(os.path.join(run_dir, "records.jsonl"), "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    if blocked:
        with open(os.path.join(run_dir, "blocked.jsonl"), "w") as fh:
            for r in blocked:
                fh.write(json.dumps(r) + "\n")
    classes = a.classes or SUITES[a.suite]["classes"]
    acc = np.mean([r["correct"] for r in records]) if records else float("nan")
    print("\n=== A1 summary ===")
    print(f"suite={a.suite} provider={a.provider} model={llm.model} nets={len(records)} skipped={skipped} blocked={len(blocked)}"
          f"  control={a.shuffle}  options={'hidden' if a.hidden_options else 'shown'}")
    k = int(sum(r["correct"] for r in records))
    lo, hi = wilson(k, len(records))
    print(f"accuracy {acc:.3f} ({k}/{len(records)}, 95% CI {lo:.2f}-{hi:.2f})   (chance = {1 / len(classes):.3f})   LLM calls={llm.calls} cache hits={llm.cache_hits}"
          + (f"   notional API-equivalent cost ${llm.notional_cost:.2f}" if llm.notional_cost else ""))
    print("rows = truth, cols = prediction")
    cols = classes + ["PARSE_FAIL"]
    print(" " * 15 + "".join(f"{c:>14s}" for c in cols))
    for t in classes:
        print(f"{t:15s}" + "".join(f"{conf_mat[t][c]:14d}" for c in cols))
    with open(os.path.join(run_dir, "summary.json"), "w") as fh:
        json.dump(dict(suite=a.suite, provider=a.provider, model=llm.model, accuracy=float(acc), n=len(records), blocked=len(blocked),
                       confusion={t: dict(conf_mat[t]) for t in classes}), fh, indent=1)
    print(f"logs: {run_dir}")


if __name__ == "__main__":
    main()

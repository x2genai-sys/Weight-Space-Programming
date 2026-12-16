"""Non-LLM search on the T5 output layer: how many evaluations does a simple search need to match Claude?

The literature compares LLM weight-writing with equal-budget black-box search (tractor study, arXiv 2611.21958: a (1+1)
evolution strategy at 25 and 1,000 evaluations). Here the same idea for the text tasks. The search edits the same object Claude
writes (at most 20 weighted words and a bias per class) and is scored by the same code:

  start    : label words (one word per class, weight 1), i.e. what the prompt itself gives away.
  move     : one of (a) add a word to a class, drawn from the 50 nearest whole-word neighbours of that class's label word in
             T5's output weights (the same pool as paper/baseline_neighbors.py), (b) change one weight by N(0, 0.3),
             (c) drop a word, (d) change one bias by N(0, 0.2).
  accept   : if accuracy on the 2,000 feedback texts does not go down (ties accepted, so it can drift).
  report   : test accuracy of the best state, at budgets of 4 (= Claude's 4 rounds), 10, 30, 100 and 300 evaluations.

  python -m wsp.control_text_search | tee logs/a2text_search_control.txt
"""
from __future__ import annotations

import argparse
import copy

import numpy as np

from . import write_text as T

BUDGETS = (4, 10, 30, 100, 300)


def neighbour_pool(k: int = 50):
    tok, E = T._tokenizer(), T._output_matrix()
    vocab = {i: w[1:] for w, i in tok.get_vocab().items() if w.startswith("▁") and w[1:].isascii() and w[1:].isalpha()}
    ids = np.array(sorted(i for i, w in vocab.items() if len(w) > 2 and T.token_id(w) == i))
    unit = E / np.linalg.norm(E, axis=1, keepdims=True)
    pools = {}
    for task in T.TEXT_TASKS:
        d = T.DATASETS[task]
        pools[task] = {}
        for cls, label in zip(d["classes"], d["label_words"]):
            near = ids[np.argsort(-(unit[ids] @ unit[T.token_id(label)]))]
            pools[task][cls] = [vocab[i] for i in near if vocab[i] != label][:k]
    return pools


def propose(state, pool, rng):
    s = copy.deepcopy(state)
    cls = list(s)[rng.integers(len(s))]
    words = s[cls]["words"]
    move = rng.integers(4)
    if move == 0 and len(words) < T.MAX_WORDS:
        cand = [w for w in pool[cls] if w not in words]
        if cand:
            words[cand[rng.integers(len(cand))]] = float(rng.uniform(0.2, 1.0))
    elif move == 1:
        w = list(words)[rng.integers(len(words))]
        words[w] += float(rng.normal(0, 0.3))
    elif move == 2 and len(words) > 1:
        del words[list(words)[rng.integers(len(words))]]
    else:
        s[cls]["bias"] += float(rng.normal(0, 0.2))
    return s


def search(task, pool, budget, seed, start=None, budgets=BUDGETS):
    """Returns {budget: test accuracy of the best state after that many evaluations}. The start state counts as evaluation 1.
    start: default the label-word head; Stage B passes a damaged head (wsp/control_repair.py)."""
    rng = np.random.default_rng(seed)
    cur = copy.deepcopy(start) if start is not None else T.label_word_state(task)
    cur_fb = T.accuracy(task, cur, "feedback")
    best, best_fb, out = cur, cur_fb, {}
    for n in range(1, budget + 1):
        if n > 1:
            cand = propose(cur, pool, rng)
            fb = T.accuracy(task, cand, "feedback")
            if fb >= cur_fb:
                cur, cur_fb = cand, fb
                if fb > best_fb:
                    best, best_fb = cand, fb
        if n in budgets:
            out[n] = T.accuracy(task, best, "test")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tasks", nargs="+", default=T.TEXT_TASKS)
    a = ap.parse_args()
    pools = neighbour_pool()
    print("test accuracy of the best state, mean over seeds (sd); start = label words; compare with README 'A2 text' tables")
    for task in a.tasks:
        runs = [search(task, pools[task], max(BUDGETS), seed) for seed in range(a.seeds)]
        print(f"{task:13s} label words {T.accuracy(task, T.label_word_state(task)):.3f} | "
              + "  ".join(f"{b} evals: {np.mean([r[b] for r in runs]):.3f} ({np.std([r[b] for r in runs]):.3f})" for b in BUDGETS),
              flush=True)


if __name__ == "__main__":
    main()

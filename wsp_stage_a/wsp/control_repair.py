"""Stage B control, no LLM: how far does blind search get from the SAME damaged start the programmer is asked to repair?

The tractor study (arXiv 2611.21958) compared LLM repair with an equal-budget (1+1) evolution strategy. Here:
  LeNet : (1+1)-ES. A candidate = best-so-far + N(0, (scale x each tensor's sd)^2); kept if feedback accuracy goes up.
  text  : the same local search as wsp/control_text_search.py (add / reweight / drop a word, move a bias), started from the
          damaged head instead of the label-word head.
Budget = evaluations AFTER the start, i.e. comparable to the programmer's written attempts (`run_b --rounds 4` = 4). The start
is evaluated for free in both cases. Reported: test accuracy of the best state (picked on feedback), mean over seeds.

  python -m wsp.control_repair | tee logs/b_control_repair.txt                  # all datasets, default faults (~15-25 min CPU)
  python -m wsp.control_repair --datasets lenet_mnist --faults noise --seeds 3   # quick look
"""
from __future__ import annotations

import argparse

import numpy as np

from . import repair
from . import write_lenet as L
from .run_b import DATASETS, DEFAULT_FAULTS, conditions

BUDGETS = (4, 25, 100, 1000)
TEXT_BUDGETS = (4, 25, 100, 300)  # a text evaluation is ~50x slower than a LeNet one
SCALES = (0.03, 0.1, 0.3)


def es_lenet(task, start, budgets, seed, scale):
    """{budget: test accuracy of the best state after that many candidates}."""
    Xf, yf = L._data(L.LENET_TASKS[task])["feedback"]
    fb = lambda st: float((L.predict(st, Xf) == yf).float().mean())
    rng = np.random.default_rng(seed)
    best, best_fb, out = start, fb(start), {}
    for n in range(1, max(budgets) + 1):
        cand = {k: v + rng.normal(0, scale * (v.std() + 1e-8), v.shape) for k, v in best.items()}
        a = fb(cand)
        if a > best_fb:
            best, best_fb = cand, a
        if n in budgets:
            out[n] = L.accuracy(task, best, "test")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--faults", nargs="+", default=DEFAULT_FAULTS, choices=list(repair.LENET_FAULTS) + list(repair.TEXT_FAULTS))
    ap.add_argument("--source-net", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budgets", nargs="+", type=int, default=list(BUDGETS), help="LeNet")
    ap.add_argument("--text-budgets", nargs="+", type=int, default=list(TEXT_BUDGETS))
    ap.add_argument("--text-seeds", type=int, default=5)
    a = ap.parse_args()
    repair.SOURCE_NET = a.source_net
    budgets = sorted(a.budgets)
    pools = None
    print(f"test accuracy, mean over {a.seeds} seeds; budget = evaluations after the damaged start; source net {a.source_net}")
    for base, cond, fault in conditions(a.datasets, a.faults, scratch=False):
        s = repair.start(cond)
        head = f"{cond:32s} start {s['test']:.3f} (undamaged {s['clean_test']:.3f}) |"
        if base in L.LENET_TASKS:
            for scale in SCALES:
                runs = [es_lenet(base, s["state"], budgets, seed, scale) for seed in range(a.seeds)]
                print(f"{head} ES sd x{scale:<4} " + "  ".join(f"{b}: {np.mean([r[b] for r in runs]):.3f}" for b in budgets),
                      flush=True)
        else:
            from .control_text_search import neighbour_pool, search
            pools = pools or neighbour_pool()
            tb = sorted(a.text_budgets)  # search() counts the start as evaluation 1
            runs = [search(base, pools[base], max(tb) + 1, seed, start=s["state"], budgets=[b + 1 for b in tb])
                    for seed in range(a.text_seeds)]
            print(f"{head} search ({a.text_seeds} seeds) " + "  ".join(f"{b}: {np.mean([r[b + 1] for r in runs]):.3f}" for b in tb),
                  flush=True)


if __name__ == "__main__":
    main()

"""No-LLM readers for the MLP suites (2d, tab): how much of the A1 task is solvable without reading structure?

  python -m wsp.baseline_read --suite 2d  --nets nets
  python -m wsp.baseline_read --suite tab --nets nets_tab

Readers (leave-one-out over the nets; nearest centroid on standardized features, and 1-nearest-neighbour):
  value-stats  : per-tensor value statistics (mean, sd, mean |w|, max |w|, share > 0, 5 quantiles). These are IDENTICAL for
                 the real nets and for every control we run (--shuffle tensor / neuron / readout keep each tensor's values),
                 so this is the 'eligibility' check of Kumar & Najan (arXiv 2611.29120, E1): if it is well above chance, an LLM
                 that scores above chance on a control may be reading these statistics, not the network.
  input-layer  : (tab only) per-input importance, the column norms of W1 in input order. Invariant to neuron permutation;
                 needs the input order, i.e. what the input names give an LLM.
  function     : runs the net on random inputs and compares its decisions with each task's rule. The ceiling (the label
                 is literally what the net computes); not a weight reader.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

from . import data2d, datatab
from .make_nets import load_net
from .nets import mlp_forward


def value_stats(state):
    f = []
    for k in sorted(state):
        v = np.ravel(state[k])
        f += [v.mean(), v.std(), np.abs(v).mean(), np.abs(v).max(), (v > 0).mean(), *np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])]
    return np.array(f)


def input_layer(state):
    return np.linalg.norm(state["W1"], axis=0)


def loo(F, y):
    """Leave-one-out accuracy of nearest centroid and 1-NN on z-scored features."""
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    classes = sorted(set(y))
    nc = nn = 0
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        cents = {c: F[m & (y == c)].mean(0) for c in classes}
        nc += min(cents, key=lambda c: np.linalg.norm(F[i] - cents[c])) == y[i]
        d = np.linalg.norm(F[m] - F[i], axis=1)
        nn += y[m][d.argmin()] == y[i]
    return nc / len(y), nn / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["2d", "tab"], default="2d")
    ap.add_argument("--nets", default="nets")
    a = ap.parse_args()
    mod = data2d if a.suite == "2d" else datatab
    files = sorted(glob.glob(os.path.join(a.nets, a.suite, "*.npz")))
    if not files:
        raise SystemExit(f"no nets in {a.nets}/{a.suite}")
    nets = [load_net(f) for f in files]
    y = np.array([m["label"] for _, m in nets])
    chance = 1 / len(set(y))
    print(f"{a.suite}: {len(y)} nets, {len(set(y))} classes, chance {chance:.2f}")
    readers = {"value-stats (same on all controls)": np.stack([value_stats(s) for s, _ in nets])}
    if a.suite == "tab":
        readers["input-layer (needs input order)"] = np.stack([input_layer(s) for s, _ in nets])
    for name, F in readers.items():
        nc, nn = loo(F, y)
        print(f"  {name:38s} nearest centroid {nc:.3f}   1-NN {nn:.3f}")
    X = mod.sample(mod.TASKS[0], 4000, np.random.default_rng(777))[0]
    agree = [max(mod.TASKS, key=lambda t: ((mlp_forward(s, X)[:, 0] > 0) == mod.label(t, X).astype(bool)).mean()) for s, _ in nets]
    print(f"  {'function (ceiling, not a weight reader)':38s} {np.mean(np.array(agree) == y):.3f}")


if __name__ == "__main__":
    main()

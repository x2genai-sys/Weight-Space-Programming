"""Train the A1 'target' networks. 2D suite uses a pure-numpy trainer (no torch).

  python -m wsp.make_nets --suite 2d --n 10 --out nets
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np

from .data2d import TASKS, sample
from .nets import init_mlp, mlp_forward

MIN_ACC = {"xor": 0.95, "circle": 0.95, "spiral": 0.85, "sine": 0.95}


def train_mlp_np(X, y, layers: List[int], steps: int, lr: float, rng):
    st = init_mlp(layers, rng)
    n = len(layers) - 1
    m = {k: np.zeros_like(v) for k, v in st.items()}
    v2 = {k: np.zeros_like(v) for k, v in st.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        hs, zs, h = [X], [], X
        for i in range(1, n + 1):
            z = h @ st[f"W{i}"].T + st[f"b{i}"]
            zs.append(z)
            h = np.maximum(z, 0) if i < n else z
            hs.append(h)
        p = 1.0 / (1.0 + np.exp(-np.clip(h[:, 0], -30, 30)))
        dz = ((p - y) / len(y))[:, None]
        grads = {}
        for i in range(n, 0, -1):
            grads[f"W{i}"] = dz.T @ hs[i - 1]
            grads[f"b{i}"] = dz.sum(0)
            if i > 1:
                dz = (dz @ st[f"W{i}"]) * (zs[i - 2] > 0)
        for k, g in grads.items():
            m[k] = b1 * m[k] + (1 - b1) * g
            v2[k] = b2 * v2[k] + (1 - b2) * g * g
            st[k] -= lr * (m[k] / (1 - b1**t)) / (np.sqrt(v2[k] / (1 - b2**t)) + eps)
    return st


def accuracy(st, X, y) -> float:
    return float(((mlp_forward(st, X)[:, 0] > 0).astype(float) == y).mean())


def save_net(path: str, st, meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, __meta__=np.array(json.dumps(meta)), **st)


def load_net(path: str):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    return {k: z[k] for k in z.files if k != "__meta__"}, meta


def make_2d(out: str, n: int, hidden: int, steps: int):
    layers = [2, hidden, hidden, 1]
    for task in TASKS:
        for seed in range(n):
            for attempt in range(4):
                rng = np.random.default_rng(10_000 * (TASKS.index(task) + 1) + 100 * seed + attempt)
                X, y = sample(task, 4000, rng)
                st = train_mlp_np(X, y, layers, steps, 1e-2, rng)
                Xt, yt = sample(task, 4000, rng)
                acc = accuracy(st, Xt, yt)
                if acc >= MIN_ACC[task]:
                    break
            save_net(
                os.path.join(out, "2d", f"{task}_{seed}.npz"),
                st,
                {"suite": "2d", "label": task, "layers": layers, "test_acc": acc, "seed": seed},
            )
            print(f"[2d] {task} seed={seed} test_acc={acc:.3f}{'  (below target!)' if acc < MIN_ACC[task] else ''}")


def make_tab(out: str, n: int, hidden: int, steps: int):
    """A1 'tab' suite: 8 named inputs, same shape for every task (see wsp/datatab.py)."""
    from . import datatab

    layers = [len(datatab.FEATURES), hidden, hidden, 1]
    for task in datatab.TASKS:
        for seed in range(n):
            for attempt in range(4):
                rng = np.random.default_rng(50_000 + 10_000 * datatab.TASKS.index(task) + 100 * seed + attempt)
                X, y = datatab.sample(task, 4000, rng)
                st = train_mlp_np(X, y, layers, steps, 1e-2, rng)
                Xt, yt = datatab.sample(task, 4000, rng)
                acc = accuracy(st, Xt, yt)
                if acc >= 0.95:
                    break
            save_net(os.path.join(out, "tab", f"{task}_{seed}.npz"), st,
                     {"suite": "tab", "label": task, "layers": layers, "test_acc": acc, "seed": seed,
                      "features": datatab.FEATURES})
            print(f"[tab] {task} seed={seed} test_acc={acc:.3f}{'  (below 0.95!)' if acc < 0.95 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["2d", "lenet", "both", "tab"], default="2d")
    ap.add_argument("--n", type=int, default=10, help="networks per class")
    ap.add_argument("--out", default="nets")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lenet-epochs", type=int, default=3)
    ap.add_argument("--fake-data", action="store_true", help="LeNet smoke test with random data")
    a = ap.parse_args()
    if a.suite in ("2d", "both"):
        make_2d(a.out, a.n, a.hidden, a.steps)
    if a.suite == "tab":
        make_tab(a.out, a.n, a.hidden, a.steps)
    if a.suite in ("lenet", "both"):
        from .make_lenet import make_lenet  # imports torch lazily

        make_lenet(a.out, min(a.n, 5), a.lenet_epochs, a.fake_data)


if __name__ == "__main__":
    main()

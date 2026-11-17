"""Tiny LeNet targets for A1 (needs torch + torchvision).

Same architecture, three datasets: MNIST, FashionMNIST, KMNIST (all 1x28x28, 10 classes),
so the architecture alone cannot reveal which dataset a network was trained on.
~2.2k parameters (about 15k tokens as text at 3 decimals).
"""
from __future__ import annotations

import os

import numpy as np

from .make_nets import save_net

DATASETS = {"mnist": "MNIST", "fashion-mnist": "FashionMNIST", "kmnist": "KMNIST"}


def _build_model():
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(1, 4, 5), nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 24 -> 12
        nn.Conv2d(4, 8, 5), nn.ReLU(), nn.MaxPool2d(2),   # 12 -> 8 -> 4
        nn.Flatten(), nn.Linear(8 * 4 * 4, 10),
    )


def _load(name: str, root: str, fake: bool):
    import torch

    if fake:  # smoke test only: random data, checks plumbing not accuracy
        g = torch.Generator().manual_seed(0)
        mk = lambda n: (torch.rand(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g))
        return mk(2000), mk(500)
    import torchvision
    import torchvision.transforms as T

    cls = getattr(torchvision.datasets, DATASETS[name])
    tr = cls(root, train=True, download=True, transform=T.ToTensor())
    te = cls(root, train=False, download=True, transform=T.ToTensor())
    def to_t(ds):
        return ds.data.float().div(255).unsqueeze(1), ds.targets.clone()
    return to_t(tr), to_t(te)


def make_lenet(out: str, n: int, epochs: int, fake: bool = False, data_root: str = "data"):
    import torch
    import torch.nn.functional as F

    for name in DATASETS:
        (Xtr, ytr), (Xte, yte) = _load(name, data_root, fake)
        for seed in range(n):
            torch.manual_seed(1000 * list(DATASETS).index(name) + seed)
            model = _build_model()
            opt = torch.optim.Adam(model.parameters(), lr=2e-3)
            for _ in range(epochs):
                perm = torch.randperm(len(Xtr))
                for i in range(0, len(Xtr), 128):
                    idx = perm[i : i + 128]
                    opt.zero_grad()
                    F.cross_entropy(model(Xtr[idx]), ytr[idx]).backward()
                    opt.step()
            with torch.no_grad():
                acc = (model(Xte).argmax(1) == yte).float().mean().item()
            sd = model.state_dict()  # keys: 0.weight, 0.bias, 3.weight, ...
            names = {"0": "conv1", "3": "conv2", "7": "fc"}
            st = {f"{names[k.split('.')[0]]}.{k.split('.')[1]}": v.numpy().astype(np.float64) for k, v in sd.items()}
            save_net(
                os.path.join(out, "lenet", f"{name}_{seed}.npz"),
                st,
                {"suite": "lenet", "label": name, "test_acc": acc, "seed": seed, "fake": fake},
            )
            print(f"[lenet] {name} seed={seed} test_acc={acc:.3f}{' (FAKE DATA)' if fake else ''}")

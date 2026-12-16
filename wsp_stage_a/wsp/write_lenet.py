"""A2 'write' tasks on the tiny LeNet: spec -> hand-written CNN weights (2,202 numbers) -> accuracy on real images.

Two image sets keep the feedback loop honest:
  feedback : 2,000 fixed *training* images. This score is shown to the model and picks its best attempt.
  test     : the 10,000 test images. Only reported, never shown to the model.
Needs torch + torchvision and the datasets under data/ (downloaded on first use).
"""
from __future__ import annotations

import functools
import glob
import json
import os
from typing import Dict, Tuple

import numpy as np

from .serialize import State, parse_written_weights

LENET_TASKS = {"lenet_mnist": "mnist", "lenet_fashion": "fashion-mnist", "lenet_kmnist": "kmnist"}
SHAPES: Dict[str, Tuple[int, ...]] = {
    "conv1.weight": (4, 1, 5, 5), "conv1.bias": (4,),
    "conv2.weight": (8, 4, 5, 5), "conv2.bias": (8,),
    "fc.weight": (10, 128), "fc.bias": (10,),
}
# fc.weight is written as [class][conv2 channel][16 positions]: far easier to count than 10 rows of 128
WRITTEN_SHAPES = {**SHAPES, "fc.weight": (10, 8, 16)}
N_FEEDBACK = 2000
REFERENCE_NETS = os.path.join("nets_lenet_e10", "lenet")

_TASK_TEXT = {
    "mnist": "MNIST handwritten digits. Class index = the digit 0-9.",
    "fashion-mnist": "Fashion-MNIST clothing. Classes 0-9: t-shirt/top, trouser, pullover, dress, coat, sandal, shirt, "
                     "sneaker, bag, ankle boot.",
    "kmnist": "Kuzushiji-MNIST, cursive Japanese hiragana. Classes 0-9: o, ki, su, tsu, na, ha, ma, ya, re, wo.",
}


def base_prompt(task: str, start=None) -> str:
    """start=None: write from scratch (Stage A). start=(state, detail): Stage B repair; the prompt shows the damaged network's
    weights and its evaluation. The spec in between is the same text in both cases."""
    skeleton = "{" + ", ".join(f'"{k}": <nested list, shape {list(v)}>' for k, v in WRITTEN_SHAPES.items()) + "}"
    intro = (
        "You are writing the weights of a small convolutional network BY HAND. No training, no dataset, no tools: "
        "decide what each filter and each class should respond to and write the numbers.\n\n"
    ) if start is None else (
        "You are repairing the weights of a small convolutional network BY HAND. No training, no dataset, no tools. The network "
        "shown under CURRENT WEIGHTS was trained for this task and then damaged. Work out what is wrong and write a corrected "
        "weight set; you may change any number.\n\n"
    )
    current = "" if start is None else (
        f"CURRENT WEIGHTS (the damaged network), evaluated by running it: {start[1]}\n```json\n{compact_json(start[0])}\n```\n\n"
    )
    return intro + (
        f"TASK: {task}\nClassify 28x28 grayscale images (pixel values in [0, 1], bright object on a black background) from "
        f"{_TASK_TEXT[LENET_TASKS[task]]} The prediction is the argmax of 10 logits. Chance is 10%; a good partial score counts.\n\n"
        "Architecture:\n"
        "  conv1: 1 -> 4 channels, 5x5 kernels, no padding, ReLU, 2x2 max-pool   (28 -> 24 -> 12)\n"
        "  conv2: 4 -> 8 channels, 5x5 kernels, no padding, ReLU, 2x2 max-pool   (12 -> 8 -> 4)\n"
        "  fc: the 8x4x4 = 128 features -> 10 logits\n"
        "Convolutions are cross-correlations (the kernel is not flipped), as in PyTorch.\n"
        "Tensors:\n"
        "  conv1.weight: shape (4, 1, 5, 5) = [out channel][in channel][row][column]\n"
        "  conv1.bias: shape (4,)\n"
        "  conv2.weight: shape (8, 4, 5, 5), same layout\n"
        "  conv2.bias: shape (8,)\n"
        "  fc.weight: shape (10, 8, 16) = [class][conv2 channel][position]; position = 4*row + column on the 4x4 feature map\n"
        "  fc.bias: shape (10,)\n\n"
    ) + current + (
        "Reply with a design summary of at most two sentences, then exactly ONE ```json code block of the form\n"
        f"{skeleton}\n"
        "with every tensor fully written out as numbers (no ellipses, no code). Use at most 2 decimals."
    )


def feedback_section(history: list) -> str:
    """Every attempt's score, but only the best attempt's weights (one weight set is already a long text)."""
    if not history:
        return ""
    best = max(range(len(history)), key=lambda i: history[i]["score"])
    parts = ["\n\nPREVIOUS ATTEMPTS (evaluated by running the network):"]
    for i, h in enumerate(history):
        res = f"ERROR: {h['error']}" if h["error"] else h["detail"]
        parts.append(f"--- attempt {i + 1}{' [best so far]' if i == best else ''}: {res}")
    if history[best]["json"]:
        parts.append(f"Weights of the best attempt:\n```json\n{history[best]['json']}\n```")
    parts.append("Write a complete improved weight set (same format: a summary of at most two sentences, then ONE json block).")
    return "\n".join(parts)


def parse(text: str):
    state, err = parse_written_weights(text, WRITTEN_SHAPES)
    if state is not None:
        state["fc.weight"] = state["fc.weight"].reshape(SHAPES["fc.weight"])
    return state, err


def compact_json(state: State, nd: int = 2) -> str:
    return json.dumps({k: np.round(np.asarray(v).reshape(WRITTEN_SHAPES[k]), nd).tolist() for k, v in state.items()},
                      separators=(",", ":"))


def init_state(rng: np.random.Generator) -> State:
    return {k: np.zeros(s) if len(s) == 1 else rng.normal(0, np.sqrt(2.0 / np.prod(s[1:])), size=s) for k, s in SHAPES.items()}


# ----------------------------------------------------------------- evaluation
@functools.lru_cache(maxsize=None)
def _data(name: str):
    import torch

    from .make_lenet import _load

    (Xtr, ytr), (Xte, yte) = _load(name, "data", False)
    idx = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(12345))[:N_FEEDBACK]
    return {"feedback": (Xtr[idx], ytr[idx]), "test": (Xte, yte)}


def predict(state: State, X):
    import torch
    import torch.nn.functional as F

    w = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32) for k, v in state.items()}
    out = []
    with torch.no_grad():
        for x in X.split(1000):
            h = F.max_pool2d(F.relu(F.conv2d(x, w["conv1.weight"], w["conv1.bias"])), 2)
            h = F.max_pool2d(F.relu(F.conv2d(h, w["conv2.weight"], w["conv2.bias"])), 2)
            out.append(F.linear(h.flatten(1), w["fc.weight"], w["fc.bias"]).argmax(1))
    return torch.cat(out)


def accuracy(task: str, state: State, split: str) -> float:
    X, y = _data(LENET_TASKS[task])[split]
    return float((predict(state, X) == y).float().mean())


def evaluate(task: str, state: State) -> Tuple[float, str, float]:
    """(feedback accuracy, text shown to the model, test accuracy)."""
    X, y = _data(LENET_TASKS[task])["feedback"]
    pred = predict(state, X)
    acc = float((pred == y).float().mean())
    counts = [int((pred == c).sum()) for c in range(10)]
    recall = [round(float((pred[y == c] == c).float().mean()), 2) for c in range(10)]
    detail = f"accuracy {acc:.3f} on {len(y)} images; predictions per class 0-9: {counts}; recall per class 0-9: {recall}"
    return acc, detail, accuracy(task, state, "test")


def reference_files(task: str) -> list:
    return sorted(glob.glob(os.path.join(REFERENCE_NETS, f"{LENET_TASKS[task]}_*.npz")))


def trained_reference(task: str):
    """Mean test accuracy of the gradient-trained nets of the same architecture, if they are on disk."""
    from .make_nets import load_net

    accs = [accuracy(task, load_net(f)[0], "test") for f in reference_files(task)]
    return float(np.mean(accs)) if accs else None


def random_baseline(task: str, n: int = 20) -> list:
    rng = np.random.default_rng(0)
    return [accuracy(task, init_state(rng), "test") for _ in range(n)]

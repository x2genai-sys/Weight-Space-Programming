"""Offline stand-ins used to validate the harness without any API calls.

mock_read  : random guess among VALID_ANSWERS (a chance-level baseline).
mock_write : hand-compiled 'oracle' weights for xor2d and cartpole, a trained net for LeNet, label words for text,
             random for the rest.
             (If the oracle scores ~1.0 the evaluation pipeline is wired correctly.)
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from . import write_lenet as lenet
from . import write_text as text_tasks
from .make_nets import load_net
from .nets import init_mlp
from .write_tasks import TASKS, compact_json


def mock_read(prompt: str) -> str:
    m = re.search(r"VALID_ANSWERS:\s*(.+)", prompt)
    opts = [o.strip() for o in m.group(1).split("|")] if m else ["unknown"]
    rng = np.random.default_rng(int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16))
    return f"(mock) guessing.\nANSWER: {opts[rng.integers(len(opts))]}\nCONFIDENCE: 0.1"


def oracle_state(task: str):
    layers = TASKS[task]["layers"]
    if task == "xor2d":  # |x+y| - |x-y| > 0  <=>  x*y > 0
        W1 = np.zeros((8, 2)); W1[0] = [1, 1]; W1[1] = [-1, -1]; W1[2] = [1, -1]; W1[3] = [-1, 1]
        W2 = np.zeros((1, 8)); W2[0, :4] = [1, 1, -1, -1]
        return {"W1": W1, "b1": np.zeros(8), "W2": W2, "b2": np.zeros(1)}
    if task == "cartpole":  # push toward the lean: z = theta + 0.5*omega
        W1 = np.zeros((8, 4)); W1[0] = [0, 0, 1, 0.5]; W1[1] = -W1[0]
        W2 = np.zeros((2, 8)); W2[0, :2] = [-1, 1]; W2[1, :2] = [1, -1]
        return {"W1": W1, "b1": np.zeros(8), "W2": W2, "b2": np.zeros(2)}
    return init_mlp(layers, np.random.default_rng(0))


def mock_write(prompt: str) -> str:
    m = re.search(r"TASK:\s*(\w+)", prompt)
    task = m.group(1) if m else "xor2d"
    if task in text_tasks.TEXT_TASKS:  # one label word per class: should reproduce the "label words only" baseline
        return f"(mock)\n```json\n{text_tasks.compact_json(text_tasks.label_word_state(task))}\n```"
    if task in lenet.LENET_TASKS:  # a trained net if one is on disk (checks format and scorer end to end), else random
        files = lenet.reference_files(task)
        state = load_net(files[0])[0] if files else lenet.init_state(np.random.default_rng(0))
        return f"(mock)\n```json\n{lenet.compact_json(state, 3)}\n```"
    return f"(mock oracle)\n```json\n{compact_json(oracle_state(task))}\n```"

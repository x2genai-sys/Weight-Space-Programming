"""Stage B 'repair' tasks: start from a damaged trained network instead of from nothing.

Each repair task pairs a Stage A write task with a known fault, named repair_<fault>_<task>:

  LeNet (start = a gradient-trained net from nets_lenet_e10, file number SOURCE_NET):
    conv2zero : the conv2 channel whose loss hurts most on the feedback images is zeroed (weights and bias)
    fcswap    : the fc rows (and biases) of classes 3 and 5 are swapped
    scale     : every tensor x 0.1
    noise     : every tensor + N(0, (1.0 x that tensor's sd)^2), seeded by SOURCE_NET (a "mis-tuned" net)
  Text (start = the label-word head, one word per class):
    swap      : two classes' words are swapped (agnews Business/Technology, sst2 negative/positive, dbpedia Album/Film)

The damaged state is rounded to 2 decimals (the precision the prompt prints) and that rounded state is what is scored. The
prompt is the Stage A spec plus the damaged weights and their evaluation on the feedback data (one evaluation the scratch
condition does not get; say so when comparing). The fault itself is never named in the prompt.
Scoring, parsing and feedback are the Stage A code of the underlying task, so scores are directly comparable.
"""
from __future__ import annotations

import functools
import types

import numpy as np

from . import write_lenet as lenet
from . import write_text as text_tasks

LENET_FAULTS = ("conv2zero", "fcswap", "scale", "noise")
TEXT_FAULTS = ("swap",)
FC_SWAP = (3, 5)
SCALE, NOISE_SD = 0.1, 1.0
TEXT_SWAP = {"text_agnews": ("Business", "Technology"), "text_sst2": ("negative", "positive"),
             "text_dbpedia": ("Album", "Film")}
SOURCE_NET = 0  # which nets_lenet_e10 net per dataset is damaged; run_b --source-net sets it

REPAIR_TASKS = {f"repair_{f}_{t}": (t, f) for t in lenet.LENET_TASKS for f in LENET_FAULTS}
REPAIR_TASKS.update({f"repair_{f}_{t}": (t, f) for t in text_tasks.TEXT_TASKS for f in TEXT_FAULTS})


def task_name(base: str, fault: str) -> str:
    return f"repair_{fault}_{base}"


def faults_for(base: str) -> tuple:
    return LENET_FAULTS if base in lenet.LENET_TASKS else TEXT_FAULTS


def base_module(base: str):
    return lenet if base in lenet.LENET_TASKS else text_tasks


def _round(state: dict) -> dict:
    return {k: np.round(np.asarray(v, dtype=float), 2) for k, v in state.items()}


def clean_state(base: str, source: int) -> dict:
    """The undamaged start (rounded like the damaged one), i.e. what a perfect repair gets back to."""
    if base in text_tasks.TEXT_TASKS:
        return text_tasks.label_word_state(base)
    from .make_nets import load_net

    files = lenet.reference_files(base)
    if not files:
        raise FileNotFoundError(f"no trained nets for {base} under {lenet.REFERENCE_NETS} (python -m wsp.make_nets ...)")
    return _round(load_net(files[source])[0])


def damage(base: str, fault: str, source: int):
    """(damaged state, description of the fault for the records; never shown to the programmer)."""
    st = clean_state(base, source)
    if base in text_tasks.TEXT_TASKS:
        if fault != "swap":
            raise ValueError(f"unknown text fault {fault}")
        a, b = TEXT_SWAP[base]
        st = {c: dict(bias=v["bias"], words=dict(v["words"])) for c, v in st.items()}
        st[a]["words"], st[b]["words"] = st[b]["words"], st[a]["words"]
        return st, dict(fault=fault, classes=[a, b])
    st = {k: v.copy() for k, v in st.items()}
    if fault == "conv2zero":
        Xf, yf = lenet._data(lenet.LENET_TASKS[base])["feedback"]

        def without(ch):
            s = {k: v.copy() for k, v in st.items()}
            s["conv2.weight"][ch] = 0.0
            s["conv2.bias"][ch] = 0.0
            return s
        accs = [float((lenet.predict(without(ch), Xf) == yf).float().mean()) for ch in range(st["conv2.bias"].shape[0])]
        ch = int(np.argmin(accs))
        return without(ch), dict(fault=fault, channel=ch)
    if fault == "fcswap":
        a, b = FC_SWAP
        for k in ("fc.weight", "fc.bias"):
            st[k][[a, b]] = st[k][[b, a]]
        return st, dict(fault=fault, classes=[a, b])
    if fault == "scale":
        return _round({k: v * SCALE for k, v in st.items()}), dict(fault=fault, factor=SCALE)
    if fault == "noise":
        rng = np.random.default_rng(source)
        return (_round({k: v + rng.normal(0, NOISE_SD * v.std(), v.shape) for k, v in st.items()}),
                dict(fault=fault, sd_factor=NOISE_SD, seed=source))
    raise ValueError(f"unknown LeNet fault {fault}")


@functools.lru_cache(maxsize=None)
def _start(task: str, source: int) -> dict:
    base, fault = REPAIR_TASKS[task]
    mod = base_module(base)
    state, info = damage(base, fault, source)
    fb, detail, test = mod.evaluate(base, state)
    clean_fb, _, clean_test = mod.evaluate(base, clean_state(base, source))
    return dict(state=state, detail=detail, feedback=fb, test=test, clean_feedback=clean_fb, clean_test=clean_test,
                source=source if base in lenet.LENET_TASKS else None, **info)


def start(task: str) -> dict:
    """The damaged start of a repair task and its scores: state, detail (as shown in the prompt), feedback / test accuracy,
    the same for the undamaged net (clean_*), and the fault description."""
    return _start(task, SOURCE_NET)


def start_record(task: str) -> dict:
    """start() without the state: small enough to store with every record."""
    return {k: v for k, v in start(task).items() if k not in ("state", "detail")}


@functools.lru_cache(maxsize=None)
def adapter(task: str):
    """An object with the interface run_a2.run_trial expects of a task module (like write_lenet / write_text)."""
    base, _ = REPAIR_TASKS[task]
    mod = base_module(base)

    def prompt(_task):
        s = start(task)
        return mod.base_prompt(base, start=(s["state"], s["detail"]))

    return types.SimpleNamespace(
        base_prompt=prompt,
        feedback_section=mod.feedback_section,
        parse=(lambda text: mod.parse(text)) if mod is lenet else (lambda text: mod.parse(base, text)),
        evaluate=lambda _task, state: mod.evaluate(base, state),
        compact_json=mod.compact_json,
    )

"""A2 'write from scratch' tasks: spec -> hand-written weights -> automatic score."""
from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np

from .data2d import label
from .nets import mlp_forward, mlp_spec
from .serialize import State

TASKS: Dict[str, dict] = {
    "xor2d": dict(layers=[2, 8, 1], kind="cls", target="xor"),
    "circle2d": dict(layers=[2, 12, 1], kind="cls", target="circle"),
    "cartpole": dict(layers=[4, 8, 2], kind="rl"),
    # harder tasks (xor/circle/cartpole are at the 1.00 ceiling for sonnet and opus)
    "sine2d": dict(layers=[2, 12, 1], kind="cls", target="sine"),
    "sine2d_small": dict(layers=[2, 4, 1], kind="cls", target="sine"),   # same task, less capacity
    "spiral2d": dict(layers=[2, 16, 16, 1], kind="cls", target="spiral"),
}

_TASK_TEXT = {
    "xor2d": (
        "Input is a 2D point (x, y) with x, y in [-1, 1]. The single output is a logit: predict class 1 "
        "iff logit > 0. Target: class 1 when x and y have the SAME sign (x*y > 0), class 0 otherwise."
    ),
    "circle2d": (
        "Input is a 2D point (x, y) with x, y in [-1, 1]. The single output is a logit: predict class 1 "
        "iff logit > 0. Target: class 1 when the point is inside the disk x^2 + y^2 < 0.5, else class 0."
    ),
    "sine2d": (
        "Input is a 2D point (x, y) with x, y in [-1, 1]. The single output is a logit: predict class 1 "
        "iff logit > 0. Target: class 1 when the point lies ABOVE the curve y = 0.6*sin(3x), i.e. y > 0.6*sin(3x), else class 0. "
        "The curve is a wave with about one full period across the square, so a single straight line is not enough."
    ),
    "sine2d_small": (
        "Input is a 2D point (x, y) with x, y in [-1, 1]. The single output is a logit: predict class 1 "
        "iff logit > 0. Target: class 1 when the point lies ABOVE the curve y = 0.6*sin(3x), i.e. y > 0.6*sin(3x), else class 0. "
        "The curve is a wave with about one full period across the square, so a single straight line is not enough. "
        "The hidden layer has only 4 units, so you must approximate the wave with a few linear pieces."
    ),
    "spiral2d": (
        "Input is a 2D point (x, y) with x, y in [-1, 1]. The single output is a logit: predict class 1 "
        "iff logit > 0. Target: with r = sqrt(x^2 + y^2) and theta = atan2(y, x) (in (-pi, pi]), class 1 when "
        "cos(theta - 2*pi*r) > 0, else class 0. This is a one-turn spiral band: at radius r the class-1 wedge is centred on the "
        "angle 2*pi*r (wrapping around) and is half a turn wide. A perfect score is not expected; a good partial score counts."
    ),
    "cartpole": (
        "The network is a policy for Gymnasium's CartPole-v1. Input = observation "
        "[cart position, cart velocity, pole angle (rad, 0 = upright, positive = leaning right), pole angular velocity]. "
        "Output = 2 logits for actions [0 = push cart left, 1 = push cart right]; the action taken is argmax of the logits. "
        "An episode ends when |cart position| > 2.4 or |pole angle| > 0.2095 rad, or after 500 steps. "
        "Score = mean episode return over 20 seeded episodes (maximum 500)."
    ),
}


def spec(task: str) -> Dict[str, Tuple[int, ...]]:
    return mlp_spec(TASKS[task]["layers"])


# 2 (2026-12-04): no longer asks for written-out reasoning, which drew `reasoning_extraction` refusals. Results from
# different versions are different experiments; do not mix them.
PROMPT_VERSION = 2


def base_prompt(task: str) -> str:
    layers = TASKS[task]["layers"]
    sp = spec(task)
    shapes = "\n".join(
        f"  {k}: shape {v}" + (" (row i = incoming weights of unit i)" if k.startswith("W") else "") for k, v in sp.items()
    )
    skeleton = "{" + ", ".join(f'"{k}": <nested list, shape {list(v)}>' for k, v in sp.items()) + "}"
    return (
        "You are writing the weights of a small neural network BY HAND. No training, no dataset, no tools: "
        "decide what each hidden unit should compute and write the numbers.\n\n"
        f"TASK: {task}\n{_TASK_TEXT[task]}\n\n"
        f"Architecture: fully connected, layer sizes {layers}, ReLU after every hidden layer, linear output. "
        "Computation: h = relu(W1 @ x + b1); ...; out = Wn @ h + bn.\n"
        f"Tensors:\n{shapes}\n\n"
        "Reply with a design summary of at most two sentences, then exactly ONE ```json code block of the form\n"
        f"{skeleton}\n"
        "with every tensor fully written out as numbers (no ellipses, no code)."
    )


def feedback_section(history: list) -> str:
    """history: list of dicts {json, score, detail, error}. Shows last 3 + the best attempt."""
    if not history:
        return ""
    best = max(range(len(history)), key=lambda i: history[i]["score"])
    keep = sorted(set(range(max(0, len(history) - 3), len(history))) | {best})
    parts = ["\n\nPREVIOUS ATTEMPTS (evaluated by running the network):"]
    for i in keep:
        h = history[i]
        res = f"ERROR: {h['error']}" if h["error"] else f"score {h['score']:.3f} ({h['detail']})"
        body = h["json"] if h["json"] else "(no valid weights)"
        parts.append(f"--- attempt {i + 1}{' [best so far]' if i == best else ''}: {res}\n```json\n{body}\n```")
    parts.append(
        "Write a complete improved weight set (same format: a summary of at most two sentences, then ONE json block)."
    )
    return "\n".join(parts)


def compact_json(state: State) -> str:
    return json.dumps({k: np.round(v, 4).tolist() for k, v in state.items()})


# ----------------------------------------------------------------- evaluation
def _eval_cls(task: str, state: State) -> Tuple[float, str]:
    """Balanced accuracy, so a constant prediction scores 0.5 (the circle is only ~39% class 1)."""
    rng = np.random.default_rng(12345)
    X = rng.uniform(-1, 1, size=(4000, 2))
    y = label(TASKS[task]["target"], X)
    pred = (mlp_forward(state, X)[:, 0] > 0).astype(float)
    tpr = float((pred[y == 1] == 1).mean())
    tnr = float((pred[y == 0] == 0).mean())
    bal = (tpr + tnr) / 2
    return bal, f"balanced accuracy {bal:.3f} (TPR {tpr:.2f}, TNR {tnr:.2f}) on 4000 points"


def _eval_cartpole(state: State, episodes: int = 20) -> Tuple[float, str]:
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    rets = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        total, done = 0.0, False
        while not done:
            a = int(np.argmax(mlp_forward(state, obs)))
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        rets.append(total)
    env.close()
    m = float(np.mean(rets))
    return m / 500.0, f"mean return {m:.1f}/500 over {episodes} episodes (min {min(rets):.0f}, max {max(rets):.0f})"


def evaluate(task: str, state: State) -> Tuple[float, str]:
    return _eval_cls(task, state) if TASKS[task]["kind"] == "cls" else _eval_cartpole(state)

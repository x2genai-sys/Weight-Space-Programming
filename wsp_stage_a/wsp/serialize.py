"""Weights <-> text. The 'program listing' format the programmer LLM reads, and the
JSON format it writes back."""
from __future__ import annotations

import json
import re
from typing import Dict, Tuple

import numpy as np

State = Dict[str, np.ndarray]


def _f(v: float, nd: int) -> str:
    s = f"{float(v):.{nd}f}"
    if float(s) == 0.0:  # avoid "-0.000"
        s = f"{0.0:.{nd}f}"
    return s


def _vals(arr, nd: int) -> str:
    return " ".join(_f(v, nd) for v in np.ravel(arr))


def tensor_to_text(name: str, t, nd: int = 3) -> str:
    t = np.asarray(t)
    if t.ndim == 1:
        return f"{name} {_vals(t, nd)}"
    if t.ndim == 2:
        return "\n".join(f"{name} row {i} {_vals(r, nd)}" for i, r in enumerate(t))
    if t.ndim == 4:  # conv kernels: one KxK block per (out, in) pair
        lines = []
        for o in range(t.shape[0]):
            for i in range(t.shape[1]):
                lines.append(f"{name}[out={o}, in={i}] ({t.shape[2]}x{t.shape[3]} kernel)")
                lines += ["  " + _vals(r, nd) for r in t[o, i]]
        return "\n".join(lines)
    raise ValueError(f"unsupported ndim {t.ndim} for {name}")


def state_to_text(state: State, nd: int = 3) -> str:
    header = "\n".join(f"# {k}: shape {tuple(v.shape)}" for k, v in state.items())
    body = "\n\n".join(tensor_to_text(k, v, nd) for k, v in state.items())
    return header + "\n\n" + body


def n_params(state: State) -> int:
    return int(sum(v.size for v in state.values()))


def approx_tokens(text: str) -> int:
    """Rough estimate for digit-splitting tokenizers (Gemini, Qwen): ~1 token per
    1.2 characters on number-dense text. Only used to warn about context budgets."""
    return int(len(text) / 1.2)


# ---------------------------------------------------------------- writing side
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str):
    """Return the last fenced JSON object in `text`, else the outermost {...}."""
    blocks = _FENCE.findall(text)
    candidates = [blocks[-1]] if blocks else []
    i, j = text.find("{"), text.rfind("}")
    if i != -1 and j > i:
        candidates.append(text[i : j + 1])
    last_err = None
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError as e:
            last_err = e
    raise ValueError(f"no parseable JSON object found ({last_err})")


def validate_state(obj: dict, spec: Dict[str, Tuple[int, ...]]) -> State:
    """Check names/shapes/finiteness against `spec`; extra keys are ignored."""
    out: State = {}
    for name, shape in spec.items():
        if name not in obj:
            raise ValueError(f"missing tensor '{name}'")
        arr = np.asarray(obj[name], dtype=np.float64)
        if arr.shape != tuple(shape):
            raise ValueError(f"tensor '{name}' has shape {arr.shape}, expected {tuple(shape)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"tensor '{name}' contains NaN/inf")
        out[name] = arr
    return out


def parse_written_weights(text: str, spec) -> Tuple[State | None, str | None]:
    try:
        return validate_state(extract_json(text), spec), None
    except Exception as e:  # noqa: BLE001 - report any failure to the harness
        return None, str(e)

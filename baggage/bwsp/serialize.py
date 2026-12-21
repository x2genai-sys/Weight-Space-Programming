"""Pull the JSON answer out of an LLM reply (same rule as wsp_stage_a: the last fenced json block, else the outermost {...})."""
from __future__ import annotations

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str):
    blocks = _FENCE.findall(text)
    candidates = [blocks[-1]] if blocks else []
    i, j = text.find("{"), text.rfind("}")
    if i != -1 and j > i:
        candidates.append(text[i:j + 1])
    last_err = None
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError as e:
            last_err = e
    raise ValueError(f"no parseable JSON object found ({last_err})")

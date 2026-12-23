"""YOLOE (open-vocabulary YOLO in ultralytics, Wang et al. 2025, arXiv 2503.07465) as the model being edited. Trusted side.

YOLOE scores a class at a grid cell as <embedding of the cell, prompt embedding of the class>. With a fixed class list the
prompt embeddings can be fused into the last 1x1 conv of each classification branch (`YOLOEDetect.fuse`), after which the
model is an ordinary YOLO Detect head with one row per class over 128 (yoloe-11s) generic channels: the same object the
rest of bwsp edits (yolo_core.cls_convs). Fusing changes outputs by ~1e-8 (checked).

  text_start      rows from MobileCLIP text embeddings of the class names: the zero-shot start of `add_yoloe`
  visual_prompt   rows from YOLOE's own visual-prompt encoder (SAVPE), one embedding per dev image and class from the labelled
                  boxes, averaged and L2-normalised as ultralytics' YOLOEVPValidator does: the training-free baseline the
                  YOLOE authors offer (no LLM, no gradients)

The ultralytics text encoder (mobileclip_blt.ts, ~570 MB) and the `clip` package are fetched on first use; we run from the
weights' folder so the encoder lands next to them.
"""
from __future__ import annotations

import contextlib
import os

import numpy as np

PROMPTS = {"powerbank": "power bank"}      # class name -> text prompt, where the dataset's name is not plain English


@contextlib.contextmanager
def _in_dir(path):
    old = os.getcwd()
    os.makedirs(path, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _fused(weights, names, pe):
    from ultralytics import YOLOE

    m = YOLOE(weights)
    m.set_classes(list(names), pe)
    dm = m.model.float().eval()
    dm.model[-1].fuse(dm.pe)
    dm.names = {i: n for i, n in enumerate(names)}
    return dm


def text_embeddings(weights, names):
    from ultralytics import YOLOE

    weights = os.path.abspath(weights)
    with _in_dir(os.path.dirname(weights)):
        return YOLOE(weights).get_text_pe([PROMPTS.get(n, n) for n in names])


def text_start(weights, names):
    """Fused YOLOE whose class rows come from the text prompts (zero-shot)."""
    return _fused(os.path.abspath(weights), names, text_embeddings(weights, names))


def visual_prompt(weights, names, dev, device=None):
    """Fused YOLOE whose rows come from averaged visual-prompt embeddings of the dev boxes. dev: records with path, boxes
    (x1 y1 x2 y2 pixels) and cls (ids into `names`). Classes without a dev box fall back to their text embedding."""
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor, YOLOEVPDetectPredictor

    weights = os.path.abspath(weights)
    tpe = text_embeddings(weights, names)
    m = YOLOE(weights)
    cls_ = YOLOEVPSegPredictor if m.model.task == "segment" else YOLOEVPDetectPredictor
    pr = cls_(overrides=dict(task=m.model.task, mode="predict", save=False, batch=1, verbose=False,
                             **(dict(device=str(device)) if device else {})))
    pr.setup_model(model=m.model, verbose=False)
    acc, cnt = torch.zeros(len(names), tpe.shape[-1]), torch.zeros(len(names))
    for d in dev:
        cls = np.asarray(d["cls"], int)
        if len(cls) == 0:
            continue
        uniq = np.unique(cls)
        local = {c: j for j, c in enumerate(uniq)}
        pr.set_prompts(dict(bboxes=np.asarray(d["boxes"], float).reshape(-1, 4), cls=np.array([local[c] for c in cls])))
        v = F.normalize(pr.get_vpe(d["path"])[0].float().cpu(), dim=-1)
        for c, j in local.items():
            acc[c] += v[j]
            cnt[c] += 1
    pe = tpe[0].float().cpu().clone()
    have = cnt > 0
    pe[have] = F.normalize(acc[have] / cnt[have, None], dim=-1)
    return _fused(weights, names, pe[None].to(tpe))

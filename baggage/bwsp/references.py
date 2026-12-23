"""Reference solutions that are NOT weight-space programming, to put agent scores in context. Trusted side.

  gradlinear  USES GRADIENTS. Fits only the rows the agent may write for the target classes (one logistic regression per scale
              and class on the classification-head inputs), on the same dev images and the same cell labels as the
              imprinting baseline. Answers: what does gradient training reach with exactly this data and these parameters?
  finetune    USES GRADIENTS. Ordinary ultralytics fine-tuning of the WHOLE start model on the same dev images (k-shot, with
              ultralytics' default augmentation): what a practitioner would do with these labels. The ceiling for the data;
              head-row edits cannot be expected to reach it. Recipe-sensitive (add_novel k=10, 300 test images per split):
              fresh class rows 0.067 (base retention 0.36), kept start rows 0.020; frozen backbone+neck 0.024.
  oracle      repair / relearn tasks: the undamaged model (checks that the scorer gives 1.0 on repair).
"""
from __future__ import annotations

import numpy as np
import torch

from . import yolo_core as yc
from .imprint import write_rows


def gradlinear(model, dev, class_ids, device, steps=500, lr=0.05, weight_decay=1e-4, neg_per_pos=50, seed=0):
    model = model.to(device).eval()
    feats, geos = yc.cls_features(model, [d["path"] for d in dev], device=device)
    convs, rows, g = yc.cls_convs(model), {}, torch.Generator().manual_seed(seed)
    for s, (F, stride) in enumerate(zip(feats, yc.strides(model))):
        C = F.shape[1]
        X, L = [], []
        for i, (d, geo) in enumerate(zip(dev, geos)):
            lab = yc.cell_labels(d["boxes"], d["cls"], geo, stride, F.shape[2:]).reshape(-1)
            X.append(F[i].reshape(C, -1).T)
            L.append(lab)
        X, L = torch.from_numpy(np.concatenate(X)).float(), torch.from_numpy(np.concatenate(L))
        for c in class_ids:
            pos, neg = (L == c).nonzero().flatten(), ((L != c) & (L != -2)).nonzero().flatten()
            if len(pos) == 0:
                continue
            neg = neg[torch.randperm(len(neg), generator=g)[:neg_per_pos * len(pos)]]
            x = torch.cat([X[pos], X[neg]]).to(device)
            y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(device)
            w = convs[s].weight[c, :, 0, 0].detach().clone().float().requires_grad_(True)
            b = convs[s].bias[c].detach().clone().float().requires_grad_(True)
            opt = torch.optim.Adam([w, b], lr=lr, weight_decay=weight_decay)
            with torch.enable_grad():
                for _ in range(steps):
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
                    loss.backward()
                    opt.step()
            rows[(s, c)] = (w.detach().cpu().numpy(), b.detach().item())
    write_rows(model, rows, yc.cls_convs)
    return model


def reinit_cls_rows(model):
    """Re-initialise the final class convs as ultralytics does for a new head (default conv init, prior bias
    log(5 / nc / (640 / stride)^2)), which is what `YOLO('base.pt').train(data=<more classes>)` gives a practitioner."""
    import math

    head = yc.detect_head(model)
    with torch.no_grad():
        for conv, s in zip(yc.cls_convs(model), yc.strides(model)):
            conv.reset_parameters()
            conv.bias.fill_(math.log(5 / head.nc / (640 / s) ** 2))
    return model


def finetune(model, names, dev, device, epochs=100, freeze=0, batch=16, seed=0, workdir=None, reinit_head=True):
    """Fine-tune a copy of `model` (a DetectionModel whose classes are `names`) on the dev records with ultralytics; returns
    the trained DetectionModel (float32, eval). The dev images are symlinked into a temporary YOLO dataset (train = val).
    reinit_head: start the class convs fresh (ultralytics' default when the class count changes); with False the start's rows
    (e.g. empty rows at bias -12) are fine-tuned as they are, which learned much less in the diagnostic."""
    import copy
    import os
    import tempfile

    import cv2
    from ultralytics import YOLO

    from .data import write_yaml
    from .tasks import load_model

    model = copy.deepcopy(model).cpu().float()
    if reinit_head:
        reinit_cls_rows(model)
    model.names = {i: n for i, n in enumerate(names)}
    if isinstance(getattr(model, "yaml", None), dict):
        model.yaml["nc"] = len(names)
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        for split in ("train", "val"):
            os.makedirs(os.path.join(d, "images", split))
            os.makedirs(os.path.join(d, "labels", split))
            for i, r in enumerate(dev):
                ext = os.path.splitext(r["path"])[1]
                os.symlink(os.path.realpath(r["path"]), os.path.join(d, "images", split, f"dev_{i:04d}{ext}"))
                h, w = cv2.imread(r["path"]).shape[:2]
                with open(os.path.join(d, "labels", split, f"dev_{i:04d}.txt"), "w") as fh:
                    for (x1, y1, x2, y2), c in zip(np.asarray(r["boxes"], float).reshape(-1, 4), r["cls"]):
                        fh.write(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        yml = write_yaml(d, list(names))
        ck = os.path.join(d, "start.pt")
        torch.save(dict(model=model, train_args={}, epoch=-1), ck)
        dev_arg = device.split(":")[-1] if str(device).startswith("cuda") else str(device)
        res = YOLO(ck).train(data=yml, epochs=epochs, imgsz=yc.SIZE, batch=batch, freeze=freeze or None, device=dev_arg,
                             seed=seed, deterministic=True, plots=False, val=False, workers=4, verbose=False,
                             project=os.path.join(d, "runs"), name="ft", exist_ok=True)
        out, got = load_model(os.path.join(str(res.save_dir), "weights", "last.pt"))
    if list(got) != list(names):
        raise RuntimeError(f"fine-tuned model has classes {got}, expected {names}")
    return out.float().eval()

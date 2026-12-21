"""Reference solutions that are NOT weight-space programming, to put agent scores in context. Trusted side.

  gradlinear  USES GRADIENTS. Fits only the rows the agent may write for the target classes (one logistic regression per scale
              and class on the classification-head inputs), on the same dev images and the same cell labels as the
              imprinting baseline. Answers: what does gradient training reach with exactly this data and these parameters?
  oracle      repair tasks only: the undamaged model (checks that the scorer gives 1.0).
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

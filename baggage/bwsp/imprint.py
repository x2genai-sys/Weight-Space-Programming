"""Class statistics of the classification-head inputs, and the no-LLM, no-gradient 'imprinting' baseline built from them.

Trusted side only: NOT copied into the sandbox, so an agent cannot find a ready-made solution there. The scripted `imprint`
agent sends the source of these functions through the kernel's python tool, exactly as an LLM agent would send code.

For each scale s and class c (cell labels: yolo_core.cell_labels):
  mu_pos[s][c]  mean feature over the core cells of c's boxes      mu_bg[s]  mean over background cells   sd_bg[s]  their sd
Imprinting writes the row that gives logit LO at the background mean and HI at the class mean, along the difference:
  w = (HI - LO) * d / (|d|^2 + RIDGE * C),  d = mu_pos - mu_bg;   b = LO - w . mu_bg
(RIDGE keeps it finite when the class and background means nearly coincide; with real features |d|^2 >> RIDGE * C.)
It uses the dev images only, with no gradients. It is the bar an LLM programmer must beat to show it adds anything.
"""
from __future__ import annotations

import numpy as np

LO, HI, RIDGE = -8.0, 2.0, 1e-4


def class_stats(feats, geos, records, class_ids, strides, cell_labels):
    """feats: per scale (N, C, H, W) from yolo_core.cls_features; geos: its geometry list; records: dev records (boxes, cls in
    model class ids). Returns dict(per scale: dict(mu_bg, sd_bg, n_bg, pos={c: (mu, n)}))."""
    out = []
    for s, (F, stride) in enumerate(zip(feats, strides)):
        C = F.shape[1]
        bg_sum, bg_sq, n_bg = np.zeros(C), np.zeros(C), 0
        pos = {c: [np.zeros(C), 0] for c in class_ids}
        for i, (rec, geo) in enumerate(zip(records, geos)):
            lab = cell_labels(rec["boxes"], rec["cls"], geo, stride, F.shape[2:])
            f = F[i].reshape(C, -1).astype(np.float64)
            l = lab.reshape(-1)
            bg = f[:, l == -1]
            bg_sum += bg.sum(1)
            bg_sq += (bg ** 2).sum(1)
            n_bg += bg.shape[1]
            for c in class_ids:
                m = l == c
                if m.any():
                    pos[c][0] += f[:, m].sum(1)
                    pos[c][1] += int(m.sum())
        mu_bg = bg_sum / max(n_bg, 1)
        sd_bg = np.sqrt(np.maximum(bg_sq / max(n_bg, 1) - mu_bg ** 2, 0))
        out.append(dict(mu_bg=mu_bg, sd_bg=sd_bg, n_bg=n_bg,
                        pos={c: (v[0] / v[1] if v[1] else None, v[1]) for c, v in pos.items()}))
    return out


def imprint_rows(stats, class_ids, lo=LO, hi=HI, ridge=RIDGE):
    """{(scale, class): (w (C,), b)}; a class with no positive cell on a scale keeps an 'off' row (w = 0, b = lo - 4)."""
    rows = {}
    for s, st in enumerate(stats):
        for c in class_ids:
            mu, n = st["pos"][c]
            if mu is None or n == 0:
                rows[(s, c)] = (np.zeros_like(st["mu_bg"]), lo - 4.0)
                continue
            d = mu - st["mu_bg"]
            w = (hi - lo) * d / (float(d @ d) + ridge * len(d))
            rows[(s, c)] = (w, float(lo - w @ st["mu_bg"]))
    return rows


def write_rows(model, rows, cls_convs):
    """Write {(scale, class): (w, b)} into the classification convs (in place, no autograd)."""
    import torch

    convs = cls_convs(model)
    with torch.no_grad():
        for (s, c), (w, b) in rows.items():
            conv = convs[s]
            conv.weight[c, :, 0, 0] = torch.as_tensor(np.asarray(w), dtype=conv.weight.dtype, device=conv.weight.device)
            conv.bias[c] = float(b)


def kernel_script(class_ids) -> str:
    """Python source the scripted agent sends to the kernel: the functions above plus the calls, using only kernel globals."""
    import inspect

    src = "\n\n".join(inspect.getsource(f) for f in (class_stats, imprint_rows, write_rows))
    return (f"LO, HI, RIDGE = {LO}, {HI}, {RIDGE}\n" + src + "\n\n"
            "feats, geos = yc.cls_features(model, [d['path'] for d in dev])\n"
            "recs = [dict(boxes=np.asarray(d['boxes'], float).reshape(-1, 4), cls=np.asarray(d['cls'], int)) for d in dev]\n"
            f"stats = class_stats(feats, geos, recs, {list(class_ids)}, yc.strides(model), yc.cell_labels)\n"
            f"write_rows(model, imprint_rows(stats, {list(class_ids)}), yc.cls_convs)\n"
            "print('imprinted', len(stats), 'scales')\n")

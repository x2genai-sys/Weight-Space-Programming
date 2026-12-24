"""Class statistics of the classification-head inputs, and the no-LLM, no-gradient 'imprinting' baseline built from them.

Trusted side only: NOT copied into the sandbox, so an agent cannot find a ready-made solution there. The scripted `imprint`
agent sends the source of these functions through the kernel's python tool, exactly as an LLM agent would send code.

For each scale s and class c (cell labels: yolo_core.cell_labels):
  mu_pos[s][c]  mean feature over the core cells of c's boxes      mu_bg[s]  mean over background cells   sd_bg[s]  their sd
Imprinting writes the row that gives logit LO at the background mean and HI at the class mean, along the difference:
  w = (HI - LO) * d / (|d|^2 + RIDGE * C),  d = mu_pos - mu_bg;   b = LO - w . mu_bg
(RIDGE keeps it finite when the class and background means nearly coincide; with real features |d|^2 >> RIDGE * C.)
It uses the dev images only, with no gradients. It is the bar an LLM programmer must beat to show it adds anything.

fisher_rows (agent `lda`) is the stronger closed-form baseline (Fisher discriminant, as in classic imprinting / TFA-style
"novel rows from base features" literature, but solved, not trained):
  w = (S_pos + S_neg + LAM * tr/C * I)^-1 (mu_pos - mu_neg)     negatives = background AND every other class's core cells
and the row is calibrated on the dev cells: logit LO_F at the Q-quantile of the negative scores, HI_F at the median positive
score. Because the other classes' cells are negatives and the threshold sits above almost all of them, the new rows rarely win
the per-cell argmax on base objects, so base-class retention stays ~1 (plain imprinting drops it).

ridge_rows (agent `ridge`) is the strongest closed-form baseline: the recipe distilled from the Claude agents' own programs.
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


LAM_F, Q_F, LO_F, HI_F = 0.01, 0.999, -7.0, 1.0


def fisher_rows(feats, geos, records, class_ids, strides, cell_labels, lam=LAM_F, q=Q_F, lo=LO_F, hi=HI_F):
    """{(scale, class): (w, b)} by a regularised Fisher discriminant per scale and class (closed form, no gradients).
    Every labelled cell of another class is a negative for class c."""
    rows = {}
    for s, (F, stride) in enumerate(zip(feats, strides)):
        C = F.shape[1]
        X, L = [], []
        for i, (rec, geo) in enumerate(zip(records, geos)):
            X.append(F[i].reshape(C, -1).T)
            L.append(cell_labels(rec["boxes"], rec["cls"], geo, stride, F.shape[2:]).reshape(-1))
        X, L = np.concatenate(X).astype(np.float64), np.concatenate(L)
        for c in class_ids:
            P, N = X[L == c], X[(L != c) & (L != -2)]
            if len(P) < 2:
                rows[(s, c)] = (np.zeros(C), lo - 9.0)
                continue
            S = np.cov(P.T) + np.cov(N.T)
            S += lam * np.trace(S) / C * np.eye(C)
            w = np.linalg.solve(S, P.mean(0) - N.mean(0))
            w /= max(np.linalg.norm(w), 1e-12)
            sn = N @ w
            t_neg, t_pos = np.quantile(sn, q), np.median(P @ w)
            a = (hi - lo) / max(t_pos - t_neg, 0.05 * sn.std(), 1e-6)   # floor: an inseparable class gets a weak row
            rows[(s, c)] = (a * w, float(lo - a * t_neg))
    return rows


def ridge_rows(model, dev, class_ids, base_ids, yc, topk=20, qmin=0.7, neg=0.3, hi=2.0, slope=8.0, y_other=-8.0, y_bg=-8.0,
               w_pos=0.1, w_other=0.3, lam=0.1, power=4, batch=8):
    """{(scale, class): (w, b)}: one weighted ridge solve per scale and class (closed form, no gradients, no iterations).

    The recipe the Claude agents converged on for relearn_novel, written out once with one run's settings (claude_opus_1798091472
    t2, chosen there by cross-validation on the dev images; no test data involved). What it does beyond fisher_rows:
      positives   the cells whose PREDICTED BOX overlaps the object (IoU >= qmin, best topk per image and class), not the cells
                  near the box centre; the target logit hi + slope * (IoU - 1) grows with the IoU, so the best box ranks first
      views       8 copies of every image (flips, transpose, 0.75 zoom-out): 8 forward units per dev image
      prior       the solve shrinks towards the mean base-class row (without base classes: towards the class's own start row)
      background  target logit = what the base rows give there on average (without base classes: y_bg)
    Only the normal equations are kept, so memory does not grow with the number of images."""
    import torch
    from torchvision.ops import box_iou

    convs, D = yc.cls_convs(model), next(model.parameters()).device
    f64 = dict(device=D, dtype=torch.float64)
    ids, C, S = list(class_ids), convs[0].in_channels, len(convs)
    start = [torch.cat([c.weight.flatten(1), c.bias[:, None]], 1).to(**f64) for c in convs]
    eye = torch.eye(C + 1, **f64)

    def flip(x, b):
        return x.flip(-1), torch.stack([yc.SIZE - b[:, 2], b[:, 1], yc.SIZE - b[:, 0], b[:, 3]], 1)

    def transpose(x, b):
        return x.transpose(-1, -2), b[:, [1, 0, 3, 2]]

    def shrink(x, b, s=0.75):
        n = int(yc.SIZE * s)
        o = (yc.SIZE - n) // 2
        y = torch.full_like(x, 114 / 255)
        y[..., o:o + n, o:o + n] = torch.nn.functional.interpolate(x[None], size=(n, n), mode="bilinear", antialias=True)[0]
        return y, b * s + o

    def upside(x, b):
        return transpose(*flip(*transpose(x, b)))

    views = [lambda x, b: (x, b), flip, upside, lambda x, b: upside(*flip(x, b)), transpose, lambda x, b: flip(*transpose(x, b)),
             shrink, lambda x, b: shrink(*flip(x, b))]
    new = lambda: dict(A=torch.zeros(C + 1, C + 1, **f64), y=torch.zeros(C + 1, **f64), w=0.0, n=0)  # noqa: E731
    acc = {(s, c, g): new() for s in range(S) for c in ids for g in ("pos", "own")}
    acc.update({(s, None, g): new() for s in range(S) for g in ("bg", "object")})

    def add(key, X, y, w=None):
        if len(X):
            a, Xw = acc[key], X if w is None else X * w[:, None]
            a["A"] += Xw.T @ X
            a["y"] += Xw.T @ y
            a["w"] += float(len(X) if w is None else w.sum())
            a["n"] += len(X)

    store = {}
    hooks = [c.register_forward_pre_hook(lambda m, a, i=i: store.__setitem__(i, a[0].detach())) for i, c in enumerate(convs)]
    try:
        items = []
        for d in dev:
            a, r, (px, py) = yc.letterbox(yc.load_image(d["path"]))
            b = np.asarray(d["boxes"], float).reshape(-1, 4) * r + np.array([px, py, px, py])
            items.append((yc.to_batch([a], D)[0], torch.as_tensor(b, device=D).float(), [int(c) for c in d["cls"]]))
        jobs = [(v, it) for v in views for it in items]
        for j in range(0, len(jobs), batch):
            vb = [(*v(x, b), cls) for v, (x, b, cls) in jobs[j:j + batch]]
            P = yc.raw_forward(model, torch.stack([x for x, _, _ in vb]).contiguous())[:, :4]
            for i, (_, gt, cls) in enumerate(vb):
                p = P[i].T
                q = torch.zeros(p.shape[0], convs[0].out_channels, device=D)
                if cls:
                    iou = box_iou(torch.cat([p[:, :2] - p[:, 2:] / 2, p[:, :2] + p[:, 2:] / 2], 1), gt.float())
                    for g, c in enumerate(cls):
                        q[:, c] = torch.maximum(q[:, c], iou[:, g])
                best = q.max(1).values
                here = [c for c in ids if c in cls]
                pos = {c: (q[:, c] >= q[:, c].topk(topk).values[-1]) & (q[:, c] >= qmin) for c in here}
                o = 0
                for s in range(S):
                    X = store[s][i].flatten(1).T.to(torch.float64)
                    X = torch.cat([X, torch.ones(len(X), 1, **f64)], 1)
                    cells, o = slice(o, o + len(X)), o + len(X)
                    if base_ids:
                        free = (q[cells][:, base_ids] < 0.1).double()
                        y0 = ((X @ start[s][base_ids].T) * free).sum(1) / free.sum(1).clamp(min=1)
                    else:
                        y0 = torch.full((len(X),), y_bg, **f64)
                    bg = best[cells] < neg
                    add((s, None, "bg"), X[bg], y0[bg])
                    Xo, yo, qo = X[~bg], y0[~bg].clamp(max=y_other), q[cells][~bg].double()
                    add((s, None, "object"), Xo, yo)          # every object cell; a class's own cells are taken out below
                    for c in here:
                        k, own = pos[c][cells][~bg], qo[:, c] >= neg
                        add((s, c, "pos"), Xo[k], hi + slope * (qo[k, c] - 1), qo[k, c] ** power)
                        add((s, c, "own"), Xo[own], yo[own])
    finally:
        for h in hooks:
            h.remove()

    rows = {}
    for s in range(S):
        ref = start[s][base_ids] if base_ids else start[s][start[s][:, :C].abs().sum(1) > 0]
        spread = float((ref[:, :C] - ref[:, :C].mean(0)).pow(2).sum() / max(len(ref) - 1, 1) / C)
        R = lam * eye / max(spread, 1e-6)
        R[C, C] = lam / 100
        for c in ids:
            w0, A, y = (start[s][base_ids].mean(0) if base_ids else start[s][c]), R.clone(), torch.zeros(C + 1, **f64)
            p, own, every = acc[(s, c, "pos")], acc[(s, c, "own")], acc[(s, None, "object")]
            other = {k: every[k] - own[k] for k in every}
            for a, share in ((acc[(s, None, "bg")], 1.0), (other, w_other), (p, w_pos * min(1.0, p["n"] / (3 * len(views))))):
                if a["w"] > 0:
                    A += share / a["w"] * a["A"]
                    y += share / a["w"] * a["y"]
            row = w0 + torch.linalg.solve(A, y - (A - R) @ w0)
            rows[(s, c)] = (row[:C].cpu().numpy(), float(row[C]))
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


def kernel_script(class_ids, method: str = "imprint", base_ids=()) -> str:
    """Python source the scripted agent sends to the kernel: the functions above plus the calls, using only kernel globals.
    method: 'imprint' (mean difference), 'lda' (fisher_rows) or 'ridge' (ridge_rows)."""
    import inspect

    ids = list(class_ids)
    consts = f"LO, HI, RIDGE = {LO}, {HI}, {RIDGE}\nLAM_F, Q_F, LO_F, HI_F = {LAM_F}, {Q_F}, {LO_F}, {HI_F}\n\n"
    head = ("feats, geos = yc.cls_features(model, [d['path'] for d in dev])\n"
            "recs = [dict(boxes=np.asarray(d['boxes'], float).reshape(-1, 4), cls=np.asarray(d['cls'], int)) for d in dev]\n")
    if method == "ridge":
        src = "\n\n".join(inspect.getsource(f) for f in (ridge_rows, write_rows))
        return (f"{src}\n\nwrite_rows(model, ridge_rows(model, dev, {ids}, {list(base_ids)}, yc), yc.cls_convs)\n"
                "print('ridge: wrote', len(yc.cls_convs(model)), 'scales;', budget())\n")
    if method == "imprint":
        src = "\n\n".join(inspect.getsource(f) for f in (class_stats, imprint_rows, write_rows))
        call = (f"stats = class_stats(feats, geos, recs, {ids}, yc.strides(model), yc.cell_labels)\n"
                f"write_rows(model, imprint_rows(stats, {ids}), yc.cls_convs)\n")
    elif method == "lda":
        src = "\n\n".join(inspect.getsource(f) for f in (fisher_rows, write_rows))
        call = f"write_rows(model, fisher_rows(feats, geos, recs, {ids}, yc.strides(model), yc.cell_labels), yc.cls_convs)\n"
    else:
        raise ValueError(method)
    return consts + src + "\n\n" + head + call + f"print('{method}: wrote', len(feats), 'scales')\n"

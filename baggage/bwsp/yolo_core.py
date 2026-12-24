"""YOLO inference core shared by the trusted scorer and the sandboxed kernel.

Self-contained on purpose (imports only numpy, torch, cv2): the agent runner copies this file, metrics.py and kernel.py into
the sandbox work dir, so the agent never sees the rest of the repo or the test data. Keep it free of `bwsp` imports.

Why not ultralytics' own predictor: `YOLO.predict` fuses Conv+BatchNorm in place on first use, which renames and removes
parameters. An agent editing `model` would then edit a different object than the one the scorer loads. Here the raw
DetectionModel runs unfused in eval mode, the same way on both sides:
  letterbox to SIZE (pad 114, RGB, /255)  ->  model(x)  ->  (B, 4 + nc, anchors), boxes xywh in input pixels, class
  probabilities already sigmoided  ->  best class per anchor, conf >= CONF  ->  class-aware NMS (IoU NMS_IOU)  ->  top MAX_DET
  ->  boxes mapped back to original image pixels.
"""
from __future__ import annotations

import math

import numpy as np
import torch

# Full fp32 on GPU: PyTorch allows TF32 in cuDNN convolutions by default (about 10 mantissa bits on Ampere and newer), which
# makes GPU and CPU results drift apart. The scorer and the kernel both import this module, so both run without TF32.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

SIZE = 640
CONF = 0.001     # low threshold, as for mAP evaluation
NMS_IOU = 0.7
MAX_DET = 300
LOAD_THREADS = 8


# ----------------------------------------------------------------- images
def load_image(path: str) -> np.ndarray:
    """RGB uint8 array (H, W, 3)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img[:, :, ::-1])


def letterbox(img: np.ndarray, size: int = SIZE):
    """Resize keeping aspect ratio, pad to size x size with 114 (as ultralytics does). Returns (array, ratio, (padx, pady))."""
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top)


def _load_boxed(im):
    im = load_image(im) if isinstance(im, str) else im
    return im.shape[:2], letterbox(im)


def boxed_batches(images, batch):
    """Yield ([(h, w), ...], [letterbox output, ...]) per batch, in order. Files are read by a few threads, one batch ahead of
    the model, because reading PNGs takes longer than the forward pass; the arrays are the same as without threads."""
    from concurrent.futures import ThreadPoolExecutor

    chunks = [images[i:i + batch] for i in range(0, len(images), batch)]
    with ThreadPoolExecutor(LOAD_THREADS) as ex:
        ahead = []
        for j in range(len(chunks)):
            while len(ahead) < 4 and j + len(ahead) < len(chunks):
                ahead.append([ex.submit(_load_boxed, im) for im in chunks[j + len(ahead)]])
            got = [f.result() for f in ahead.pop(0)]
            yield [g[0] for g in got], [g[1] for g in got]


def to_batch(arrays, device) -> torch.Tensor:
    x = torch.from_numpy(np.stack(arrays)).to(device).permute(0, 3, 1, 2).float() / 255.0
    return x.contiguous()


# ----------------------------------------------------------------- model structure
def detect_head(model):
    """The ultralytics Detect module (last module of a DetectionModel)."""
    head = model.model[-1]
    if not hasattr(head, "cv3") or not hasattr(head, "nc"):
        raise ValueError(f"last module is {type(head).__name__}, not an ultralytics Detect head")
    if getattr(head, "end2end", False) or hasattr(head, "one2one_cv3"):
        raise ValueError("end-to-end (NMS-free) heads such as YOLOv10/YOLO26 are not supported yet; use a YOLOv8/YOLO11 model")
    return head


def cls_convs(model) -> list:
    """The final 1x1 classification conv of each scale (P3, P4, P5): weight (nc, C, 1, 1), bias (nc,). Row k = class k."""
    return [seq[-1] for seq in detect_head(model).cv3]


def cls_conv_names(model) -> list:
    """state_dict prefixes of cls_convs(), e.g. 'model.23.cv3.0.2'."""
    ids = {id(m): n for n, m in model.named_modules()}
    return [ids[id(c)] for c in cls_convs(model)]


def strides(model) -> list:
    return [int(s) for s in detect_head(model).stride.tolist()]


# ----------------------------------------------------------------- inference
def raw_forward(model, x: torch.Tensor) -> torch.Tensor:
    """(B, 4 + nc, anchors): xywh in input pixels, then sigmoid class scores."""
    out = model(x)
    if isinstance(out, (list, tuple)):
        out = out[0]
    if isinstance(out, dict):  # some versions return a dict in eval mode
        out = out.get("one2many", out.get("pred", next(iter(out.values()))))
        if isinstance(out, (list, tuple)):
            out = out[0]
    if isinstance(out, (list, tuple)):    # segment heads (e.g. YOLOE-seg): ((B, 4 + nc + nm, A), protos)
        out = out[0]
    return out[:, :4 + detect_head(model).nc]   # drop mask coefficients, if any


def nms(pred: torch.Tensor, conf: float = CONF, iou: float = NMS_IOU, max_det: int = MAX_DET, classes=None) -> list:
    """Per image an (N, 6) tensor: x1, y1, x2, y2, score, class. Best class per anchor, class-aware NMS.
    classes: if given, only these class ids compete for the per-anchor argmax (e.g. the threat classes of a model that also
    has the 80 COCO classes), so an unrelated class such as 'suitcase' cannot mask a threat on the same anchor."""
    import torchvision

    out = []
    sub = None if classes is None else torch.as_tensor(sorted(classes), device=pred.device)
    for p in pred:                        # (4 + nc, A)
        p = p.transpose(0, 1)            # (A, 4 + nc)
        sc = p[:, 4:] if sub is None else p[:, 4:][:, sub]
        score, cls = sc.max(1)
        if sub is not None:
            cls = sub[cls]
        keep = score >= conf
        b, score, cls = p[keep, :4], score[keep], cls[keep]
        xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        if len(score) > 30000:           # same safety cap as ultralytics
            top = score.topk(30000).indices
            xyxy, score, cls = xyxy[top], score[top], cls[top]
        k = torchvision.ops.batched_nms(xyxy, score, cls, iou)[:max_det]
        out.append(torch.cat([xyxy[k], score[k, None], cls[k, None].float()], 1))
    return out


@torch.no_grad()
def detect(model, images, device=None, batch: int = 16, conf: float = CONF, iou: float = NMS_IOU, max_det: int = MAX_DET,
           classes=None):
    """images: list of RGB uint8 arrays or file paths. Returns a list of numpy (N, 6) arrays (x1 y1 x2 y2 score class) in
    original pixel coordinates. classes: restrict decoding to these class ids (see nms)."""
    device = next(model.parameters()).device  # inputs follow the model; `device` is accepted for call-site clarity only
    results = []
    for sizes, boxed in boxed_batches(images, batch):
        pred = raw_forward(model, to_batch([b[0] for b in boxed], device))
        for det, (h, w), (_, r, (px, py)) in zip(nms(pred, conf, iou, max_det, classes), sizes, boxed):
            det = det.float().cpu().numpy()
            det[:, [0, 2]] = ((det[:, [0, 2]] - px) / r).clip(0, w)
            det[:, [1, 3]] = ((det[:, [1, 3]] - py) / r).clip(0, h)
            results.append(det)
    return results


@torch.no_grad()
def cls_features(model, images, device=None, batch: int = 16):
    """Inputs of the final classification convs, i.e. what each class row is dotted with.
    Returns (list per scale of float32 arrays (N, C, H, W), list of (ratio, (padx, pady), (h, w)) per image)."""
    device = next(model.parameters()).device  # inputs follow the model; `device` is accepted for call-site clarity only
    convs, store = cls_convs(model), {}
    hooks = [c.register_forward_pre_hook(lambda m, a, i=i: store.__setitem__(i, a[0].detach().float().cpu()))
             for i, c in enumerate(convs)]
    feats, geo = [[] for _ in convs], []
    try:
        for i in range(0, len(images), batch):
            chunk = [load_image(im) if isinstance(im, str) else im for im in images[i:i + batch]]
            boxed = [letterbox(im) for im in chunk]
            model(to_batch([b[0] for b in boxed], device))
            for s in range(len(convs)):
                feats[s].append(store[s].numpy())
            geo += [(r, pad, im.shape[:2]) for (_, r, pad), im in zip(boxed, chunk)]
    finally:
        for h in hooks:
            h.remove()
    return [np.concatenate(f) for f in feats], geo


def cell_labels(boxes_xyxy: np.ndarray, classes: np.ndarray, geo, stride: int, grid_hw, shrink: float = 0.5):
    """Per-cell labels on one scale for one image: -1 = background (cell centre outside every box), class id = positive
    (centre inside the box shrunk to `shrink` of its width and height; the cell holding the box centre always counts),
    -2 = ignore (inside a box but not in its core). Boxes in original pixels; geo = (ratio, (padx, pady), (h, w))."""
    r, (px, py), _ = geo
    gh, gw = grid_hw
    lab = np.full((gh, gw), -1, dtype=np.int64)
    cy, cx = (np.arange(gh) + 0.5) * stride, (np.arange(gw) + 0.5) * stride
    for b, c in zip(np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4), np.asarray(classes).reshape(-1)):
        x1, y1, x2, y2 = b[0] * r + px, b[1] * r + py, b[2] * r + px, b[3] * r + py
        inside = ((cy[:, None] >= y1) & (cy[:, None] <= y2)) & ((cx[None, :] >= x1) & (cx[None, :] <= x2))
        lab[inside & (lab == -1)] = -2
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
        core = ((np.abs(cy[:, None] - my) <= hh) & (np.abs(cx[None, :] - mx) <= hw))
        j, i = min(gh - 1, max(0, int(math.floor(my / stride)))), min(gw - 1, max(0, int(math.floor(mx / stride))))
        core[j, i] = True
        lab[core] = int(c)
    return lab

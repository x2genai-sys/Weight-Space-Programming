"""Detection metrics. Self-contained (numpy only): copied into the sandbox for the agent's dev evaluation.

map_coco() follows pycocotools COCOeval for bounding boxes, area range "all", no crowd boxes:
  * per image and class, detections sorted by score (stable) and cut to max_det (COCO: 100);
  * greedy matching in score order: each detection takes the unmatched ground truth with the highest IoU >= threshold;
  * per class, all images' detections merged and stably sorted by score; precision made non-increasing from the right and
    read at 101 recall points (0, 0.01, ..., 1); 0 where that recall is never reached;
  * AP of a class = mean over the 101 points; classes without ground truth are left out of the mean;
  * mAP50-95 = mean over IoU thresholds 0.50:0.05:0.95. tests/test_metrics.py checks it against pycocotools.
Note: ultralytics `val` interpolates differently, so its numbers differ slightly from these; compare only like with like.
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N, 4) and (M, 4) xyxy boxes (no +1, as in current pycocotools)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def _match(det_boxes, gt_boxes, thr):
    """Greedy COCO matching for one image and class; detections already in score order. Returns bool tp per detection."""
    tp = np.zeros(len(det_boxes), bool)
    if len(det_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    ious = box_iou(det_boxes, gt_boxes)
    taken = np.zeros(len(gt_boxes), bool)
    for d in range(len(det_boxes)):
        best, best_g = min(thr, 1 - 1e-10), -1
        for g in range(len(gt_boxes)):
            if taken[g] or ious[d, g] < best:
                continue
            best, best_g = ious[d, g], g
        if best_g >= 0:
            taken[best_g] = True
            tp[d] = True
    return tp


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """101-point COCO AP from per-detection tp flags and scores (pooled over images)."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order].astype(float)
    tpc, fpc = np.cumsum(tp), np.cumsum(1 - tp)
    recall = tpc / n_gt
    precision = tpc / (tpc + fpc + np.spacing(1))  # exactly as COCOeval.accumulate
    for i in range(len(precision) - 1, 0, -1):
        if precision[i] > precision[i - 1]:
            precision[i - 1] = precision[i]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    q = np.array([precision[i] if i < len(precision) else 0.0 for i in idx])
    return float(q.mean())


def map_coco(preds, gts, classes, max_det: int = 100) -> dict:
    """preds: per image an (N, 6) array x1 y1 x2 y2 score class. gts: per image (boxes (M, 4) xyxy, classes (M,)).
    classes: the class ids to evaluate (others are ignored on both sides). Class ids must already be in the same space.

    Returns dict(map50_95, map50, map75, per_class={id: dict(ap50_95, ap50, n_gt, n_det)}). A class without ground truth
    has NaN APs and is left out of the means; if no class has ground truth the means are NaN."""
    assert len(preds) == len(gts), "one prediction array per image"
    per_class = {}
    for c in classes:
        tps = {t: [] for t in range(len(IOU_THRESHOLDS))}
        scores, n_gt, n_det = [], 0, 0
        for det, (gb, gc) in zip(preds, gts):
            det = np.asarray(det, float).reshape(-1, 6)
            d = det[det[:, 5] == c]
            d = d[np.argsort(-d[:, 4], kind="mergesort")][:max_det]
            g = np.asarray(gb, float).reshape(-1, 4)[np.asarray(gc).reshape(-1) == c]
            n_gt += len(g)
            n_det += len(d)
            scores.append(d[:, 4])
            for t, thr in enumerate(IOU_THRESHOLDS):
                tps[t].append(_match(d[:, :4], g, thr))
        scores = np.concatenate(scores) if scores else np.zeros(0)
        aps = [average_precision(np.concatenate(tps[t]) if tps[t] else np.zeros(0, bool), scores, n_gt)
               for t in range(len(IOU_THRESHOLDS))]
        per_class[c] = dict(ap50_95=float(np.mean(aps)) if n_gt else float("nan"), ap50=aps[0], ap75=aps[5],
                            n_gt=int(n_gt), n_det=int(n_det))
    valid = [v for v in per_class.values() if v["n_gt"] > 0]

    def mean(key):
        return float(np.mean([v[key] for v in valid])) if valid else float("nan")

    return dict(map50_95=mean("ap50_95"), map50=mean("ap50"), map75=mean("ap75"), per_class=per_class)


def image_level(preds, gts, classes) -> dict:
    """Security-screening view: an image is 'threat' if it holds any ground truth of `classes`; its score is the highest
    detection score among `classes`. Returns AUROC and recall at 1% / 5% false-alarm rate, or n/a when the set lacks
    threat-free images (PIDray test images all contain items, so this needs negatives from elsewhere)."""
    y, s = [], []
    cl = np.asarray(list(classes))
    for det, (_, gc) in zip(preds, gts):
        det = np.asarray(det, float).reshape(-1, 6)
        d = det[np.isin(det[:, 5], cl)]
        s.append(float(d[:, 4].max()) if len(d) else 0.0)
        y.append(bool(np.isin(np.asarray(gc).reshape(-1), cl).any()))
    y, s = np.asarray(y), np.asarray(s)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return dict(n_pos=n_pos, n_neg=n_neg, auroc=None, recall_at_far01=None, recall_at_far05=None,
                    note="needs both threat and threat-free images")
    # AUROC by the rank statistic (ties count half)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks of ties
        m = s == v
        ranks[m] = ranks[m].mean()
    auroc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    def recall_at(far):
        thr = np.quantile(s[~y], 1 - far, method="higher")
        return float((s[y] > thr).mean())

    return dict(n_pos=n_pos, n_neg=n_neg, auroc=float(auroc), recall_at_far01=recall_at(0.01), recall_at_far05=recall_at(0.05))

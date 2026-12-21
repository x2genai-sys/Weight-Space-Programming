"""metrics.map_coco must equal pycocotools COCOeval (bbox, area 'all') on the same data."""
import contextlib
import io

import numpy as np
import pytest

from bwsp.metrics import box_iou, image_level, map_coco


def random_case(seed, n_img=12, n_cls=3):
    rng = np.random.default_rng(seed)
    preds, gts = [], []
    for _ in range(n_img):
        m = int(rng.integers(0, 6))
        xy = rng.uniform(0, 400, (m, 2))
        wh = rng.uniform(10, 120, (m, 2))
        gb = np.concatenate([xy, xy + wh], 1)
        gc = rng.integers(0, n_cls, m)
        dets = []
        for b, c in zip(gb, gc):  # noisy true positives, some with the wrong class
            if rng.random() < 0.8:
                jit = b + rng.normal(0, 8, 4)
                dets.append([*jit, rng.random(), c if rng.random() < 0.85 else (c + 1) % n_cls])
        for _ in range(int(rng.integers(0, 5))):  # false positives
            p = rng.uniform(0, 400, 2)
            dets.append([*p, *(p + rng.uniform(10, 100, 2)), rng.random() * 0.7, rng.integers(0, n_cls)])
        d = np.asarray(dets, float).reshape(-1, 6)
        # valid boxes only (x1 <= x2, y1 <= y2), as a detector produces; pycocotools handles inverted boxes differently
        d[:, :4] = np.concatenate([np.minimum(d[:, :2], d[:, 2:4]), np.maximum(d[:, :2], d[:, 2:4])], 1)
        preds.append(d)
        gts.append((gb, gc))
    return preds, gts


def coco_eval(preds, gts, classes):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, dets = [], [], []
    for i, (p, (gb, gc)) in enumerate(zip(preds, gts)):
        images.append(dict(id=i, width=1000, height=1000))
        for b, c in zip(gb, gc):
            anns.append(dict(id=len(anns) + 1, image_id=i, category_id=int(c), bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]],
                             area=float((b[2] - b[0]) * (b[3] - b[1])), iscrowd=0))
        for d in p:
            dets.append(dict(image_id=i, category_id=int(d[5]), bbox=[d[0], d[1], d[2] - d[0], d[3] - d[1]], score=float(d[4])))
    gt = COCO()
    gt.dataset = dict(images=images, annotations=anns, categories=[dict(id=c, name=str(c)) for c in classes])
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets) if dets else COCO()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.catIds = list(classes)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev.stats[0], ev.stats[1], ev.stats[2]


@pytest.mark.parametrize("seed", range(20))
def test_matches_pycocotools(seed):
    pytest.importorskip("pycocotools")
    preds, gts = random_case(seed)
    ours = map_coco(preds, gts, [0, 1, 2])
    ref = coco_eval(preds, gts, [0, 1, 2])
    assert ours["map50_95"] == pytest.approx(ref[0], abs=1e-9)
    assert ours["map50"] == pytest.approx(ref[1], abs=1e-9)
    assert ours["map75"] == pytest.approx(ref[2], abs=1e-9)


def test_perfect_and_empty():
    gb = np.array([[10, 10, 50, 50], [60, 60, 90, 120]], float)
    gts = [(gb, np.array([0, 1]))]
    perfect = [np.array([[*gb[0], 0.9, 0], [*gb[1], 0.8, 1]])]
    assert map_coco(perfect, gts, [0, 1])["map50_95"] == pytest.approx(1.0)
    assert map_coco([np.zeros((0, 6))], gts, [0, 1])["map50_95"] == 0.0
    r = map_coco(perfect, gts, [0, 1, 2])  # class 2 has no ground truth: left out of the mean
    assert np.isnan(r["per_class"][2]["ap50_95"]) and r["map50_95"] == pytest.approx(1.0)


def test_iou():
    assert box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(50 / 150)


def test_image_level_needs_negatives():
    gts = [(np.zeros((1, 4)), np.array([0]))]
    assert image_level([np.zeros((0, 6))], gts, [0])["auroc"] is None
    gts = [(np.zeros((1, 4)), np.array([0])), (np.zeros((0, 4)), np.array([], int))]
    preds = [np.array([[0, 0, 1, 1, 0.9, 0]]), np.array([[0, 0, 1, 1, 0.2, 0]])]
    assert image_level(preds, gts, [0])["auroc"] == 1.0

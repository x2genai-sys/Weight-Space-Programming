"""convert_pidray maps categories by NAME (json ids are scrambled here), clips boxes, drops crowd boxes, carves val from train."""
import json
import os
import sys

import numpy as np
import pytest

from bwsp import convert_pidray
from bwsp.data import PIDRAY_CLASSES, load_names, load_split


def make_src(root):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    ids = list(rng.permutation(np.arange(1, 13)) + 100)              # json ids unrelated to our order
    cats = [dict(id=int(i), name=n.capitalize() if k % 2 else n.upper()) for k, (i, n) in enumerate(zip(ids, PIDRAY_CLASSES))]
    truth = {}
    for split, n in [("train", 40), ("test_easy", 3), ("test_hard", 3), ("test_hidden", 3)]:
        os.makedirs(os.path.join(root, "imgs", split), exist_ok=True)
        images, anns = [], []
        for i in range(n):
            name = f"{split}_{i}.png"
            cv2.imwrite(os.path.join(root, "imgs", split, name), np.zeros((100, 200, 3), np.uint8))
            images.append(dict(id=i, file_name=name, width=200, height=100))
            c = i % 12
            anns.append(dict(id=len(anns), image_id=i, category_id=int(ids[c]), bbox=[10, 20, 30, 40], iscrowd=0))
            anns.append(dict(id=len(anns), image_id=i, category_id=int(ids[(c + 1) % 12]), bbox=[180, 80, 50, 50], iscrowd=0))
            anns.append(dict(id=len(anns), image_id=i, category_id=int(ids[c]), bbox=[0, 0, 5, 5], iscrowd=1))
            truth[name] = c
        with open(os.path.join(root, f"xray_{split}.json"), "w") as fh:
            json.dump(dict(images=images, annotations=anns, categories=cats), fh)
    return truth


def test_convert(tmp_path, monkeypatch):
    truth = make_src(str(tmp_path / "src"))
    out = str(tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["x", "--src", str(tmp_path / "src"), "--out", out])
    convert_pidray.main()
    assert load_names(out) == PIDRAY_CLASSES
    n = {s: len(load_split(out, s)) for s in ["train", "val", "easy", "hard", "hidden"]}
    assert n == dict(train=38, val=2, easy=3, hard=3, hidden=3)
    for s in ["train", "val", "easy"]:
        for r in load_split(out, s):
            name = os.path.basename(r["path"])
            assert len(r["cls"]) == 2                                   # crowd box dropped
            assert r["cls"][0] == truth[name]                           # mapped by name, not by json id
            np.testing.assert_allclose(r["boxes"][0], [10, 20, 40, 60], atol=1e-3)
            np.testing.assert_allclose(r["boxes"][1], [180, 80, 200, 100], atol=1e-3)   # clipped to the image
    rep = json.load(open(os.path.join(out, "conversion_report.json")))
    assert rep["counts"]["train"]["dropped_crowd"] == 40 and rep["counts"]["train"]["clipped"] == 40


def test_unknown_category_stops(tmp_path, monkeypatch):
    make_src(str(tmp_path / "src"))
    p = tmp_path / "src" / "xray_test_easy.json"
    d = json.load(open(p))
    d["categories"][0]["name"] = "umbrella"
    json.dump(d, open(p, "w"))
    monkeypatch.setattr(sys, "argv", ["x", "--src", str(tmp_path / "src"), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        convert_pidray.main()

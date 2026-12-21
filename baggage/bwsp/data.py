"""Datasets in YOLO format, deterministic k-shot sampling, and a synthetic stand-in for offline tests.

Layout (written by bwsp.convert_pidray, or any YOLO-format dataset with a names.json):
  <root>/names.json                    ["baton", "pliers", ...]   class id = list index
  <root>/images/<split>/<stem>.<ext>   (symlinks to the originals are fine)
  <root>/labels/<split>/<stem>.txt     one "cls cx cy w h" line per box, normalised to [0, 1]
  <root>/data.yaml                     for ultralytics training (train / val only; the test splits are never used to train)
Splits for PIDray: train, val (5% of the original train set, carved out deterministically), easy, hard, hidden.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List

import numpy as np

# PIDray category names as listed in the dataset README (github.com/bywang2018/security-dataset), lower case.
# The annotation files' own category ids are NOT assumed: convert_pidray maps by name.
PIDRAY_CLASSES = ["gun", "knife", "wrench", "pliers", "scissors", "hammer", "handcuffs", "baton", "sprayer", "powerbank",
                  "lighter", "bullet"]
PIDRAY_TEST_SPLITS = ["easy", "hard", "hidden"]
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def norm_name(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def load_names(root: str) -> List[str]:
    with open(os.path.join(root, "names.json")) as fh:
        return json.load(fh)


def load_split(root: str, split: str, limit: int | None = None, seed: int = 0) -> List[dict]:
    """Records dict(path, h, w, boxes (N, 4) xyxy pixels, cls (N,) int), sorted by file name. `limit` keeps a fixed random
    subset (same seed = same subset), for quicker evaluation; say so when reporting."""
    from PIL import Image

    img_dir, lab_dir = os.path.join(root, "images", split), os.path.join(root, "labels", split)
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"no split '{split}' under {root} (expected {img_dir})")
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT))
    if limit is not None and limit < len(files):
        files = sorted(random.Random(seed).sample(files, limit))
    recs = []
    for f in files:
        path = os.path.join(img_dir, f)
        with Image.open(path) as im:
            w, h = im.size
        lab = os.path.join(lab_dir, os.path.splitext(f)[0] + ".txt")
        rows = np.loadtxt(lab, ndmin=2) if os.path.exists(lab) and os.path.getsize(lab) else np.zeros((0, 5))
        cls = rows[:, 0].astype(np.int64)
        cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) if len(rows) else np.zeros((0, 4))
        recs.append(dict(path=os.path.abspath(path), h=h, w=w, boxes=boxes, cls=cls))
    return recs


def kshot(records: List[dict], class_ids, k: int, seed: int) -> List[dict]:
    """Few-shot dev set: for each class in `class_ids` (in order), k images containing it, sampled with `seed` from images not
    already picked (TFA-style). Every box of every class stays on a picked image. Fewer than k if the split has fewer."""
    rng = random.Random(seed)
    picked, order = set(), []
    for c in class_ids:
        cands = [i for i, r in enumerate(records) if c in set(r["cls"].tolist()) and i not in picked]
        for i in sorted(rng.sample(cands, min(k, len(cands)))):
            picked.add(i)
            order.append(i)
    return [records[i] for i in order]


def remap(records: List[dict], mapping: Dict[int, int], drop_unmapped: bool = True) -> List[dict]:
    """Change class ids (e.g. dataset id -> model class id). Boxes of unmapped classes are dropped."""
    out = []
    for r in records:
        keep = np.array([c in mapping for c in r["cls"].tolist()], bool) if drop_unmapped else np.ones(len(r["cls"]), bool)
        cls = np.array([mapping.get(int(c), int(c)) for c in r["cls"][keep]], dtype=np.int64)
        out.append(dict(r, boxes=r["boxes"][keep], cls=cls))
    return out


def write_yaml(root: str, names: List[str], train: str = "train", val: str = "val") -> str:
    path = os.path.join(root, "data.yaml")
    with open(path, "w") as fh:
        fh.write(f"path: {os.path.abspath(root)}\ntrain: images/{train}\nval: images/{val}\n")
        fh.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return path


# ----------------------------------------------------------------- synthetic data (tests only)
FAKE_CLASSES = ["bar", "ring", "cross"]


def make_fake(root: str, n_per_split: Dict[str, int], size=(320, 256), seed: int = 0) -> str:
    """Synthetic 'X-ray-like' images with three shape classes, in the layout above. For plumbing tests ONLY: numbers on it
    mean nothing about PIDray."""
    import cv2

    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "names.json"), "w") as fh:
        json.dump(FAKE_CLASSES, fh)
    W, H = size
    for split, n in n_per_split.items():
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
        for i in range(n):
            img = np.clip(rng.normal(215, 12, (H, W, 3)), 0, 255).astype(np.uint8)
            img[..., 0] = np.clip(img[..., 0].astype(int) + 25, 0, 255)  # bluish/orange tint like pseudo-colour X-ray
            lines = []
            for _ in range(int(rng.integers(1, 4))):
                c = int(rng.integers(0, 3))
                bw, bh = int(rng.integers(30, 90)), int(rng.integers(30, 90))
                x1, y1 = int(rng.integers(0, W - bw)), int(rng.integers(0, H - bh))
                col = tuple(int(v) for v in rng.integers(20, 120, 3))
                if c == 0:
                    cv2.rectangle(img, (x1, y1 + bh // 3), (x1 + bw, y1 + 2 * bh // 3), col, -1)
                    y1, bh = y1 + bh // 3, bh // 3 + 1
                elif c == 1:
                    cv2.ellipse(img, (x1 + bw // 2, y1 + bh // 2), (bw // 2, bh // 2), 0, 0, 360, col, 6)
                else:
                    cv2.line(img, (x1, y1), (x1 + bw, y1 + bh), col, 7)
                    cv2.line(img, (x1 + bw, y1), (x1, y1 + bh), col, 7)
                lines.append(f"{c} {(x1 + bw / 2) / W:.6f} {(y1 + bh / 2) / H:.6f} {bw / W:.6f} {bh / H:.6f}")
            cv2.imwrite(os.path.join(root, "images", split, f"{split}_{i:04d}.png"), img[:, :, ::-1])
            with open(os.path.join(root, "labels", split, f"{split}_{i:04d}.txt"), "w") as fh:
                fh.write("\n".join(lines) + "\n")
    write_yaml(root, FAKE_CLASSES)
    return root

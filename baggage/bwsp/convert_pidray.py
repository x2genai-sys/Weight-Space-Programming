"""Convert PIDray (COCO-style json annotations) to the YOLO layout in bwsp/data.py.

  python -m bwsp.convert_pidray --src ~/datasets/pidray --out data/pidray

PIDray's README does not document the extracted file names, so this does not assume them. It finds every COCO json under
--src (a dict with "images", "annotations", "categories") and decides its split from the file name (train / easy / hard /
hidden). If that is ambiguous, name them: --split train=path/a.json --split easy=path/b.json ...
Images are found by file name anywhere under --src (or --images) and symlinked, not copied.

Checks (the run stops rather than guess): every category name must be one of the 12 PIDray classes (matched by name, case and
punctuation ignored; ids in the json are not trusted), the four splits must exist, image names must be unique, and every
annotated image must be found. Crowd boxes, boxes outside the image and zero-size boxes are dropped and counted.
5% of train (fixed seed) becomes the 'val' split used to train reference models; the three test splits are never trained on.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

from .data import IMG_EXT, PIDRAY_CLASSES, PIDRAY_TEST_SPLITS, norm_name, write_yaml

SPLITS = ["train"] + PIDRAY_TEST_SPLITS
VAL_FRACTION, VAL_SEED = 0.05, 20211011


def find_jsons(src):
    found = {}
    for d, _, files in os.walk(src):
        for f in files:
            if not f.endswith(".json"):
                continue
            p = os.path.join(d, f)
            try:
                with open(p) as fh:
                    head = fh.read(4096)
            except OSError:
                continue
            if '"images"' not in head and '"annotations"' not in head and '"categories"' not in head:
                continue
            hits = [s for s in SPLITS if s in f.lower()]
            if len(hits) != 1:
                print(f"  skipping {p}: cannot tell its split from the name (use --split NAME=PATH)")
                continue
            if hits[0] in found:
                sys.exit(f"two json files look like split '{hits[0]}': {found[hits[0]]} and {p}; use --split")
            found[hits[0]] = p
    return found


def index_images(root):
    idx, dup = {}, set()
    for d, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                if f in idx:
                    dup.add(f)
                idx[f] = os.path.join(d, f)
    return idx, dup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the extracted PIDray folder")
    ap.add_argument("--images", default=None, help="where the images are, if not under --src")
    ap.add_argument("--out", default="data/pidray")
    ap.add_argument("--split", action="append", default=[], help="NAME=PATH, e.g. easy=/x/test_easy.json (repeatable)")
    a = ap.parse_args()

    jsons = dict(s.split("=", 1) for s in a.split) if a.split else find_jsons(a.src)
    missing = [s for s in SPLITS if s not in jsons]
    if missing:
        sys.exit(f"missing annotation files for splits {missing}; found {jsons}. Pass them with --split NAME=PATH.")
    print("annotation files:\n" + "\n".join(f"  {s:7s} {p}" for s, p in jsons.items()))
    idx, dup = index_images(a.images or a.src)
    print(f"indexed {len(idx)} image files under {a.images or a.src}")

    canon = {norm_name(n): i for i, n in enumerate(PIDRAY_CLASSES)}
    out_records = {}
    stats = defaultdict(Counter)
    for split, path in jsons.items():
        with open(path) as fh:
            coco = json.load(fh)
        cat_map = {}
        for c in coco["categories"]:
            k = norm_name(c["name"])
            if k not in canon:
                sys.exit(f"{path}: category {c['name']!r} (id {c['id']}) is not one of the PIDray classes {PIDRAY_CLASSES}")
            cat_map[c["id"]] = canon[k]
        print(f"  {split}: categories (json id -> name): "
              + ", ".join(f"{cid}->{PIDRAY_CLASSES[v]}" for cid, v in sorted(cat_map.items())))
        anns = defaultdict(list)
        for an in coco["annotations"]:
            anns[an["image_id"]].append(an)
        recs = []
        for im in coco["images"]:
            name = os.path.basename(im["file_name"])
            if name in dup:
                sys.exit(f"image name {name} occurs more than once under the image folder; cannot match it safely")
            if name not in idx:
                sys.exit(f"{split}: image {im['file_name']} not found under {a.images or a.src}")
            W, H = float(im["width"]), float(im["height"])
            lines = []
            for an in anns.get(im["id"], []):
                if an.get("iscrowd", 0):
                    stats[split]["dropped_crowd"] += 1
                    continue
                x, y, w, h = (float(v) for v in an["bbox"])
                x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(W, x + w), min(H, y + h)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    stats[split]["dropped_degenerate"] += 1
                    continue
                if (x1, y1, x2, y2) != (x, y, x + w, y + h):
                    stats[split]["clipped"] += 1
                c = cat_map[an["category_id"]]
                stats[split][PIDRAY_CLASSES[c]] += 1
                lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            if not lines:
                stats[split]["images_without_boxes"] += 1
            recs.append((name, lines))
        out_records[split] = recs

    # carve val out of train, deterministically
    train = sorted(out_records["train"])
    rng = random.Random(VAL_SEED)
    val_names = set(rng.sample([n for n, _ in train], max(1, int(round(VAL_FRACTION * len(train))))))
    out_records["val"] = [r for r in train if r[0] in val_names]
    out_records["train"] = [r for r in train if r[0] not in val_names]

    # no image may be in two splits
    seen = {}
    for split, recs in out_records.items():
        for n, _ in recs:
            if n in seen:
                sys.exit(f"image {n} is in both {seen[n]} and {split}")
            seen[n] = split

    for split, recs in out_records.items():
        idir, ldir = os.path.join(a.out, "images", split), os.path.join(a.out, "labels", split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        for name, lines in recs:
            dst = os.path.join(idir, name)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(idx[name]), dst)
            with open(os.path.join(ldir, os.path.splitext(name)[0] + ".txt"), "w") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))
    with open(os.path.join(a.out, "names.json"), "w") as fh:
        json.dump(PIDRAY_CLASSES, fh)
    write_yaml(a.out, PIDRAY_CLASSES)
    with open(os.path.join(a.out, "conversion_report.json"), "w") as fh:
        json.dump(dict(sources=jsons, images={s: len(r) for s, r in out_records.items()},
                       counts={s: dict(c) for s, c in stats.items()}), fh, indent=1)

    print("\nimages per split: " + ", ".join(f"{s} {len(r)}" for s, r in out_records.items()))
    print(f"{'class':12s}" + "".join(f"{s:>9s}" for s in SPLITS))
    for n in PIDRAY_CLASSES:
        print(f"{n:12s}" + "".join(f"{stats[s][n]:9d}" for s in SPLITS))
    other = {s: {k: v for k, v in c.items() if k not in PIDRAY_CLASSES} for s, c in stats.items()}
    print(f"dropped / clipped / empty: {other}")
    print("(boxes in 'train' above include the val images; val was carved out after counting)")
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()

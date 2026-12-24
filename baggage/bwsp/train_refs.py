"""Train the reference detectors (ordinary gradient training; this is setup, not weight-space programming).

  python -m bwsp.train_refs --which full12 --epochs 50     # all 12 classes: the clean model for repair_* tasks
  python -m bwsp.train_refs --which base8  --epochs 50     # the 8 BASE classes only: the start of add_novel
  python -m bwsp.train_refs --crosscheck refs/full12.pt --split easy --limit 500

base8 is trained on a copy of the dataset whose labels keep only the base classes (novel objects stay in the images,
unlabelled), which is the standard few-shot detection protocol. Both start from COCO-pretrained yolo11n weights and train on
'train', validate on 'val' (carved from train); the test splits are never used.

--crosscheck compares this package's evaluator with ultralytics' own `val` on the same images. They will not agree exactly
(ultralytics uses rectangular batches, multi-label decoding and a different AP interpolation), but they should be close; a large
gap means something in the pipeline is wrong.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from .data import load_names, write_yaml
from .tasks import BASE


def make_base8(src, dst):
    names = load_names(src)
    keep = {names.index(n): i for i, n in enumerate(BASE)}
    for split in ("train", "val"):
        idir, ldir = os.path.join(dst, "images", split), os.path.join(dst, "labels", split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        sdir = os.path.join(src, "images", split)
        for f in sorted(os.listdir(sdir)):
            d = os.path.join(idir, f)
            if not os.path.lexists(d):
                os.symlink(os.path.realpath(os.path.join(sdir, f)), d)
            stem = os.path.splitext(f)[0]
            lab = os.path.join(src, "labels", split, stem + ".txt")
            lines = open(lab).read().split("\n") if os.path.exists(lab) else []
            out = [f"{keep[int(l.split()[0])]} {' '.join(l.split()[1:])}" for l in lines if l.strip() and int(l.split()[0]) in keep]
            with open(os.path.join(ldir, stem + ".txt"), "w") as fh:
                fh.write("\n".join(out) + ("\n" if out else ""))
    with open(os.path.join(dst, "names.json"), "w") as fh:
        json.dump(BASE, fh)
    return write_yaml(dst, BASE)


def crosscheck(weights, data, split, limit, device):
    import tempfile

    import numpy as np

    from . import yolo_core as yc
    from .data import load_split
    from .metrics import map_coco
    from .tasks import load_model

    recs = load_split(data, split, limit=limit, seed=1234)
    model, names = load_model(weights)
    ds = load_names(data)
    m2d = np.array([ds.index(n) for n in names])
    preds = yc.detect(model.to(device), [r["path"] for r in recs], device=device)
    preds = [np.concatenate([p[:, :5], m2d[p[:, 5].astype(int)][:, None]], 1) for p in preds]
    ours = map_coco(preds, [(r["boxes"], r["cls"]) for r in recs], sorted(set(m2d.tolist())))
    print(f"this package : mAP50-95 {ours['map50_95']:.4f}  mAP50 {ours['map50']:.4f}  ({len(recs)} {split} images)")

    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as d:  # a split dir holding exactly the same images
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(d, sub, "x"))
        for r in recs:
            os.symlink(os.path.realpath(r["path"]), os.path.join(d, "images", "x", os.path.basename(r["path"])))
            stem = os.path.splitext(os.path.basename(r["path"]))[0]
            shutil.copy(os.path.join(data, "labels", split, stem + ".txt"), os.path.join(d, "labels", "x", stem + ".txt"))
        yml = write_yaml(d, ds, train="x", val="x")
        m = YOLO(weights).val(data=yml, split="val", imgsz=yc.SIZE, conf=yc.CONF, iou=yc.NMS_IOU, device=device, plots=False,
                              verbose=False, project=d)
        print(f"ultralytics  : mAP50-95 {m.box.map:.4f}  mAP50 {m.box.map50:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=["full12", "base8"])
    ap.add_argument("--data", default="data/pidray")
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--init", default="yolo11n.pt", help="COCO-pretrained start for training")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="another seed (with another --refs) gives an independent network")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--crosscheck", default=None, help="weights to compare evaluators on")
    ap.add_argument("--split", default="easy")
    ap.add_argument("--limit", type=int, default=500)
    a = ap.parse_args()

    if a.crosscheck:
        dev = f"cuda:{a.device}" if a.device.isdigit() else a.device
        crosscheck(a.crosscheck, a.data, a.split, a.limit, dev)
        return
    if not a.which:
        ap.error("--which or --crosscheck is required")
    from ultralytics import YOLO

    yml = os.path.join(a.data, "data.yaml") if a.which == "full12" else make_base8(a.data, a.data.rstrip("/") + "_base8")
    os.makedirs(a.refs, exist_ok=True)
    res = YOLO(a.init).train(data=os.path.abspath(yml), epochs=a.epochs, imgsz=640, batch=a.batch, workers=a.workers,
                             device=a.device, seed=a.seed, deterministic=True, project=os.path.abspath(os.path.join(a.refs, "runs")),
                             name=a.which, exist_ok=True, plots=False)
    best = os.path.join(str(res.save_dir), "weights", "best.pt")
    shutil.copy(best, os.path.join(a.refs, f"{a.which}.pt"))
    print(f"saved {os.path.join(a.refs, a.which + '.pt')} (from {best})")


if __name__ == "__main__":
    main()

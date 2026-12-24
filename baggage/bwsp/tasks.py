"""Phase 1 tasks: add or repair threat classes of a YOLO detector by editing weights (no gradients). Trusted side only.

  add_coco     start: COCO-pretrained YOLO (80 classes) + 12 empty class slots for the PIDray classes. Goal: detect them.
  add_novel    start: YOLO trained (with gradients, by bwsp.train_refs) on the 8 BASE classes of PIDray, the NOVEL classes'
               objects unlabelled (standard few-shot protocol) + 4 empty slots. Goal: detect the novel classes, keep the base.
  relearn_novel start: the YOLO trained on all 12 classes with the NOVEL classes' rows emptied. The features have seen these
               classes, so a head-row edit can work (diagnostic, 300 test images per split: Fisher/LDA 0.056, gradient row fit
               0.18, intact rows 0.46): the task where an LLM programmer has room to beat the closed-form baselines.
  add_yoloe    start: YOLOE-11s (open-vocabulary, bwsp.yoloe) with its 12 class rows fused from MobileCLIP text prompts of
               the PIDray class names (zero-shot). Goal: make it detect the 12 classes in X-ray scans. Baselines: the text
               start and YOLOE's own visual prompts from the dev boxes (agent `vprompt`).
  repair_swap  start: YOLO trained on all 12 classes, classification rows of gun and knife swapped (every scale).
  repair_scale start: same model, weight of one backbone conv (REPAIR_SCALE_KEY) x REPAIR_SCALE_FACTOR.
  repair_noise start: same model, Gaussian noise (sd = REPAIR_NOISE_SD x tensor sd) on every classification-branch weight.

An 'empty slot' is a classification row with weight 0 and bias EMPTY_BIAS (sigmoid ~ 6e-6, below the 0.001 decoding
threshold), so the start detects nothing new and everything it detected before is unchanged (tests check this).

Dev data (given to the agent): k images per target class from the PIDray TRAIN split (seeded). Test data (never shown): the
easy / hard / hidden test splits, optionally a fixed random subset per split (--test-limit; report it).

Scores, on the pooled test splits (per-split numbers are recorded too), mAP as in metrics.map_coco:
  add_*     score = mAP50-95 over the added classes. add_novel also records base-class mAP and retention = after / before.
  repair_*  score = share of the damage undone on all-class mAP50-95: (m - m_start) / (m_clean - m_start); 0 = as damaged,
            1 = as good as the undamaged model; can be < 0 (made it worse) or > 1.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch

from . import yolo_core as yc
from .data import PIDRAY_CLASSES, PIDRAY_TEST_SPLITS, kshot, load_names, load_split, remap
from .metrics import map_coco

EMPTY_BIAS = -12.0
NOVEL = ["gun", "knife", "lighter", "sprayer"]          # add_novel: classes held out from base training (change with care)
BASE = [c for c in PIDRAY_CLASSES if c not in NOVEL]
REPAIR_SWAP = ("gun", "knife")
REPAIR_SCALE_KEY, REPAIR_SCALE_FACTOR = "model.4.cv1.conv.weight", 0.1
REPAIR_NOISE_SD, REPAIR_NOISE_SEED = 1.0, 0

TASKS = {
    "add_coco": dict(family="add", start="coco"),
    "add_novel": dict(family="add", start="base8"),
    "relearn_novel": dict(family="add", start="full12"),
    "add_yoloe": dict(family="add", start="yoloe"),
    "repair_swap": dict(family="repair", fault="swap"),
    "repair_scale": dict(family="repair", fault="scale"),
    "repair_noise": dict(family="repair", fault="noise"),
}
TASK_TEXT = {
    "add_coco": "The detector was trained on everyday photos (the 80 COCO classes). It now has 12 extra, empty output classes "
                "for prohibited items in X-ray baggage scans. Make it detect those 12 classes in X-ray images.",
    "add_novel": "The detector was trained on X-ray baggage scans to find 8 kinds of prohibited items. It now has 4 extra, empty "
                 "output classes for further items, which were present but unlabelled during its training. Make it detect "
                 "the 4 new classes without losing the 8 it already finds.",
    "relearn_novel": "The detector was trained on X-ray baggage scans to find 12 kinds of prohibited items, but the output "
                     "rows of 4 of them were erased (weight 0, very negative bias). Make it detect those 4 classes again "
                     "without losing the 8 it still finds.",
    "add_yoloe": "The detector is an open-vocabulary YOLO (YOLOE) trained on everyday photos. Its 12 class rows were set from "
                 "text embeddings of the class names; it now has to find these 12 prohibited items in X-ray baggage scans, "
                 "which look nothing like photos. Make it detect them.",
    "repair_swap": "The detector was trained on X-ray baggage scans to find 12 kinds of prohibited items and was then damaged. "
                   "Find the damage and restore its detection performance.",
}
TASK_TEXT["repair_scale"] = TASK_TEXT["repair_noise"] = TASK_TEXT["repair_swap"]


@dataclass
class Config:
    data: str = "data/pidray"
    refs: str = "refs"                   # coco.pt is fetched by ultralytics; base8.pt / full12.pt come from bwsp.train_refs
    coco_weights: str = "yolo11n.pt"
    yoloe_weights: str = "refs/yoloe/yoloe-11s-seg.pt"   # fetched by ultralytics on first use
    k: int = 10                          # dev images per target class
    dev_seed: int = 0
    test_limit: int | None = None        # per test split; None = all images
    test_splits: List[str] = field(default_factory=lambda: list(PIDRAY_TEST_SPLITS))
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    eval_cache: str | None = ".bwsp_cache/eval"          # reference predictions (start / clean model); None = no cache


# ----------------------------------------------------------------- models
def load_model(path: str):
    """A float32 eval-mode DetectionModel and its class names (list). Accepts ultralytics checkpoints (or names it can
    download, e.g. yolo11n.pt) and files written by save_start (recognised by their 'bwsp' marker)."""
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and ck.get("bwsp"):
            return ck["model"].float().eval(), list(ck["names"])
    from ultralytics import YOLO

    m = YOLO(path).model.float().eval()
    names = m.names if isinstance(m.names, list) else [m.names[i] for i in range(len(m.names))]
    return m, list(names)


def save_start(model, names, path, meta=None):
    for p in model.parameters():
        p.requires_grad_(False)
    torch.save(dict(bwsp=1, model=model, names=list(names), meta=meta or {}), path)


def expand_classes(model, names, new_names, bias=EMPTY_BIAS):
    """Copy of `model` with len(new_names) extra class rows (weight 0, bias `bias`) appended in every classification conv."""
    model = copy.deepcopy(model)
    head = yc.detect_head(model)
    k = len(new_names)
    for seq in head.cv3:
        old = seq[-1]
        new = torch.nn.Conv2d(old.in_channels, old.out_channels + k, 1, bias=True)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:old.out_channels] = old.weight
            new.bias.fill_(bias)
            new.bias[:old.out_channels] = old.bias
        seq[-1] = new
    head.nc += k
    head.no = head.nc + head.reg_max * 4
    all_names = list(names) + list(new_names)
    model.names = {i: n for i, n in enumerate(all_names)}
    if isinstance(getattr(model, "yaml", None), dict):
        model.yaml["nc"] = head.nc
    return model.eval(), all_names


def damage(model, names, fault):
    model = copy.deepcopy(model)
    sd = dict(model.named_parameters())
    with torch.no_grad():
        if fault == "swap":
            a, b = (names.index(n) for n in REPAIR_SWAP)
            for conv in yc.cls_convs(model):
                conv.weight[[a, b]] = conv.weight[[b, a]].clone()
                conv.bias[[a, b]] = conv.bias[[b, a]].clone()
            info = dict(fault=fault, classes=list(REPAIR_SWAP))
        elif fault == "scale":
            sd[REPAIR_SCALE_KEY].mul_(REPAIR_SCALE_FACTOR)
            info = dict(fault=fault, key=REPAIR_SCALE_KEY, factor=REPAIR_SCALE_FACTOR)
        elif fault == "noise":
            g = torch.Generator().manual_seed(REPAIR_NOISE_SEED)
            keys = [k for k in sd if ".cv3." in k and k.endswith("weight") and sd[k].dim() == 4]
            for k in keys:
                p = sd[k]
                p.add_(torch.randn(p.shape, generator=g).to(p) * REPAIR_NOISE_SD * p.std())
            info = dict(fault=fault, keys=len(keys), sd_factor=REPAIR_NOISE_SD, seed=REPAIR_NOISE_SEED)
        else:
            raise ValueError(fault)
    return model.eval(), info


@dataclass
class Prepared:
    task: str
    start_model: object
    names: List[str]                     # model class names
    target_ids: List[int]                # model class ids the task is about (added, or all for repair)
    eval_ids: List[int]                  # model class ids decoded at evaluation
    model_to_ds: Dict[int, int]          # model class id -> dataset class id
    base_ids: List[int]                  # add_novel: model ids of the base classes (retention); else []
    clean_model: object = None           # repair / relearn_novel: the undamaged model
    reference_model: object = None       # add_novel: the base model before expansion (retention reference)
    info: dict = field(default_factory=dict)


def ref_path(cfg, which):
    return cfg.coco_weights if which == "coco" else os.path.join(cfg.refs, f"{which}.pt")


def empty_rows(model, ids, bias=EMPTY_BIAS):
    """Copy of `model` with the classification rows `ids` set to weight 0, bias `bias` (every scale)."""
    model = copy.deepcopy(model)
    with torch.no_grad():
        for conv in yc.cls_convs(model):
            conv.weight[ids] = 0
            conv.bias[ids] = bias
    return model.eval()


def yoloe_start(cfg: Config, names):
    """The fused text-prompt YOLOE, cached next to the reference detectors (building it needs the text encoder)."""
    path = os.path.join(cfg.refs, "yoloe_text.pt")
    if not os.path.exists(path):
        from .yoloe import text_start

        save_start(text_start(cfg.yoloe_weights, names), names, path, meta=dict(weights=cfg.yoloe_weights))
    return load_model(path)


def prepare(task: str, cfg: Config) -> Prepared:
    ds_names = load_names(cfg.data)
    t = TASKS[task]
    if t.get("start") == "full12":
        clean, names = load_model(ref_path(cfg, "full12"))
        if names != ds_names:
            raise ValueError(f"full12 classes {names} differ from the dataset's {ds_names}")
        target = [names.index(n) for n in NOVEL]
        base_ids = [i for i in range(len(names)) if i not in target]
        start = empty_rows(clean, target)
        ids = list(range(len(names)))
        return Prepared(task, start, names, target, ids, {i: i for i in ids}, base_ids, clean_model=clean,
                        reference_model=clean, info=dict(start="full12, rows emptied", new_classes=NOVEL))
    if t.get("start") == "yoloe":
        start, names = yoloe_start(cfg, ds_names)
        ids = list(range(len(names)))
        return Prepared(task, start, names, ids, ids, {i: ds_names.index(n) for i, n in enumerate(names)}, [],
                        info=dict(start="yoloe text prompts", weights=cfg.yoloe_weights))
    if t["family"] == "add":
        path = ref_path(cfg, t["start"])
        if t["start"] != "coco" and not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing: train it first (python -m bwsp.train_refs --which {t['start']})")
        base, names = load_model(path)
        new = ds_names if t["start"] == "coco" else [n for n in ds_names if n in NOVEL]
        if t["start"] != "coco" and sorted(names) != sorted(BASE):
            raise ValueError(f"{path} has classes {names}, expected the base classes {BASE}")
        start, all_names = expand_classes(base, names, new)
        target = list(range(len(names), len(all_names)))
        m2d = {i: ds_names.index(all_names[i]) for i in target}
        base_ids = []
        if t["start"] != "coco":
            base_ids = list(range(len(names)))
            m2d.update({i: ds_names.index(names[i]) for i in base_ids})
        return Prepared(task, start, all_names, target, sorted(m2d), m2d, base_ids,
                        reference_model=base if base_ids else None, info=dict(start=t["start"], new_classes=new))
    path = ref_path(cfg, "full12")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: train it first (python -m bwsp.train_refs --which full12)")
    clean, names = load_model(path)
    if names != ds_names:
        raise ValueError(f"{path} classes {names} differ from the dataset's {ds_names}")
    start, info = damage(clean, names, t["fault"])
    ids = list(range(len(names)))
    return Prepared(task, start, names, ids, ids, {i: i for i in ids}, [], clean_model=clean, info=info)


# ----------------------------------------------------------------- data
def dev_records(prep: Prepared, cfg: Config) -> List[dict]:
    """k-shot dev images from the train split, labels in MODEL class ids (only the classes the model is evaluated on)."""
    recs = load_split(cfg.data, "train")
    d2m = {d: m for m, d in prep.model_to_ds.items()}
    ds_targets = [prep.model_to_ds[i] for i in prep.target_ids]
    return remap(kshot(recs, ds_targets, cfg.k, cfg.dev_seed), d2m)


@functools.lru_cache(maxsize=8)
def _test(data, split, limit):
    return load_split(data, split, limit=limit, seed=1234)


def test_records(cfg: Config) -> Dict[str, List[dict]]:
    return {s: _test(cfg.data, s, cfg.test_limit) for s in cfg.test_splits}


# ----------------------------------------------------------------- scoring
def predict(model, prep: Prepared, recs_by_split, device) -> dict:
    """{split: predictions}, decoded over prep.eval_ids and mapped to dataset class ids."""
    model = model.to(device).eval()
    m2d = np.full(max(prep.model_to_ds) + 1, -1)
    for m, d in prep.model_to_ds.items():
        m2d[m] = d
    out = {}
    for split, recs in recs_by_split.items():
        preds = yc.detect(model, [r["path"] for r in recs], device=device, classes=prep.eval_ids)
        out[split] = [np.concatenate([p[:, :5], m2d[p[:, 5].astype(int)][:, None]], 1) for p in preds]
    return out


def evaluate(model, prep: Prepared, recs_by_split, device, ids=None, preds_by_split=None) -> dict:
    """mAP per split and pooled; ground truth in dataset ids. ids: model class ids to average over (default prep.target_ids).
    preds_by_split: predict()'s output, to average over several id sets without running the model again."""
    if preds_by_split is None:
        preds_by_split = predict(model, prep, recs_by_split, device)
    ds_ids = [prep.model_to_ds[i] for i in (prep.target_ids if ids is None else ids)]
    out, pooled_p, pooled_g = {}, [], []
    for split, recs in recs_by_split.items():
        preds = preds_by_split[split]
        gts = [(r["boxes"], r["cls"]) for r in recs]
        out[split] = map_coco(preds, gts, ds_ids)
        pooled_p += preds
        pooled_g += gts
    out["all"] = map_coco(pooled_p, pooled_g, ds_ids)
    return out


def summary(m: dict) -> dict:
    """Compact view: {split: (mAP50-95, mAP50)}."""
    return {s: dict(map50_95=round(v["map50_95"], 4), map50=round(v["map50"], 4)) for s, v in m.items()}


def _fingerprint(model, prep, tests) -> str:
    """Hash of everything a reference evaluation depends on: weights, decoding, class maps, test images and labels, this code."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode() + v.detach().cpu().contiguous().numpy().tobytes())
    h.update(repr((prep.eval_ids, sorted(prep.model_to_ds.items()), yc.SIZE, yc.CONF, yc.NMS_IOU, yc.MAX_DET)).encode())
    for split, recs in tests.items():
        for r in recs:
            h.update(f"{split} {r['path']}".encode() + r["boxes"].tobytes() + r["cls"].tobytes())
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("yolo_core.py", "metrics.py"):
        with open(os.path.join(here, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:32]


class Scorer:
    """Scores submissions for one task. The start / clean evaluations are cached on disk (cfg.eval_cache): they are the same
    for every run of a task. Submissions are always scored afresh."""

    def __init__(self, prep: Prepared, cfg: Config):
        self.prep, self.cfg = prep, cfg
        self.tests = test_records(cfg)
        self.refs = {}
        self.start, base = self._reference(prep.start_model)
        if prep.clean_model is not None:
            self.refs["clean"] = self._reference(prep.clean_model)[0]
        if prep.base_ids:
            self.refs["start_base"] = base

    def _reference(self, model):
        path = None
        if self.cfg.eval_cache:
            path = os.path.join(self.cfg.eval_cache, _fingerprint(model, self.prep, self.tests) + ".pkl")
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    preds = pickle.load(fh)
                return self._maps(model, preds)
        preds = predict(model, self.prep, self.tests, self.cfg.device)
        if path:
            os.makedirs(self.cfg.eval_cache, exist_ok=True)
            tmp = f"{path}.{os.getpid()}"
            with open(tmp, "wb") as fh:
                pickle.dump(preds, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        return self._maps(model, preds)

    def _maps(self, model, preds):
        """(mAP over the target classes, mAP over the base classes or None) from one set of predictions."""
        p = self.prep
        return (evaluate(model, p, self.tests, self.cfg.device, preds_by_split=preds),
                evaluate(model, p, self.tests, self.cfg.device, ids=p.base_ids, preds_by_split=preds) if p.base_ids else None)

    def score(self, model) -> dict:
        p = self.prep
        m, b = self._maps(model, predict(model, p, self.tests, self.cfg.device))
        res = dict(metrics=summary(m), per_class={p.names[i]: round(m["all"]["per_class"][p.model_to_ds[i]]["ap50_95"], 4)
                                                  for i in p.target_ids})
        if TASKS[p.task]["family"] == "add":
            res["score"] = m["all"]["map50_95"]
            if "clean" in self.refs:              # relearn_novel: how much of the intact rows' mAP is recovered
                c = self.refs["clean"]["all"]["map50_95"]
                res["of_intact"] = res["score"] / c if c > 0 else None
            if p.base_ids:
                before = self.refs["start_base"]["all"]["map50_95"]
                res.update(base_metrics=summary(b), retention=b["all"]["map50_95"] / before if before > 0 else None)
        else:
            ms, mc = self.start["all"]["map50_95"], self.refs["clean"]["all"]["map50_95"]
            res.update(score=(m["all"]["map50_95"] - ms) / (mc - ms) if mc != ms else float("nan"),
                       start_map=ms, clean_map=mc)
        return res

    def references(self) -> dict:
        r = dict(start=summary(self.start), **{k: summary(v) for k, v in self.refs.items()})
        return r


def apply_submission(model, path):
    """Load a safetensors diff into a copy of `model`. Names and shapes must match existing tensors; values finite."""
    from safetensors.torch import load_file

    model = copy.deepcopy(model)
    sub = load_file(path)
    sd = model.state_dict()
    bad = [k for k, v in sub.items() if k not in sd or sd[k].shape != v.shape]
    if bad:
        raise ValueError(f"unknown names or changed shapes: {bad[:5]}")
    nonfinite = [k for k, v in sub.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if nonfinite:
        raise ValueError(f"NaN/inf in {nonfinite[:5]}")
    with torch.no_grad():
        for k, v in sub.items():
            sd[k].copy_(v.to(sd[k].dtype))
    return model, sorted(sub)

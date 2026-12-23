"""End-to-end plumbing on synthetic data with a randomly initialised YOLO11n (CPU, offline). Scores here mean nothing; the
tests check equalities that hold only if the pipeline is right."""
import argparse
import copy
import json
import os
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("ultralytics")

from bwsp import data as D  # noqa: E402
from bwsp import tasks as T  # noqa: E402
from bwsp import yolo_core as yc  # noqa: E402
from bwsp.imprint import class_stats, imprint_rows, write_rows  # noqa: E402


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("bwsp")
    data = D.make_fake(str(root / "data"), {"train": 24, "easy": 6, "hard": 6, "hidden": 6})
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    m = DetectionModel("yolo11n.yaml", nc=80, verbose=False).float().eval()
    coco = str(root / "fakecoco.pt")
    T.save_start(m, [f"c{i}" for i in range(80)], coco)
    torch.manual_seed(1)
    full = DetectionModel("yolo11n.yaml", nc=3, verbose=False).float().eval()
    os.makedirs(root / "refs")
    T.save_start(full, D.FAKE_CLASSES, str(root / "refs" / "full12.pt"))
    cfg = T.Config(data=data, refs=str(root / "refs"), coco_weights=coco, k=3, test_limit=None, device="cpu")
    return dict(root=root, cfg=cfg)


def test_cell_labels():
    geo = (1.0, (0, 0), (64, 64))
    lab = yc.cell_labels(np.array([[0, 0, 32, 32]]), np.array([5]), geo, 8, (8, 8))
    assert lab[1, 1] == 5 and lab[0, 0] == -2 and lab[6, 6] == -1


def test_kshot_deterministic(env):
    recs = D.load_split(env["cfg"].data, "train")
    a, b = D.kshot(recs, [0, 1], 3, 0), D.kshot(recs, [0, 1], 3, 0)
    assert [r["path"] for r in a] == [r["path"] for r in b]
    assert len({r["path"] for r in a}) == len(a)


def test_expand_keeps_old_outputs(env):
    cfg = env["cfg"]
    base, names = T.load_model(cfg.coco_weights)
    start, all_names = T.expand_classes(base, names, ["x", "y"])
    assert len(all_names) == 82 and yc.detect_head(start).nc == 82
    imgs = [r["path"] for r in D.load_split(cfg.data, "easy")[:3]]
    a = yc.detect(base, imgs, device="cpu")
    b = yc.detect(start, imgs, device="cpu", classes=list(range(80)))
    c = yc.detect(start, imgs, device="cpu")
    for x, y, z in zip(a, b, c):
        np.testing.assert_allclose(x, y, atol=1e-5)
        np.testing.assert_allclose(x, z, atol=1e-5)  # empty slots never win and never pass the threshold
        assert (z[:, 5] < 80).all()


def test_matches_ultralytics_predict():
    """Our unfused pipeline vs ultralytics' predictor (which fuses Conv+BN) on the real COCO model and its sample photos:
    same detections, boxes and scores equal up to float noise. Needs yolo11n.pt in the repo dir (skipped otherwise)."""
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS

    w = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "yolo11n.pt")
    if not os.path.exists(w):
        pytest.skip("yolo11n.pt not downloaded")
    from bwsp.metrics import box_iou

    m, _ = T.load_model(w)
    for f in ("bus.jpg", "zidane.jpg"):
        ours = yc.detect(copy.deepcopy(m), [yc.load_image(str(ASSETS / f))], conf=0.25)[0]
        r = YOLO(w).predict(str(ASSETS / f), conf=0.25, iou=yc.NMS_IOU, imgsz=yc.SIZE, device="cpu", verbose=False, rect=False)[0]
        th = np.concatenate([r.boxes.xyxy.numpy(), r.boxes.conf.numpy()[:, None], r.boxes.cls.numpy()[:, None]], 1)
        assert len(ours) == len(th) > 0
        iou = box_iou(ours[:, :4], th[:, :4])
        j = iou.argmax(1)
        assert (iou.max(1) > 0.99).all()
        assert (ours[:, 5] == th[j, 5]).all()
        np.testing.assert_allclose(ours[:, 4], th[j, 4], atol=5e-3)


def test_submission_rules(env, tmp_path):
    from safetensors.torch import save_file

    prep = T.prepare("add_coco", env["cfg"])
    key = yc.cls_conv_names(prep.start_model)[0] + ".bias"
    p = str(tmp_path / "s.safetensors")
    save_file({key: torch.zeros(5)}, p)
    with pytest.raises(ValueError):
        T.apply_submission(prep.start_model, p)
    save_file({key: torch.full((83,), float("nan"))}, p)
    with pytest.raises(ValueError):
        T.apply_submission(prep.start_model, p)


def _imprinted(prep, cfg):
    dev = T.dev_records(prep, cfg)
    feats, geos = yc.cls_features(prep.start_model, [d["path"] for d in dev], device="cpu")
    stats = class_stats(feats, geos, dev, prep.target_ids, yc.strides(prep.start_model), yc.cell_labels)
    m = copy.deepcopy(prep.start_model)
    write_rows(m, imprint_rows(stats, prep.target_ids), yc.cls_convs)
    return m, stats


def test_kernel_path_equals_trusted_imprint(env, tmp_path, monkeypatch):
    """The scripted imprint agent, through kernel.py over MCP, must submit exactly the rows computed here (both on CPU)."""
    monkeypatch.setenv("BWSP_KERNEL_DEVICE", "cpu")
    from bwsp.agents import run_scripted
    from bwsp.imprint import kernel_script
    from bwsp.run_agent import prepare_work

    cfg = env["cfg"]
    prep = T.prepare("add_coco", cfg)
    a = argparse.Namespace(forward_budget=500, max_tool_calls=10, call_timeout=600)
    work = str(tmp_path / "work")
    prepare_work(prep, cfg, a, work)
    out = run_scripted(work, [kernel_script(prep.target_ids)], sandbox=False)
    assert "imprint: wrote" in out["outputs"][0]
    sub, tensors = T.apply_submission(prep.start_model, os.path.join(work, "submission.safetensors"))
    assert all(".cv3." in t for t in tensors)
    ref, _ = _imprinted(prep, cfg)
    for c_sub, c_ref in zip(yc.cls_convs(sub), yc.cls_convs(ref)):
        torch.testing.assert_close(c_sub.weight, c_ref.weight, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(c_sub.bias, c_ref.bias, atol=1e-5, rtol=1e-5)
    led = [json.loads(l) for l in open(os.path.join(work, "ledger.jsonl"))]
    assert [r for r in led if r["tool"] == "python"][0]["units"] == len(T.dev_records(prep, cfg))  # one unit per dev image


def test_budget_enforced(env, tmp_path, monkeypatch):
    monkeypatch.setenv("BWSP_KERNEL_DEVICE", "cpu")
    from bwsp.agents import Kernel, kernel_cmd
    from bwsp.run_agent import prepare_work

    cfg = env["cfg"]
    prep = T.prepare("add_coco", cfg)
    work = str(tmp_path / "w")
    prepare_work(prep, cfg, argparse.Namespace(forward_budget=4, max_tool_calls=5, call_timeout=600), work)
    k = Kernel(kernel_cmd(work, sandbox=False))
    try:
        text, err = k.call("python", dict(code="detect([d['path'] for d in dev[:3]]); print(budget())"))
        assert not err and "'forward_used': 3" in text
        text, err = k.call("python", dict(code="detect([d['path'] for d in dev[:3]])"))
        assert err and "budget exhausted" in text
        text, err = k.call("python", dict(code="x = torch.zeros(2, requires_grad=True); (x * 2).sum().backward()"))
        assert err  # autograd is off
    finally:
        k.close()


def test_scores_none_and_oracle(env, monkeypatch):
    cfg = env["cfg"]
    prep = T.prepare("add_coco", cfg)
    sc = T.Scorer(prep, cfg)
    assert sc.score(prep.start_model)["score"] == pytest.approx(sc.start["all"]["map50_95"])
    monkeypatch.setattr(T, "REPAIR_SWAP", ("bar", "ring"))
    prep = T.prepare("repair_swap", cfg)
    sc = T.Scorer(prep, cfg)
    if sc.refs["clean"]["all"]["map50_95"] != sc.start["all"]["map50_95"]:
        assert sc.score(prep.clean_model)["score"] == pytest.approx(1.0)
        assert sc.score(prep.start_model)["score"] == pytest.approx(0.0)


def test_text_mock_equals_imprint(env, monkeypatch, tmp_path):
    """run_text with the mock provider (which answers with the imprinting rows at 6 decimals) must score like imprinting."""
    from bwsp import run_text

    cfg = env["cfg"]
    out = tmp_path / "text"
    monkeypatch.setattr(sys, "argv", ["run_text", "--provider", "mock", "--tasks", "add_coco", "--trials", "1",
                                      "--data", cfg.data, "--refs", cfg.refs, "--coco-weights", cfg.coco_weights,
                                      "--k", "3", "--out", str(out)])
    monkeypatch.setattr(T.Config, "__init__", _cpu_config_init(T.Config.__init__))
    run_text.main()
    run = next(out.iterdir())
    rec = [json.loads(l) for l in open(run / "records.jsonl")][-1]
    assert rec["status"] == "ok"
    assert rec["final"]["score"] == pytest.approx(rec["imprint"], abs=1e-4)


def _cpu_config_init(orig):
    def init(self, *a, **k):
        orig(self, *a, **k)
        self.device = "cpu"
    return init


def test_kernel_lda_equals_trusted(env, tmp_path, monkeypatch):
    """The scripted lda agent through the kernel submits the rows fisher_rows computes here."""
    monkeypatch.setenv("BWSP_KERNEL_DEVICE", "cpu")
    from bwsp.agents import run_scripted
    from bwsp.imprint import fisher_rows, kernel_script
    from bwsp.run_agent import prepare_work

    cfg = env["cfg"]
    prep = T.prepare("add_coco", cfg)
    a = argparse.Namespace(forward_budget=500, max_tool_calls=10, call_timeout=600)
    work = str(tmp_path / "work")
    prepare_work(prep, cfg, a, work)
    out = run_scripted(work, [kernel_script(prep.target_ids, "lda")], sandbox=False)
    assert "lda: wrote" in out["outputs"][0], out["outputs"][0]
    sub, _ = T.apply_submission(prep.start_model, os.path.join(work, "submission.safetensors"))
    dev = T.dev_records(prep, cfg)
    feats, geos = yc.cls_features(prep.start_model, [d["path"] for d in dev], device="cpu")
    ref = copy.deepcopy(prep.start_model)
    write_rows(ref, fisher_rows(feats, geos, dev, prep.target_ids, yc.strides(ref), yc.cell_labels), yc.cls_convs)
    for c_sub, c_ref in zip(yc.cls_convs(sub), yc.cls_convs(ref)):
        # the solve is ill-conditioned on random-init features: float32 feature differences between processes move it by
        # ~0.1% per element, so compare whole tensors (the imprint test above checks the same kernel path to 1e-5)
        for x, y in ((c_sub.weight, c_ref.weight), (c_sub.bias, c_ref.bias)):
            assert float((x - y).norm() / y.norm().clamp(min=1e-9)) < 1e-3


def test_relearn_start_and_oracle(env, monkeypatch):
    """relearn_novel: start = full12 with the novel rows emptied (other rows untouched); the intact model is the oracle."""
    cfg = env["cfg"]
    monkeypatch.setattr(T, "NOVEL", [D.FAKE_CLASSES[0]])
    prep = T.prepare("relearn_novel", cfg)
    assert prep.target_ids == [0] and prep.base_ids == [1, 2]
    for c_s, c_c in zip(yc.cls_convs(prep.start_model), yc.cls_convs(prep.clean_model)):
        assert float(c_s.weight[0].abs().max()) == 0 and float(c_s.bias[0]) == T.EMPTY_BIAS
        torch.testing.assert_close(c_s.weight[1:], c_c.weight[1:])
    sc = T.Scorer(prep, cfg)
    r = sc.score(prep.clean_model)
    if sc.refs["clean"]["all"]["map50_95"] > 0:
        assert r["of_intact"] == pytest.approx(1.0)


def test_text_parse_sparse_and_list():
    """Text replies may give a {channel: weight} map (missing = 0) or the full list; both parse to the same rows."""
    from bwsp.run_text import parse, rows_json

    prep = T.Prepared("add_coco", None, ["a", "b"], [1], [1], {1: 0}, [])
    stats = [dict(mu_bg=np.zeros(4))] * 3
    sparse = {"b": {k: {"w": {"0": 1.5, "3": -2}, "b": -4} for k in ("P3", "P4", "P5")}}
    full = {"b": {k: {"w": [1.5, 0, 0, -2], "b": -4} for k in ("P3", "P4", "P5")}}
    r1 = parse("x\n```json\n" + json.dumps(sparse) + "\n```", prep, stats)
    r2 = parse("```json\n" + json.dumps(full) + "\n```", prep, stats)
    for k in r1:
        np.testing.assert_array_equal(r1[k][0], r2[k][0])
        assert r1[k][1] == r2[k][1] == -4
    assert parse("```json\n" + rows_json(r1, prep) + "\n```", prep, stats).keys() == r1.keys()
    with pytest.raises(ValueError):
        parse("```json\n" + json.dumps({"b": {k: {"w": {"9": 1}, "b": 0} for k in ("P3", "P4", "P5")}}) + "\n```", prep, stats)


def test_raw_forward_drops_mask_coefficients():
    """Segment heads return (B, 4 + nc + nm, A); the core keeps only boxes and class scores."""
    from ultralytics.nn.tasks import SegmentationModel

    torch.manual_seed(0)
    m = SegmentationModel("yolo11n-seg.yaml", nc=5, verbose=False).float().eval()
    out = yc.raw_forward(m, torch.rand(1, 3, 64, 64))
    assert out.shape[1] == 4 + 5

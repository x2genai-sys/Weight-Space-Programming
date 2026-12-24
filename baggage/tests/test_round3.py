"""Round 3: ridge baseline, program replay, guide, reference cache, threaded loading, results collection."""
import argparse
import copy
import json
import os
import subprocess
import threading
import time

import numpy as np
import pytest
import torch

pytest.importorskip("ultralytics")

from bwsp import tasks as T  # noqa: E402
from bwsp import yolo_core as yc  # noqa: E402
from bwsp.agents import program_steps, run_replay, run_scripted, sandbox_cmd  # noqa: E402
from bwsp.imprint import kernel_script, ridge_rows, write_rows  # noqa: E402
from bwsp.run_agent import audit, prepare_work  # noqa: E402
from test_pipeline import env  # noqa: E402,F401  (session fixture)

A = argparse.Namespace(forward_budget=2000, max_tool_calls=60, call_timeout=600, guide="none")


@pytest.fixture()
def cpu(monkeypatch):
    monkeypatch.setenv("BWSP_KERNEL_DEVICE", "cpu")


def _work(env, path, **kw):  # noqa: F811
    cfg = T.Config(**{**vars(env["cfg"]), **kw})
    prep = T.prepare("add_coco", cfg)
    return prep, prepare_work(prep, cfg, A, str(path))[0], str(path)


def test_ridge_kernel_equals_trusted(env, tmp_path, cpu):  # noqa: F811
    prep, dev, work = _work(env, tmp_path / "w")
    out = run_scripted(work, [kernel_script(prep.target_ids, "ridge", prep.base_ids)], sandbox=False)
    assert "ridge: wrote 3 scales" in out["outputs"][0]
    sub, tensors = T.apply_submission(prep.start_model, os.path.join(work, "submission.safetensors"))
    assert tensors and all(".cv3." in t for t in tensors)
    m = copy.deepcopy(prep.start_model)
    with torch.no_grad():
        write_rows(m, ridge_rows(m, dev, prep.target_ids, prep.base_ids, yc), yc.cls_convs)
    for a, b, s in zip(yc.cls_convs(sub), yc.cls_convs(m), yc.cls_convs(prep.start_model)):
        torch.testing.assert_close(a.weight, b.weight, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(a.weight[:80], s.weight[:80], atol=0, rtol=0)   # other rows untouched
    led = audit(work)
    assert led["forward_used"] == 8 * len(dev) and led["flags"] == {}


def test_replay_reproduces_and_recomputes(env, tmp_path, cpu):  # noqa: F811
    """Same inputs: the same submission. Other dev images: another submission from the same program."""
    from safetensors.torch import load_file

    prep, _, w0 = _work(env, tmp_path / "w0")
    run_scripted(w0, [kernel_script(prep.target_ids, "imprint")], sandbox=False)
    assert [s[0] for s in program_steps(w0)] == ["python", "submit"]
    subs = [load_file(os.path.join(w0, "submission.safetensors"))]
    for name, seed in (("w1", 0), ("w2", 5)):
        _, _, w = _work(env, tmp_path / name, dev_seed=seed)
        assert run_replay(w, w0, sandbox=False)["new_errors"] == []
        subs.append(load_file(os.path.join(w, "submission.safetensors")))
    k = next(k for k in subs[0] if k.endswith("weight"))
    assert torch.equal(subs[0][k], subs[1][k]) and not torch.equal(subs[0][k], subs[2][k])


def test_replay_needs_a_submission(tmp_path):
    (tmp_path / "ledger.jsonl").write_text(json.dumps(dict(tool="python", code="1", error=False)) + "\n")
    with pytest.raises(ValueError):
        program_steps(str(tmp_path))


@pytest.mark.skipif(subprocess.run(["which", "bwrap"], capture_output=True).returncode != 0, reason="needs bubblewrap")
@pytest.mark.parametrize("flag,survives", [(True, False), (False, True)])
def test_sandbox_survives_its_launching_thread(tmp_path, flag, survives):
    """The Codex failure: with --die-with-parent the sandbox is killed when the thread that started it exits."""
    box = {}

    def start():
        box["p"] = subprocess.Popen(sandbox_cmd(str(tmp_path), ["/usr/bin/cat"], flag), stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE)
        time.sleep(0.7)

    t = threading.Thread(target=start)
    t.start()
    t.join()
    time.sleep(0.5)
    assert (box["p"].poll() is None) == survives
    box["p"].stdin.close()
    assert box["p"].wait(timeout=10) == (0 if survives else -9)      # and it ends by itself when stdin closes


def test_reference_cache_and_score(env, tmp_path):  # noqa: F811
    cfg = T.Config(**{**vars(env["cfg"]), "eval_cache": str(tmp_path / "c")})
    prep = T.prepare("add_coco", cfg)
    a = T.Scorer(prep, cfg)
    files = os.listdir(cfg.eval_cache)
    b = T.Scorer(prep, cfg)
    assert len(files) == 1 and os.listdir(cfg.eval_cache) == files
    assert json.dumps(a.references()) == json.dumps(b.references())
    other = copy.deepcopy(prep.start_model)
    with torch.no_grad():
        yc.cls_convs(other)[0].bias[80:] += 5
    from bwsp.tasks import _fingerprint
    assert _fingerprint(other, prep, a.tests) != _fingerprint(prep.start_model, prep, a.tests)


def test_threaded_loading_keeps_order(env):  # noqa: F811
    from bwsp.data import load_split

    paths = [r["path"] for r in load_split(env["cfg"].data, "train")]
    got = [x for sizes, boxed in yc.boxed_batches(paths, 5) for x in zip(sizes, boxed)]
    assert len(got) == len(paths)
    for p, (hw, (arr, r, pad)) in zip(paths, got):
        im = yc.load_image(p)
        want = yc.letterbox(im)
        assert hw == im.shape[:2] and (r, pad) == want[1:]
        np.testing.assert_array_equal(arr, want[0])


def test_guide_levels(env):  # noqa: F811
    from bwsp.guide import guide_text

    assert guide_text("none", None) == ""
    assert "def ridge_rows" not in guide_text("notes", None) and "def ridge_rows" in guide_text("program", None)


def test_collect_excludes_void_and_keeps_text(tmp_path, monkeypatch):
    from bwsp import collect

    def rec(run, trial, score, **kw):
        d = tmp_path / "results" / "agent" / run
        os.makedirs(d / f"add_novel_t{trial}", exist_ok=True)
        r = dict(task="add_novel", trial=trial, agent="codex", model=None, prompt_version=2, score=score, note=None, ledger={},
                 session={}, config=dict(dev_seed=0, k=10, refs="refs", test_limit=None), **kw)
        with open(d / "records.jsonl", "a") as fh:
            fh.write(json.dumps(r) + "\n")

    rec("a", 0, 0.4)
    rec("a", 1, 0.0, infra_failure="x")
    rec("a", 2, 0.0)
    (tmp_path / "results/agent/a/add_novel_t2/codex_events.jsonl").write_text("... Transport closed ...")
    out = tmp_path / "results.md"
    out.write_text(f"my notes\n{collect.BEGIN}\nold\n{collect.END}\nmore notes\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["collect"])
    collect.main()
    text = out.read_text()
    assert "| 1 (2) | 0.4000 |" in text and "old" not in text
    assert text.startswith("my notes\n") and text.endswith("more notes\n")

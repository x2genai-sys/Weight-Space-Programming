"""Phase 1, text-only form: the LLM writes the classification rows of the added classes as numbers in its reply (no tools).

  python -m bwsp.run_text --provider mock      --tasks add_novel        # mock answers with the imprinting rows (plumbing)
  python -m bwsp.run_text --provider claude-cli --model sonnet --tasks add_novel --rounds 1 --trials 3
  python -m bwsp.run_text --provider codex     --tasks add_novel
  python -m bwsp.run_text --provider openai    --base-url http://127.0.0.1:8000/v1 --tasks add_novel

What the LLM sees (and nothing else about the data): for each scale, the mean and sd of every input channel of the class conv
over background cells, and for each added class its mean over the class's box cells, measured on the dev images with the
start model (cell rules: yolo_core.cell_labels). It writes, per class and scale, C weights and a bias. Rows are written into
a copy of the start model and scored by the same Scorer as the agent form.
Same information, no LLM: the imprinting baseline (bwsp/imprint.py) computed from exactly these statistics is reported next to
every run, along with the untouched start and the gradient reference (gradlinear, uses gradients).
--rounds k: after each attempt the dev-image mAP per class is shown and the model revises (best attempt chosen on dev).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

from . import tasks as T
from . import yolo_core as yc
from .imprint import class_stats, imprint_rows, write_rows
from .llm import add_llm_args, make_llm, strip_think
from .metrics import map_coco

PROMPT_VERSION = 2   # 2: per-channel table, sparse {"channel": weight} rows (v1 replies miscounted 80-number lists)
SCALES = ("P3", "P4", "P5")


def stats_text(stats, prep):
    """One table per scale, one line per input channel (explicit index, so no counting is needed)."""
    parts = []
    for s, st in enumerate(stats):
        C = len(st["mu_bg"])
        counts = ", ".join(f"{prep.names[c]} {st['pos'][c][1]}" for c in prep.target_ids)
        parts.append(f"## Scale {SCALES[s]} (stride {[8, 16, 32][s]}), channels 0-{C - 1}; cells: background {st['n_bg']}, "
                     f"{counts}")
        parts.append("ch | bg_mean bg_sd | " + " ".join(f"{prep.names[c]}_mean" for c in prep.target_ids))
        for j in range(C):
            cls = " ".join(f"{st['pos'][c][0][j]:.2f}" if st["pos"][c][0] is not None else "na" for c in prep.target_ids)
            parts.append(f"{j} | {st['mu_bg'][j]:.2f} {st['sd_bg'][j]:.2f} | {cls}")
    return "\n".join(parts)


def base_prompt(prep, stats, n_dev):
    C = [len(st["mu_bg"]) for st in stats]
    skeleton = "{" + ", ".join(f'"{prep.names[c]}": {{"P3": {{"w": {{"<channel>": number, ...}}, "b": number}}, "P4": {{...}}, '
                               f'"P5": {{...}}}}' for c in prep.target_ids[:1]) + ", ...}"
    return (
        "You are writing part of an object detector's weights BY HAND. No training, no tools: decide the numbers and write them.\n\n"
        f"TASK: {T.TASK_TEXT[prep.task]}\n\n"
        "The detector is a YOLO model. At each of 3 scales (P3, P4, P5; strides 8, 16, 32 pixels on a 640x640 letterboxed "
        "image) every grid cell has a feature vector x (the input of the last 1x1 classification conv). The score of class k at "
        "that cell is sigmoid(w_k . x + b_k). Boxes come from a separate class-agnostic branch, so you only decide WHERE each "
        "class fires. At evaluation each cell takes its highest-scoring class, cells with score >= 0.001 become detections, "
        "and overlapping detections of the same class are suppressed (NMS, IoU 0.7). The score is mAP50-95 (COCO definition), "
        "so what matters is that cells on an object of class k score higher for k than background cells and cells on other "
        "objects do.\n\n"
        f"Classes to write: {', '.join(prep.names[c] for c in prep.target_ids)}."
        + (f" The model already detects: {', '.join(prep.names[c] for c in prep.base_ids)}; their rows stay as they are, so "
           "your rows must also stay below theirs on their objects." if prep.base_ids else "") + "\n\n"
        f"MEASUREMENTS on {n_dev} example X-ray images (per input channel, in channel order; a class's cells are the cells "
        "near the centre of its boxes; background cells are outside every box):\n\n"
        f"{stats_text(stats, prep)}\n\n"
        "Reply with a summary of at most two sentences, then exactly ONE ```json block of the form\n"
        f"{skeleton}\n"
        "with every class and every scale written out (no ellipses, no code). \"w\" maps channel indices (as in the tables: "
        f"P3 0-{C[0] - 1}, P4 0-{C[1] - 1}, P5 0-{C[2] - 1}) to weights; channels you leave out get weight 0, so you may "
        "write only the channels you use. Use at most 3 decimals."
    )


def parse(text, prep, stats):
    from .serialize import extract_json

    obj = extract_json(strip_think(text))
    rows = {}
    lower = {k.lower(): v for k, v in obj.items()}
    for c in prep.target_ids:
        entry = lower.get(prep.names[c].lower())
        if entry is None:
            raise ValueError(f"class '{prep.names[c]}' missing")
        for s, key in enumerate(SCALES):
            e = entry.get(key) or entry.get(key.lower())
            if e is None:
                raise ValueError(f"{prep.names[c]}: scale {key} missing")
            w, b, C = e["w"], float(e["b"]), len(stats[s]["mu_bg"])
            if isinstance(w, dict):           # sparse {"channel": weight}; missing channels are 0
                full = np.zeros(C)
                for j, v in w.items():
                    j = int(j)
                    if not 0 <= j < C:
                        raise ValueError(f"{prep.names[c]} {key}: channel {j} out of range 0-{C - 1}")
                    full[j] = float(v)
                w = full
            else:
                w = np.asarray(w, float)
            if w.shape != (C,) or not np.isfinite(w).all() or not np.isfinite(b):
                raise ValueError(f"{prep.names[c]} {key}: need a {{channel: weight}} map over 0-{C - 1} (or {C} numbers), "
                                 f"got shape {w.shape}")
            rows[(s, c)] = (w, b)
    return rows


def rows_json(rows, prep, nd=3):
    out = {}
    for (s, c), (w, b) in sorted(rows.items()):
        w = np.round(np.asarray(w, float), nd)
        out.setdefault(prep.names[c], {})[SCALES[s]] = dict(w={str(j): float(v) for j, v in enumerate(w) if v != 0},
                                                            b=round(float(b), nd))
    return json.dumps(out, separators=(",", ":"))


def dev_eval(model, prep, dev, device):
    preds = yc.detect(model.to(device), [d["path"] for d in dev], device=device, classes=prep.eval_ids)
    res = map_coco(preds, [(d["boxes"], d["cls"]) for d in dev], prep.target_ids)
    per = {prep.names[c]: round(v["ap50_95"], 3) for c, v in res["per_class"].items()}
    return res["map50_95"], f"dev mAP50-95 {res['map50_95']:.3f}, mAP50 {res['map50']:.3f}; per class AP50-95 {per}"


def feedback(history):
    if not history:
        return ""
    best = max(range(len(history)), key=lambda i: history[i]["dev"])
    parts = ["\n\nPREVIOUS ATTEMPTS (evaluated by running the detector on the example images):"]
    for i, h in enumerate(history):
        parts.append(f"--- attempt {i + 1}{' [best so far]' if i == best else ''}: "
                     + (f"ERROR: {h['error']}" if h["error"] else h["detail"]))
    if history[best]["json"]:
        parts.append(f"Rows of the best attempt:\n```json\n{history[best]['json']}\n```")
    parts.append("Write a complete improved set (same format: a summary of at most two sentences, then ONE json block).")
    return "\n".join(parts)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_llm_args(ap)
    ap.add_argument("--tasks", nargs="+", default=["add_novel"], choices=[t for t, v in T.TASKS.items() if v["family"] == "add"])
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--first-trial", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--data", default="data/pidray")
    ap.add_argument("--refs", default="refs")
    ap.add_argument("--coco-weights", default="yolo11n.pt")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--dev-seed", type=int, default=0)
    ap.add_argument("--test-limit", type=int, default=None)
    ap.add_argument("--out", default="results/text")
    a = ap.parse_args()
    cfg = T.Config(data=a.data, refs=a.refs, coco_weights=a.coco_weights, k=a.k, dev_seed=a.dev_seed, test_limit=a.test_limit)

    run_dir = None
    for task in a.tasks:
        prep = T.prepare(task, cfg)
        dev = T.dev_records(prep, cfg)
        feats, geos = yc.cls_features(prep.start_model.to(cfg.device), [d["path"] for d in dev], device=cfg.device)
        stats = class_stats(feats, geos, dev, prep.target_ids, yc.strides(prep.start_model), yc.cell_labels)
        base = base_prompt(prep, stats, len(dev))
        mock = (lambda _p, r=imprint_rows(stats, prep.target_ids): "Imprinted rows.\n```json\n" + rows_json(r, prep, 6) + "\n```")
        llm = make_llm(a, mock_fn=mock)
        if run_dir is None:
            run_dir = os.path.abspath(os.path.join(a.out, f"{llm.label}_{int(time.time())}"))
            os.makedirs(run_dir, exist_ok=True)
            print(f"run dir: {run_dir}")
        scorer = T.Scorer(prep, cfg)

        def model_with(rows):
            m = copy.deepcopy(prep.start_model)
            write_rows(m, rows, yc.cls_convs)
            return m

        imp = scorer.score(model_with(imprint_rows(stats, prep.target_ids)))
        print(f"\n## {task}: prompt ~{len(base) // 4} tokens; {len(dev)} dev images\n"
              f"   start (untouched) {scorer.start['all']['map50_95']:.4f} | imprint (same statistics, no LLM) {imp['score']:.4f}")
        finals = []
        for t in range(a.first_trial, a.first_trial + a.trials):
            history, best = [], None
            for r in range(1, a.rounds + 1):
                prompt = base + feedback(history)
                text = llm.complete(prompt, temperature=a.temperature, sample_idx=t * 100 + r)
                try:
                    rows, err = parse(text, prep, stats), None
                except Exception as e:  # noqa: BLE001
                    rows, err = None, str(e)
                if rows is None:
                    history.append(dict(dev=-1.0, detail="invalid", error=err, json=None))
                else:
                    d, detail = dev_eval(model_with(rows), prep, dev, cfg.device)
                    history.append(dict(dev=d, detail=detail, error=None, json=rows_json(rows, prep), rows=rows))
                    if best is None or d > best["dev"]:
                        best = history[-1]
                rec = dict(phase=1, form="text", prompt_version=PROMPT_VERSION, task=task, trial=t, round=r,
                           provider=a.provider, model=llm.model, status="invalid" if err else "ok", error=err,
                           dev=history[-1]["dev"], prompt=prompt, response=text, provenance=llm.last_meta)
                if r == a.rounds:
                    sc = scorer.score(model_with(best["rows"])) if best else dict(score=scorer.start["all"]["map50_95"],
                                                                                   note="no valid attempt: start scored")
                    rec.update(final=sc, imprint=imp["score"], references=scorer.references())
                    finals.append(sc["score"])
                with open(os.path.join(run_dir, "records.jsonl"), "a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
                print(f"  trial {t} round {r}: " + (f"ERROR {err}" if err else history[-1]["detail"])
                      + (f"  -> TEST score {finals[-1]:.4f}" if r == a.rounds else ""))
        print(f"## {task}: test mAP50-95 of added classes, mean over {len(finals)} trials {np.mean(finals):.4f} "
              f"(per trial {[round(f, 4) for f in finals]}) | imprint {imp['score']:.4f} | start "
              f"{scorer.start['all']['map50_95']:.4f}   LLM calls {llm.calls}, cache hits {llm.cache_hits}"
              + (f", notional cost ${llm.notional_cost:.2f}" if llm.notional_cost else ""))


if __name__ == "__main__":
    main()

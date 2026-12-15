"""Rebuild paper/tables.md and paper/figures/ from results/ and logs/. Makes no LLM calls; safe while runs are going.

  cd wsp_stage_a && python -m paper.make_report
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, "figures")
MODELS = ["sonnet", "opus"]
COLOR = {"sonnet": "#257de0", "opus": "#f47230"}
MARK = {"sonnet": "o", "opus": "s"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LENET = {"lenet_mnist": "MNIST", "lenet_fashion": "Fashion-MNIST", "lenet_kmnist": "KMNIST"}
TEXT = {"text_agnews": "AG News", "text_sst2": "SST-2", "text_dbpedia": "DBpedia-14"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight", "pdf.fonttype": 42})


def read(path):
    p = os.path.join(ROOT, path)
    return open(p).read() if os.path.exists(p) else ""


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


# ----------------------------------------------------------------- loading
def a1_log(name):
    """(correct, total, low, high) from one A1 log, or None."""
    m = re.search(r"^accuracy [\d.]+ \((\d+)/(\d+), 95% CI ([\d.]+)-([\d.]+)\)", read(f"logs/{name}.txt"), re.M)
    return (int(m[1]), int(m[2]), float(m[3]), float(m[4])) if m else None


def a2_records(folder):
    """{(model, task, trial, round): record}; later run folders win (cached replies repeat across folders)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", folder, "*", "records.jsonl")),
                    key=lambda p: p.rsplit("_", 1)[-1]):
        model = os.path.basename(os.path.dirname(f)).split("_")[1]
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line still being written
            out[(model, r["task"], r["trial"], r["round"])] = r
    return out


def curves(recs, model, task):
    """Per trial, the records picked as best after round 1, 2, ... (best by feedback score). Stops at a gap or a block."""
    trials = []
    for t in sorted({k[2] for k in recs if k[:2] == (model, task)}):
        picked, best, k = [], None, 1
        while (model, task, t, k) in recs and recs[(model, task, t, k)]["status"] != "blocked":
            r = recs[(model, task, t, k)]
            if r["status"] == "ok" and (best is None or r["score"] > best["score"]):
                best = r
            picked.append(best)
            k += 1
        if picked:
            trials.append(picked)
    return trials


def at_round(trials, k, field="test_score"):
    """Values at round k (1-based) over the trials that got that far; an attempt with no valid reply scores 0."""
    return [(t[k - 1][field] if t[k - 1] else 0.0) for t in trials if len(t) >= k]


def lenet_references():
    ref = {}
    for f in glob.glob(os.path.join(ROOT, "results", "a2_lenet", "*", "summary.json")):
        for task, s in json.load(open(f))["tasks"].items():
            ref[task] = (s["random_baseline_mean"], s["random_baseline_max"], s["trained_reference"])
    return ref


def tweak_control():
    out = {}
    for m in re.finditer(r"^(\w+) (lenet_\w+): round1 .*?random tweaks (.*)$", read("logs/a2lenet_control_tweaks.txt"), re.M):
        out[(m[1], m[2])] = max(float(v) for v in re.findall(r": ([\d.]+)", m[3]))
    return out


def text_baselines():
    out = {}
    pat = (r"^(text_\w+)\s+test n=(\d+)\s+label words ([\d.]+)\s+trained linear head ([\d.]+)\s+random lists mean ([\d.]+) "
           r"max ([\d.]+)\s+label words as keywords ([\d.]+)")
    for m in re.finditer(pat, read("logs/a2text_baselines.txt"), re.M):
        out[m[1]] = dict(n=int(m[2]), label=float(m[3]), head=float(m[4]), rnd=float(m[5]), rnd_max=float(m[6]))
    path = os.path.join(HERE, "data", "neighbors.json")
    if os.path.exists(path):
        for task, v in json.load(open(path)).items():
            out.setdefault(task, {})["neigh"] = v["test"]
    return out


# ----------------------------------------------------------------- sections
def pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, text, edge=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, 9, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=edge, lw=1.2))
        ax.text(x + w / 2, y + 4.5, text, ha="center", va="center", fontsize=8)

    def arrow(a, b, style="-", rad=0.0):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=MUTED, ls=style, lw=1,
                                                        connectionstyle=f"arc3,rad={rad}"))

    ax.text(0, 42, "A1 Read", weight="bold")
    for x, t in [(0, "trained network\n(MLP or CNN)"), (27, "weights printed\nas text"), (78, "task / dataset name\nvs. truth")]:
        box(x, 30, 21, t)
    box(54, 30, 18, "LLM\n(no tools)", COLOR["sonnet"])
    for a, b in [(21.5, 26.5), (48.5, 53.5), (72.5, 77.5)]:
        arrow((a, 34.5), (b, 34.5))
    ax.text(37.5, 27.5, "control: shuffle each tensor", ha="center", fontsize=7, color=MUTED)

    ax.text(0, 21, "A2 Write", weight="bold")
    box(0, 8, 21, "task specification")
    box(27, 8, 18, "LLM\n(no tools)", COLOR["sonnet"])
    box(50.5, 8, 22, "all weights, or\noutput layer (T5)")
    box(78, 8, 21, "run network\non held-out data")
    for a, b in [(21.5, 26.5), (45.5, 50.5), (72.5, 77.5)]:
        arrow((a, 12.5), (b, 12.5))
    arrow((88, 7.5), (36, 7.5), "--", -0.12)
    ax.text(62, 0.2, "optional feedback rounds (score on separate feedback data)", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig1_pipeline")


def a1_2d_section():
    conds = [("real weights", "a1_{}"), ("shuffled (control)", "a1_{}_shuffled"), ("no candidate list", "a1_{}_hidden")]
    rows, fig = [], plt.figure(figsize=(5.4, 3))
    ax = fig.add_subplot()
    for j, m in enumerate(MODELS):
        for i, (label, pat) in enumerate(conds):
            r = a1_log(pat.format(m))
            if not r:
                continue
            k, n, lo, hi = r
            x = i + (j - 0.5) * 0.36
            ax.bar(x, k / n, 0.34, color=COLOR[m], label=m if i == 0 else None)
            ax.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], color=INK, lw=0.9, capsize=2)
            ax.text(x, hi + 0.02, f"{k / n:.2f}", ha="center", fontsize=7.5)
            rows.append([m, label, f"{k}/{n}", f"{k / n:.3f}", f"{lo:.2f}-{hi:.2f}"])
    ax.axhline(0.25, color=MUTED, ls=":", lw=1)
    ax.text(2.5, 0.26, "chance", color=MUTED, fontsize=7, ha="right", va="bottom")
    ax.set_xticks(range(3), [c[0] for c in conds])
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy (95% Wilson CI)")
    ax.legend(ncol=2, loc="upper right")
    save(fig, "fig2_read_2d")
    return "## A1 read: 2D networks (chance 0.25)\n\n" + table(["model", "condition", "correct", "accuracy", "95% CI"], rows)


def a1_lenet_section():
    spec = [  # label, model, real log, shuffled log, chance
        ("3 epochs, full", "sonnet", "a1_lenet_sonnet_n15", "a1_lenet_sonnet_n15_shuffled", 1 / 3),
        ("3 epochs, full", "opus", "a1_lenet_opus_n15", "a1_lenet_opus_n15_shuffled", 1 / 3),
        ("10 epochs, scaled view", "sonnet", "a1_lenet_e10_sonnet_scaled", "a1_lenet_e10_sonnet_scaled_shuffled", 1 / 3),
        ("10 epochs, scaled view", "opus", "a1_lenet_e10_opus_scaled", "a1_lenet_e10_opus_scaled_shuffled", 1 / 3),
        ("10 epochs, scaled, repeat", "opus", "a1_lenet_e10_opus_scaled_rep2", "a1_lenet_e10_opus_scaled_shuffled_rep2", 1 / 3),
        ("10 epochs, no list", "opus", "a1_lenet_e10_opus_hidden", "a1_lenet_e10_opus_hidden_shuffled", 1 / 3),
        ("binary MNIST/Fashion", "opus", "a1_lenet_e10_opus_bin_mnist_fashion", "a1_lenet_e10_opus_bin_mnist_fashion_shuffled", 0.5),
        ("binary MNIST/KMNIST", "opus", "a1_lenet_e10_opus_bin_mnist_kmnist", "a1_lenet_e10_opus_bin_mnist_kmnist_shuffled", 0.5),
    ]
    rows = []
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for y, (label, m, real, shuf, chance) in enumerate(spec):
        a, b = a1_log(real), a1_log(shuf)
        if not (a and b):
            continue
        for r, dy, face in [(a, -0.16, COLOR[m]), (b, 0.16, "white")]:
            k, n, lo, hi = r
            ax.plot([lo, hi], [y + dy] * 2, color=COLOR[m], lw=1.2)
            ax.plot(k / n, y + dy, MARK[m], ms=6, mfc=face, mec=COLOR[m], mew=1.4)
        ax.plot([chance] * 2, [y - 0.38, y + 0.38], color=MUTED, ls=":", lw=1)
        rows.append([label, m, f"{a[0]}/{a[1]}", f"{b[0]}/{b[1]}", f"{chance:.2f}"])
    ax.set_yticks(range(len(spec)), [f"{s[0]} ({s[1]})" for s in spec])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("accuracy (95% CI); filled = real weights, open = shuffled, dotted = chance")
    save(fig, "fig3_read_lenet")
    return ("## A1 read: LeNet dataset naming\n\n" + table(["condition", "model", "real", "shuffled", "chance"], rows)
            + "\n\nA no-LLM nearest-centroid classifier on 8 weight statistics scores 9/15.")


def a1_confusion_section():
    """Confusion matrices of the six 2D reading runs, parsed from the A1 logs. Also writes fig6."""
    classes = ["xor", "circle", "spiral", "sine"]
    cols = classes + ["unparsed"]
    runs = [(m, c, f"a1_{m}{suf}") for m in MODELS for c, suf in [("real weights", ""), ("shuffled", "_shuffled"), ("no list", "_hidden")]]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0))
    out = []
    for ax, (m, cond, name) in zip(axes.ravel(), runs):
        txt = read(f"logs/{name}.txt")
        mat = np.zeros((4, 5), dtype=int)
        for i, c in enumerate(classes):
            row = re.search(rf"^{c}\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", txt, re.M)
            if row:
                mat[i] = [int(v) for v in row.groups()]
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=10)
        for i in range(4):
            for j in range(5):
                ax.text(j, i, mat[i, j], ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 5 else INK)
        ax.set_xticks(range(5), cols, rotation=40, ha="right", fontsize=7)
        ax.set_yticks(range(4), classes if ax in axes[:, 0] else [""] * 4, fontsize=7)
        ax.set_title(f"{m}, {cond}", fontsize=8)
        out.append(f"{m}, {cond} (rows = truth, columns = answer)\n\n"
                   + table([""] + cols, [[classes[i]] + [int(v) for v in mat[i]] for i in range(4)]))
    fig.tight_layout()
    save(fig, "fig6_confusion_2d")
    return "## A1 read: 2D confusion matrices\n\n" + "\n\n".join(out)


def a2_lenet_section():
    recs, ref, tweak = a2_records("a2_lenet"), lenet_references(), tweak_control()
    resample = a2_records("a2_lenet_resample")
    rows, extra = [], []
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    for ax, (task, title) in zip(axes, LENET.items()):
        for j, m in enumerate(MODELS):
            tr = curves(recs, m, task)
            if not tr:
                continue
            depth = max(len(t) for t in tr)
            xs = np.arange(1, depth + 1)
            means = [np.mean(at_round(tr, k)) for k in xs]
            ax.plot(xs, means, color=COLOR[m], marker=MARK[m], ms=5, lw=2, label=m)
            for k in xs:
                ax.plot([k + (j - 0.5) * 0.16] * len(at_round(tr, k)), at_round(tr, k), ".", color=COLOR[m], alpha=0.45, ms=4)
            if (m, task) in tweak:
                ax.plot(4, tweak[(m, task)], "x", color=COLOR[m], ms=7, mew=1.8)
            rows.append([title, m, " → ".join(f"{v:.3f}" for v in means), "/".join(str(len(at_round(tr, k))) for k in xs),
                         f"{tweak[(m, task)]:.3f}" if (m, task) in tweak else "-"])
        if task in ref:
            for v, name, ls in [(ref[task][2], "gradient-trained", "--"), (ref[task][1], "best of 20 random", ":")]:
                ax.axhline(v, color=MUTED, ls=ls, lw=1)
                ax.text(1, v - 0.045 if ls == ":" else v + 0.015, name, color=MUTED, fontsize=6.5)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("round")
        for m in MODELS:  # best of 4 independent samples, once that control has been run
            groups = [[resample.get((m, task, i, 1)) for i in (t, 3 + 3 * t, 4 + 3 * t, 5 + 3 * t)] for t in range(3)]
            if all(r for g in groups for r in g):  # an invalid reply counts as a failed attempt (score 0), as in at_round
                # never pick by test score: choose by feedback score, report test score
                best = [max(g, key=lambda r: r["score"] if r["status"] == "ok" else -1) for g in groups]
                best = [r["test_score"] if r["status"] == "ok" else 0.0 for r in best]
                ts = lambda ids: [resample[(m, task, i, 1)]["test_score"] if resample[(m, task, i, 1)]["status"] == "ok"
                                  else 0.0 for i in ids]
                old, new = ts(range(3)), ts(range(3, 12))
                fb4 = [t[3]["test_score"] for t in curves(recs, m, task) if len(t) >= 4]
                extra.append([title, m, f"{np.mean(best):.3f}", f"{np.mean(fb4):.3f}" if fb4 else "-",
                              f"{np.mean(old):.3f} (n=3)", f"{np.mean(new):.3f} (n=9, {sum(resample[(m, task, i, 1)]['status'] != 'ok' for i in range(3, 12))} invalid)"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("test accuracy of best attempt")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, marker="x", ls="none"))
    fig.legend(handles, labels + ["random weight noise, same budget"], ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig4_write_lenet")
    out = ("## A2 write: all 2,202 CNN weights (chance 0.10)\n\n"
           + table(["dataset", "model", "best-so-far by round", "trials per round", "noise control after 4"], rows))
    out += "\n\n" + ("### Best of 4 independent zero-shot samples\n\n"
                     + "Picked by feedback accuracy, reported on test; an invalid reply scores 0. Trials 0-2 come from the "
                       "first zero-shot session (2026-12-04, CLI 2.1.336), trials 3-11 from a later one (2026-12-15, CLI 2.1.337); "
                       "the prompt and the model id are identical.\n\n"
                     + table(["dataset", "model", "best of 4 independent", "best after 4 feedback rounds",
                              "zero-shot mean, first session", "zero-shot mean, later session"], extra)
                     if extra else "Control still to run: best of 4 independent zero-shot samples (`commands.md`).")
    return out


def a2_text_section():
    recs, base = a2_records("a2_text"), text_baselines()
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
    for ax, (task, title) in zip(axes, TEXT.items()):
        b = base.get(task, {})
        items = [("label words", [b["label"]] if "label" in b else [], MUTED, "D"),
                 ("T5 neighbours", [b["neigh"]] if "neigh" in b else [], MUTED, "^")]
        for m in MODELS:
            tr = curves(recs, m, task)
            depth = max((len(t) for t in tr), default=0)
            first = at_round(tr, 1) if tr else []
            full = [t for t in tr if len(t) >= 4]
            last = at_round(full, 4)
            items += [(f"{m} round 1", first, COLOR[m], MARK[m]), (f"{m} 4 rounds", last, COLOR[m], MARK[m])]
            if tr:
                kw = at_round(full, 4, "keyword_test_score") if full else at_round(tr, 1, "keyword_test_score")
                rows.append([title, m, f"{np.mean(first):.3f} (n={len(first)})",
                             f"{np.mean(last):.3f} (n={len(last)})" if last else f"running (round {depth})",
                             f"{np.mean(first) - b['label']:+.3f}" if "label" in b else "-",
                             f"{np.mean(last) - b['label']:+.3f}" if last and "label" in b else "-",
                             f"{np.mean(kw):.3f}"])
        items.append(("trained head", [b["head"]] if "head" in b else [], INK, "*"))
        shown = [v for _, vals, _, _ in items for v in vals]
        for y, (name, vals, color, mark) in enumerate(items):
            if vals:
                ax.plot(vals, [y] * len(vals), ".", color=color, alpha=0.45, ms=5)
                ax.plot(np.mean(vals), y, mark, color=color, ms=6)
                partial = f" (n={len(vals)})" if name.startswith(tuple(MODELS)) and len(vals) < 3 else ""
                ax.annotate(f"{np.mean(vals):.3f}{partial}", (np.mean(vals), y), xytext=(0, 5), textcoords="offset points",
                            ha="center", fontsize=6.5)
            else:
                ax.text(0.5, y, "pending", transform=ax.get_yaxis_transform(), ha="center", va="center", color=MUTED, fontsize=6.5)
        ax.set_yticks(range(len(items)), [i[0] for i in items] if ax is axes[0] else [""] * len(items))
        ax.set_ylim(len(items) - 0.5, -0.7)
        if shown:
            ax.set_xlim(min(shown) - 0.03, max(shown) + 0.03)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("test accuracy (zoomed)")
    save(fig, "fig5_write_t5")
    ref = table(["dataset", "test n", "random lists (mean / max)", "label words", "T5 neighbours", "trained linear head"],
                [[TEXT[t], b.get("n"), f"{b.get('rnd', 0):.3f} / {b.get('rnd_max', 0):.3f}", b.get("label"),
                  f"{b['neigh']:.3f}" if "neigh" in b else "-", b.get("head")] for t, b in base.items() if t in TEXT])
    res = table(["dataset", "model", "round 1", "best after 4", "gain r1 vs label words", "gain r4 vs label words",
                 "same words, no T5"], rows)
    out = "## A2 write: output layer on flan-t5-small\n\n### References (no LLM programmer)\n\n" + ref + "\n\n### Claude\n\n" + res
    path = os.path.join(ROOT, "logs", "a2text_search_control.txt")
    if os.path.exists(path):  # python -m wsp.control_text_search: hill-climbing from label words, no LLM
        srows = []
        for line in open(path):
            m = re.match(r"(text_\w+)\s+label words ([0-9.]+) \| (.*)", line)
            if m:
                cells = re.findall(r"(\d+) evals: ([0-9.]+) \(([0-9.]+)\)", m[3])
                srows.append([TEXT.get(m[1], m[1]), m[2]] + [f"{v} ({sd})" for _, v, sd in cells])
                hdr = [f"{b} evals" for b, _, _ in cells]
        if srows:
            out += ("\n\n### Non-LLM search on the same word lists (test accuracy, mean (sd) of 5 seeds)\n\n"
                    "Start from label words; one random edit per evaluation, kept if feedback accuracy does not drop. "
                    "Claude's 4 rounds = 4 evaluations.\n\n" + table(["dataset", "label words"] + hdr, srows))
    return out


def main():
    os.makedirs(FIG, exist_ok=True)
    pipeline_figure()
    parts = [a1_2d_section(), a1_confusion_section(), a1_lenet_section(), a2_lenet_section(), a2_text_section()]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(os.path.join(HERE, "tables.md"), "w") as fh:
        fh.write(f"# Result tables\n\nGenerated {stamp} by `python -m paper.make_report`. Do not edit by hand.\n\n"
                 + "\n\n".join(parts) + "\n")
    print(f"wrote {HERE}/tables.md and {len(glob.glob(os.path.join(FIG, '*.png')))} figures in {FIG}")


if __name__ == "__main__":
    main()

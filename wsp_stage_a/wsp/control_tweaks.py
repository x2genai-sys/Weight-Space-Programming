"""Control for the LeNet feedback gain: start from the same round-1 net, replace each of Claude's 3 revisions with a random
perturbation of the best net so far, keep the best on the same 2,000 feedback images. Same number of evaluations. No LLM.

  python -m wsp.control_tweaks | tee logs/a2lenet_control_tweaks.txt
"""
import glob, json
import numpy as np

from . import write_lenet as L

recs = {}
for f in glob.glob("results/a2_lenet/*/records.jsonl"):
    model = f.split("/")[2].split("_")[1]
    for line in open(f):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # line still being written
        recs[(model, r["task"], r["trial"], r["round"])] = r

SEEDS, SCALES = 20, (0.1, 0.3, 1.0)
for model in ("sonnet", "opus"):
    for task in L.LENET_TASKS:
        trials = [t for t in range(3) if all((model, task, t, k) in recs for k in (1, 2, 3, 4))]
        if len(trials) < 3:
            print(f"{model} {task}: only {len(trials)} of 3 trials complete, skipped")
            continue
        start, claude = [], []
        out = {s: [] for s in SCALES}
        for t in trials:
            rs = [recs[(model, task, t, k)] for k in (1, 2, 3, 4)]
            ok = [r for r in rs if r["status"] == "ok"]
            claude.append(max(ok, key=lambda r: r["score"])["test_score"])
            start.append(rs[0]["test_score"])
            state0 = L.parse(rs[0]["response"])[0]
            Xf, yf = L._data(L.LENET_TASKS[task])["feedback"]
            fb = lambda st: float((L.predict(st, Xf) == yf).float().mean())
            for scale in SCALES:
                finals = []
                for seed in range(SEEDS):
                    rng = np.random.default_rng(1000 * t + seed)
                    best, best_fb = state0, fb(state0)
                    for _ in range(3):
                        cand = {k: v + rng.normal(0, scale * (v.std() + 1e-8), v.shape) for k, v in best.items()}
                        a = fb(cand)
                        if a > best_fb:
                            best, best_fb = cand, a
                    finals.append(L.accuracy(task, best, "test"))
                out[scale].append(np.mean(finals))
        print(f"{model} {task}: round1 {np.mean(start):.3f} | claude after 4 rounds {np.mean(claude):.3f} | random tweaks "
              + "  ".join(f"sd x{s}: {np.mean(v):.3f}" for s, v in out.items()), flush=True)

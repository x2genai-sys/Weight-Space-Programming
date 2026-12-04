# Commands: Stage A results with Claude (claude-cli)

Run everything from `wsp_stage_a/`. Each step prints a summary and writes `records.jsonl` + `summary.json` under `--out`.
Responses are cached in `.wsp_cache`, so re-running a finished command is free and instant. Each command also
saves its console output to `logs/` with `tee`.

```bash
cd ~/WSProgramming/wsp_stage_a
mkdir -p logs
```

## 0. One-time setup and checks

```bash
pip install -r requirements.txt                 # gymnasium is needed for CartPole (A2) and the tests
sudo systemctl disable --now systemd-timesyncd  # optional: stops WSL2 wall-clock jumps (harness copes either way)
python -m unittest discover -s tests            # expect: OK
python -m wsp.check_claude --model sonnet       # want: READY, then tools probe = NONE
python -m wsp.check_claude --model opus
```

After the check, confirm on claude.ai (Settings → Usage) that the calls landed on your subscription and not on API billing.

The nets are already trained: `nets/2d` has 40 nets (10 each of xor / circle / spiral / sine). Only regenerate them if you
want a fresh set: `python -m wsp.make_nets --suite 2d --n 10 --out nets`.

## 1. A1 READ: main result (40 nets, candidate list shown, chance = 25%)

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets --out results/a1_claude 2>&1 | tee logs/a1_sonnet.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus   --nets nets --out results/a1_claude 2>&1 | tee logs/a1_opus.txt
```

## 2. A1 control: shuffled weights (should fall to ~25%)

Each tensor's values are permuted, which destroys what the net learned but keeps the value statistics. If accuracy stays
well above chance here, the model is reading surface statistics, not the network's function.

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets --shuffle tensor --out results/a1_claude 2>&1 | tee logs/a1_sonnet_shuffled.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus   --nets nets --shuffle tensor --out results/a1_claude 2>&1 | tee logs/a1_opus_shuffled.txt
```

## 3. A1 harder variant: hidden candidates (free-text answer, closer to the paper)

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets --hidden-options --out results/a1_claude 2>&1 | tee logs/a1_sonnet_hidden.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus   --nets nets --hidden-options --out results/a1_claude 2>&1 | tee logs/a1_opus_hidden.txt
```

## 4. A2 WRITE: hand-written weights (xor2d, circle2d, cartpole)

Zero-shot (1 round, no feedback), then with a feedback budget of 4 rounds. 3 trials per task.

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --rounds 1 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_sonnet_r1.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --rounds 1 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_opus_r1.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --rounds 4 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_sonnet_r4.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --rounds 4 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_opus_r4.txt
```

Reference point (no LLM): the mock oracles score 1.00 on xor2d and cartpole, which shows the scorer is wired correctly.

```bash
python -m wsp.run_a2 --provider mock --rounds 1 --trials 1 --out results/a2_mock
```

## 5. Optional: LeNet suite (MNIST / FashionMNIST / KMNIST, chance = 33%)

This needs torch + torchvision and downloads the datasets. Prompts are ~14k tokens each, so start small.

```bash
python -m wsp.make_nets --suite lenet --n 5 --out nets
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets --limit 3 --out results/a1_claude 2>&1 | tee logs/a1_lenet_sonnet.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets --limit 3 --shuffle tensor --out results/a1_claude 2>&1 | tee logs/a1_lenet_sonnet_shuffled.txt
```

## 6. Collect the headline numbers

```bash
grep -h -E "^suite=|^accuracy" logs/a1_*.txt
grep -h -A4 "A2 summary" logs/a2_*.txt
```

## Notes

- **Cost and time:** a 2D A1 call with sonnet takes ~10–15 s and ~$0.03 notional API-equivalent cost, so 40 nets take
  ~10 min and ~$1.2. Opus is slower and roughly 2–5× the cost. The summary line prints the notional cost of each run.
- **Try first:** add `--limit 1` (1 net per class = 4 calls) to any A1 command before running all 40.
- **If a call hangs**, it is killed after `--claude-timeout` seconds (default 900) and retried once. Raise it for opus
  on LeNet, e.g. `--claude-timeout 1800`.
- **Fresh samples:** the cache makes repeated runs identical. To get new samples, use a different `--cache-dir`, e.g.
  `--cache-dir .wsp_cache_rep2`. Temperature cannot be set through the CLI.
- **Interrupted run:** just re-run the same command. Finished calls come from the cache.

---

# Next experiments: step-by-step run order (updated 2026-11-26)

Already done and cached (re-running is free): sections 1 and 2 for both sonnet and opus (step 1 below, opus shuffled, is done: 22.5%). Sonnet hidden options is 31/40 done. Not done: the rest.
Work through these in order. Run from `wsp_stage_a/` with `mkdir -p logs` done. If a run prints
`usage_limit_reached` / "You've hit your 5-hour limit", stop, wait for the reset time it prints, then re-run the **same**
command (finished calls come from the cache, only the missing ones cost anything).

## Step 0: before each session

```bash
python -m wsp.check_claude --model sonnet       # want: READY, tools probe = NONE
```

Then check claude.ai (Settings, Usage) that the call counted against your subscription. Do one model per sitting
(sonnet first, opus after) so a limit hit does not strand both.

## Step 1: A1 shuffled control for opus (missing matched control)

Smoke test first (4 calls), then the full run:

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus --nets nets --shuffle tensor --limit 1 --out results/a1_claude 2>&1 | tee logs/a1_opus_shuf_test.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus --nets nets --shuffle tensor --out results/a1_claude 2>&1 | tee logs/a1_opus_shuf.txt
```

Compare to opus normal (72.5%). A big drop means it reads the weights. A small drop means it is using surface statistics.

## Step 2: A1 hidden options (the earlier sonnet run failed on the usage limit)

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets --hidden-options --limit 1 --out results/a1_claude 2>&1 | tee logs/a1_sonnet_hidden_test.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets --hidden-options --out results/a1_claude 2>&1 | tee logs/a1_sonnet_hidden.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus   --nets nets --hidden-options --out results/a1_claude 2>&1 | tee logs/a1_opus_hidden.txt
```

Look at the `PARSE_FAIL` column in the confusion table: a high count means the answer text was not matched by the
aliases, not that the model was wrong. Check a few replies in `results/a1_claude/<run>/records.jsonl` before trusting a low number.

## Step 3: A2 write (never run with Claude; the main missing piece)

Do a single cheap trial first to confirm it works end to end, then the full runs. Order: zero-shot, then 4 feedback rounds.

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --rounds 1 --trials 1 --out results/a2_claude 2>&1 | tee logs/a2_sonnet_test.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --rounds 1 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_sonnet_r1.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --rounds 4 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_sonnet_r4.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --rounds 1 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_opus_r1.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --rounds 4 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_opus_r4.txt
```

To run one task only, add `--tasks circle2d` (choices: `xor2d`, `circle2d`, `cartpole`). Scores are 0 to 1; balanced
accuracy 0.5 is a constant predictor, so compare against `random_baseline_mean` in `summary.json`. CartPole saturates easily
and is mainly a plumbing check. For reference, local Qwen scored 0.31 to 0.57 on circle2d with plain prompts.

## Step 4: A1 repeat samples (variance estimate)

The cache makes a repeat identical, so point it at a fresh cache directory. Temperature cannot be set via the CLI, so the
variation comes from the model itself. The shuffle seed is fixed, so repeated shuffled runs see the same shuffled weights.

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets --cache-dir .wsp_cache_rep2 --out results/a1_claude_rep2 2>&1 | tee logs/a1_sonnet_rep2.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus   --nets nets --cache-dir .wsp_cache_rep2 --out results/a1_claude_rep2 2>&1 | tee logs/a1_opus_rep2.txt
```

Repeat a third time with `.wsp_cache_rep3` if the two disagree a lot. For more nets per class, train a new set first
(`python -m wsp.make_nets --suite 2d --n 20 --out nets_n20`, about 3 min on CPU) and pass `--nets nets_n20`.

## Step 5: LeNet suite (optional, last; needs torch + MNIST downloads, ~14k tokens per prompt)

Use section 5 above. Start with `--limit 1`, and raise `--claude-timeout 1800` for opus.

## Step 6: Not yet implemented (needs code changes)

* **Neuron-permutation control.** `--shuffle` only accepts `none` and `tensor` today. A function-preserving control (permute
  hidden units inside a layer, with matching rows and columns in the next layer) would need a new option in
  `wsp/run_a1.py`. Do this only after steps 1 to 4.
* **Stage B** (MountainCar fix) has no runner yet.

## Step 7: Collect results and tidy up

```bash
grep -h -E "^suite=|^accuracy|control=" logs/a1_*.txt
grep -h -A6 "A2 summary" logs/a2_*.txt
git status --short | head -40
```

Copy the headline numbers into the results table in `README_stage_a.md` ("Status and next steps"), mark finished items as
done there, and note the date. Before committing, add `.wsp_cache*/`, `__pycache__/`, `*:Zone.Identifier`, `debug_run.py`
and `test.py` to `.gitignore`. Keep `results/` and `logs/`.

---

# Next experiments after the 2026-12-01 results (copy-paste, in order)

Done and cached: A1 2D (shown / shuffled / hidden, sonnet and opus), A2 zero-shot (sonnet, opus) and sonnet 4 rounds,
LeNet sonnet on 9 nets (normal and shuffled). Same rules as above: run from `wsp_stage_a/`, one model per sitting, and if you
hit a usage limit re-run the same command later (finished calls come from the cache).

## Step 8: LeNet no-LLM baseline (free, run first)

Tells you whether the 15 nets are separable by simple weight statistics. If this scores well and the LLM scored chance, the
signal exists and the model is not using it. Leave-one-out nearest centroid on 8 features (conv1 / conv2 / fc mean |w|,
conv1 kernel-sum spread, and the conv1 bias mean).

```bash
python - nets <<'PY' 2>&1 | tee logs/lenet_baseline.txt
import glob, sys, numpy as np
X, y = [], []
for f in sorted(glob.glob(sys.argv[1] + "/lenet/*.npz")):
    z = np.load(f, allow_pickle=True)
    c1 = z["conv1.weight"]; s = c1.reshape(4, -1).sum(1)
    X.append([np.abs(c1).mean(), np.abs(z["conv2.weight"]).mean(), np.abs(z["fc.weight"]).mean(),
              s.mean(), np.abs(s).mean(), s.std(), z["conv1.bias"].mean(), z["conv2.bias"].mean()])
    y.append(f.split("/")[-1].rsplit("_", 1)[0])
X, y = np.array(X), np.array(y)
X = (X - X.mean(0)) / X.std(0)
ok = 0
for i in range(len(y)):
    m = np.arange(len(y)) != i
    cents = {c: X[m & (y == c)].mean(0) for c in set(y)}
    pred = min(cents, key=lambda c: np.linalg.norm(X[i] - cents[c]))
    ok += pred == y[i]
print(f"leave-one-out nearest-centroid accuracy: {ok}/{len(y)} = {ok/len(y):.2f}  (chance 0.33)")
PY
```

## Step 9: LeNet, all 15 nets, sonnet (the 9 already done come from the cache)

Smoke test the cache first (should show 9 cache hits, 0 calls), then the 6 new nets, then the shuffled control.

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets --limit 3 --out results/a1_claude 2>&1 | tee logs/a1_lenet_sonnet_check.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets --out results/a1_claude 2>&1 | tee logs/a1_lenet_sonnet_n15.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets --shuffle tensor --out results/a1_claude 2>&1 | tee logs/a1_lenet_sonnet_n15_shuffled.txt
```

## Step 10: LeNet with opus (does kmnist ever get predicted?)

About 14.5k tokens per call, so raise the timeout. Test with one net per class first.

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets --limit 1 --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_opus_test.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_opus_n15.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets --shuffle tensor --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_opus_n15_shuffled.txt
```

## Step 11: LeNet with fewer digits (shorter context, tests the "long context" explanation)

Two decimals cuts the prompt by roughly a third. Compare against step 9 on the same nets.

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets --digits 2 --out results/a1_claude 2>&1 | tee logs/a1_lenet_sonnet_d2.txt
```

## Step 12: A2 opus with feedback (the last missing A2 run)

Expect about 1.00 everywhere, since the tasks are at the ceiling. It is cheap, so it completes the table.

```bash
python -m wsp.run_a2 --provider claude-cli --model opus --rounds 4 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_opus_r4.txt
```

## Step 13: A1 repeats (SKIPPED by decision, not worth the cost)

The repeat commands were removed. Results so far are single-sample per net.

## Step 14: Collect the new numbers

```bash
grep -h -E "^suite=|^accuracy|control=" logs/a1_lenet_*.txt
cat logs/lenet_baseline.txt
grep -h -A4 "A2 summary" logs/a2_opus_r4.txt
```

## Step 15: LeNet fix 1, better-trained nets (10 epochs instead of 3)

The current nets reach only 79-84% on fashion / kmnist, so their filters are generic. Train a second set in its own directory
(does not touch `nets/`; needs torch, uses the downloaded `data/`; `make_nets` caps LeNets at 5 per dataset). Then check, for free,
whether the no-LLM statistics baseline gets better (it was 60% on the 3-epoch nets):

```bash
python -m wsp.make_nets --suite lenet --n 5 --lenet-epochs 10 --out nets_lenet_e10 2>&1 | tee logs/make_lenet_e10.txt
python - nets_lenet_e10 <<'PY' 2>&1 | tee logs/lenet_baseline_e10.txt
import glob, sys, numpy as np
X, y = [], []
for f in sorted(glob.glob(sys.argv[1] + "/lenet/*.npz")):
    z = np.load(f, allow_pickle=True)
    c1 = z["conv1.weight"]; s = c1.reshape(4, -1).sum(1)
    X.append([np.abs(c1).mean(), np.abs(z["conv2.weight"]).mean(), np.abs(z["fc.weight"]).mean(),
              s.mean(), np.abs(s).mean(), s.std(), z["conv1.bias"].mean(), z["conv2.bias"].mean()])
    y.append(f.split("/")[-1].rsplit("_", 1)[0])
X, y = np.array(X), np.array(y)
X = (X - X.mean(0)) / X.std(0)
ok = sum(min({c: X[(np.arange(len(y)) != i) & (y == c)].mean(0) for c in set(y)}.items(),
             key=lambda kv: np.linalg.norm(X[i] - kv[1]))[0] == y[i] for i in range(len(y)))
print(f"leave-one-out nearest-centroid accuracy: {ok}/{len(y)} = {ok/len(y):.2f}  (chance 0.33)")
PY
```

Decision rule: if the baseline rises well above 60%, the signal grows with training and steps 16-18 are worth running. If it
stays near 60%, the datasets are simply hard to tell apart from a 4-filter net, and the LLM result is not a model failure.

## Step 16: LeNet fix 2, compact view of the conv kernels (new flag `--view scaled`)

Prints the conv kernels as integers -9..9 (per-tensor scaling, stated in the prompt) so sign and shape patterns are visible at a
glance; the fc weights stay exact. The prompt is only about 12% shorter, so this tests readability, not length. Test one net per
class first, then all 15 nets. Compare against the 3-decimal result on the same nets (sonnet 27%, opus 47%).

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets_lenet_e10 --view scaled --limit 1 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_sonnet_scaled_test.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets_lenet_e10 --view scaled --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_sonnet_scaled.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model sonnet --nets nets_lenet_e10 --view scaled --shuffle tensor --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_sonnet_scaled_shuffled.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus   --nets nets_lenet_e10 --view scaled --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_scaled.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus   --nets nets_lenet_e10 --view scaled --shuffle tensor --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_scaled_shuffled.txt
```

To separate the two fixes, also run the plain 3-decimal prompt on the new nets (this isolates the effect of training):

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_full.txt
```

## Step 17: LeNet fix 3, binary tasks (new flag `--classes`, chance 50%)

Three classes with one never predicted hides what the model can do. Two-way tasks show it directly: mnist vs fashion-mnist
should be the easiest pair (digits vs clothing), mnist vs kmnist the hardest (both strokes). Use the 10-epoch nets and the
compact view; swap in `--nets nets` to repeat on the original nets.

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --classes mnist fashion-mnist --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_bin_mnist_fashion.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --classes mnist fashion-mnist --shuffle tensor --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_bin_mnist_fashion_shuffled.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --classes mnist kmnist --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_bin_mnist_kmnist.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --classes mnist kmnist --shuffle tensor --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_bin_mnist_kmnist_shuffled.txt
```

With 10 nets per binary run the 95% CI is about +/-0.3, so only a result of 80% or more (above 50% and above its shuffled
control) counts as evidence.

## Step 18: Check what the model is actually using (no new calls)

```bash
grep -h -E "^suite=|^accuracy|control=" logs/a1_lenet_e10_*.txt
# which classes does each run ever predict? (kmnist was never predicted before)
for d in results/a1_claude/lenet_*; do echo "$d: $(python -c "import json,collections,sys; print(dict(collections.Counter(json.loads(l)['pred'] for l in open('$d/records.jsonl'))))" 2>/dev/null)"; done
```

## Step 19: Collect the numbers

```bash
cat logs/lenet_baseline.txt logs/lenet_baseline_e10.txt
grep -h -E "^suite=|^accuracy|control=" logs/a1_lenet_*.txt
```

---

# Steps 20-26 after the 2026-12-03 LeNet results (closing out A1, then A2)

Steps 15-19 are done (see `README.md`): 10-epoch nets, `--view scaled` and binary tasks did not make the models read dataset
identity. The models mostly answer "mnist" and the shuffled control matches real weights. Steps 20-23 below run with the current
code and test the remaining explanations. Steps 24-25 need small code changes (specs given). Step 26 is the exit check for A1.
Same rules as before: run from `wsp_stage_a/`, one model per sitting, re-run the same command after a usage limit.

## Step 20: LeNet hidden options (free-text answer, breaks the "pick from a list" default)

Checks whether the "mnist" default comes from the candidate list. Test one net per class first, then all 15 on the 10-epoch nets.
Alias matching is for 2D tasks, so read the `PARSE_FAIL` column and a few replies before trusting a low number.

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --hidden-options --limit 1 --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_hidden_test.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --hidden-options --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_hidden.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --hidden-options --shuffle tensor --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_hidden_shuffled.txt
```

Read it as: if hidden accuracy stays near chance, the model has no usable cue. If many answers are "mnist-like digits" or "handwritten",
the model sees stroke structure but cannot separate the three datasets.

## Step 21: Variance check on the one LeNet result that mattered (opus, scaled)

Every LeNet number so far is one sample per net, and the real-vs-shuffled gap is 1-2 nets. Re-sample with a fresh cache
(temperature cannot be set through the CLI, so variation comes from the model). If the three samples disagree by more than 2 nets
the earlier comparisons are noise.

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --cache-dir .wsp_cache_rep2 --claude-timeout 1800 --out results/a1_claude_rep2 2>&1 | tee logs/a1_lenet_e10_opus_scaled_rep2.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view scaled --shuffle tensor --cache-dir .wsp_cache_rep2 --claude-timeout 1800 --out results/a1_claude_rep2 2>&1 | tee logs/a1_lenet_e10_opus_scaled_shuffled_rep2.txt
```

## Step 22 (OPTIONAL, skip unless you want n=80): More 2D nets for the headline A1 result

The 2D result (opus shuffled 22.5% vs real 72.5%, sonnet shuffled 42.5%) is the main A1 finding and rests on n=40. Seeds are fixed,
so `--n 20` regenerates the same first 10 nets per class (same prompts, so those calls are cached) and adds 10 new ones. Only the new
nets cost anything. Check first that the old nets are reproduced (`cmp` should print nothing for a net you already have):

```bash
python -m wsp.make_nets --suite 2d --n 20 --out nets_n20 2>&1 | tee logs/make_2d_n20.txt
python - <<'PY'
import numpy as np
a = np.load("nets/2d/spiral_3.npz", allow_pickle=True); b = np.load("nets_n20/2d/spiral_3.npz", allow_pickle=True)
print("identical to old net:", all(np.array_equal(a[k], b[k]) for k in a.files if k != "__meta__"))
PY
```

If it prints `True`, run the four main A1 settings on 80 nets (`--cache-dir` default, so the first 40 are free). Opus first:

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus --nets nets_n20 --out results/a1_claude_n20 2>&1 | tee logs/a1_opus_n20.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus --nets nets_n20 --shuffle tensor --out results/a1_claude_n20 2>&1 | tee logs/a1_opus_n20_shuffled.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets_n20 --out results/a1_claude_n20 2>&1 | tee logs/a1_sonnet_n20.txt
python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets_n20 --shuffle tensor --out results/a1_claude_n20 2>&1 | tee logs/a1_sonnet_n20_shuffled.txt
```

If it prints `False`, the net generator is not reproducible; skip this step and report n=40 with its CI.

## Step 23: Collect the step 20-22 numbers

```bash
grep -h -E "^suite=|^accuracy|control=" logs/a1_lenet_e10_opus_hidden*.txt logs/a1_lenet_e10_opus_scaled_*rep2.txt logs/a1_*n20*.txt
for d in results/a1_claude/lenet_*; do echo "$d: $(python -c "import json,collections; print(dict(collections.Counter(json.loads(l)['pred'] for l in open('$d/records.jsonl'))))" 2>/dev/null)"; done
```

## Step 24: Label-permutation control for LeNet (NEEDS CODE, then run)

Tests whether the model answers from weights or from the famous-dataset prior (Ahmed, arXiv 2611.08070). Code change in
`wsp/make_lenet.py`: add a `--label-perm` option to `make_nets` that trains each net on targets `perm[y]` with a fixed random
permutation of the 10 output classes (store `"label_perm": true` in the metadata). Then train a small set in its own directory and
run the usual prompt on it:

```bash
python -m wsp.make_nets --suite lenet --n 5 --lenet-epochs 10 --label-perm --out nets_lenet_e10_perm
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10_perm --view scaled --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_perm_opus_scaled.txt
```

If accuracy matches the unpermuted nets, the model is using something that does not depend on class order. If it falls to chance
while the no-LLM baseline (step 15 script on this directory) is unchanged, the model leans on output-layer shape and dataset priors.

## Step 25: Per-class fc view (NEEDS CODE, then run)

The 1,280 fc weights are printed as one flat list. Code change in `wsp/run_a1.py` (`scaled_text`): add `--view perclass`, which prints
the fc matrix as 10 rows (one per output class) of 8 groups of 16 (one group per conv2 channel), scaled like the conv kernels,
plus the per-class bias. This puts the class templates where they can be compared. Then:

```bash
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view perclass --limit 1 --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_perclass_test.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view perclass --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_perclass.txt
python -m wsp.run_a1 --suite lenet --provider claude-cli --model opus --nets nets_lenet_e10 --view perclass --shuffle tensor --claude-timeout 1800 --out results/a1_claude 2>&1 | tee logs/a1_lenet_e10_opus_perclass_shuffled.txt
```

## Step 26: Is A1 complete? (exit check before A2)

Stop A1 and move to A2 when all of these are true. Do not keep adding LeNet variants after that: the baseline signal is small and
five framings have already come out at chance.

1. 2D A1 is reported at n >= 40 (or 80 if step 22 ran) for shown / shuffled / hidden, both models, with CIs.
2. The LeNet result is reported with the plain, scaled, hidden-options and binary runs, and the repeat from step 21 shows the
   real-vs-shuffled gap is within noise (or not).
3. Steps 24-25 are either run, or explicitly listed as not done in `README.md`.
4. `README.md` tables are updated and `.gitignore` is fixed (see step 7), `nets_lenet_e10/` is committed.

## Then A2: harder write tasks (implemented 2026-12-03)

xor2d, circle2d and cartpole all score ~1.00 zero-shot for sonnet and opus, so they cannot separate models or show a benefit from
feedback. Three harder tasks are now in `TASKS` (`wsp/write_tasks.py`):

| Task | Net | Why |
|---|---|---|
| `sine2d` | 2-12-1 | class 1 above `y = 0.6 sin(3x)`; the boundary the models misread as "two moons" in A1 |
| `sine2d_small` | 2-4-1 | same task, 4 hidden units: tests whether the model can budget capacity |
| `spiral2d` | 2-16-16-1 | one-turn spiral band: hard to hand-write; the A1 weak class |

The summary now also prints a **gradient-trained reference** for the same architecture (mock run: sine2d 0.99, sine2d_small 0.98,
spiral2d 0.98), so you can see how far hand-writing is from what training reaches. Random nets and the constant predictor score 0.5.

Check the plumbing for free first (no LLM; expect xor2d / cartpole 1.00, the new tasks ~0.5 because the mock has no oracle for them):

```bash
python -m wsp.run_a2 --provider mock --tasks xor2d sine2d sine2d_small spiral2d --rounds 1 --trials 1 --out results/a2_mock
```

Then zero-shot first, then 6 feedback rounds, to separate "can write it" from "can improve it". The harness was changed on
2026-12-04 (blocked replies, saving after every round), so follow the order below. Run one command at a time.

```bash
export DISABLE_AUTOUPDATER=1                    # an update mid-run can make `claude` disappear (FileNotFoundError)
python -m unittest discover -s tests            # expect: OK
```

The 1-trial sonnet test (`logs/a2_hard_sonnet_test.txt`) is already done; skip it. Run these four. Finished calls come from
`.wsp_cache`, so only the missing ones are sent. `tee` overwrites the earlier logs, including the ones that ended in a traceback.

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks sine2d sine2d_small spiral2d --rounds 1 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_hard_sonnet_r1.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks sine2d sine2d_small spiral2d --rounds 6 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_hard_sonnet_r6.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks sine2d sine2d_small spiral2d --rounds 1 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_hard_opus_r1.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks sine2d sine2d_small spiral2d --rounds 6 --trials 3 --out results/a2_claude 2>&1 | tee logs/a2_hard_opus_r6.txt
```

Collect: `grep -h -A7 "A2 summary" logs/a2_hard_*.txt`. The `--rounds 6` run reuses the round-1 replies from the cache, so it only
pays for rounds 2-6. Read: a gap between round 1 and round 6 is the benefit of feedback; a gap between sonnet and opus is a model
difference (trial-to-trial spread with 3 trials is large, so look at `per_trial_final` in `summary.json`, not just the mean).

### Blocked replies

Some replies are stopped by a safety classifier and contain no weights (seen with sonnet on `spiral2d` round 1 and on `sine2d`
feedback rounds). The harness handles them like this:

* The round prints `BLOCKED`, is not scored, and the trial stops there.
* Means use only the trials not blocked by that round. The summary line and `summary.json` (`scored_trials_by_round`,
  `blocked_trials`) show how many that is. Compare rounds or models only with those counts beside the numbers: if some trials
  are blocked, the mean is over a different set of trials. `per_trial_final` is `null` for a blocked trial.
* The block is remembered in `.wsp_cache`, including ones cached before this change, so a re-run does not send that prompt again.
* `records.jsonl` has `status: "blocked"`, the reply and, for new blocks, the raw CLI metadata. A1 runs list theirs in
  `blocked.jsonl` and leave them out of the accuracy.
* If you think a block is a false positive, report it with `/feedback` in Claude Code, with the prompt from `records.jsonl`.
  Report blocked cells as "blocked" in the write-up; do not reword prompts to get past the classifier.

Do not use the earlier `results/a2_claude` summaries that show `spiral2d` as 0.00: those were blocked replies.
`records.jsonl` is now written after every round; a run that crashed keeps it, with `summary.json` marked `"complete": false`
(absent if no task had finished).

Still to add later: MountainCar for Stage B (needs a new `_eval_mountaincar` beside `_eval_cartpole` and a "fix this failing policy" prompt).

---

## Still needs code changes (listed above as steps 24-25 and the A2 section)

* **Label-permutation control** (step 24) and **per-class fc view** (step 25).
* **Opus effort setting**: try `--claude-args` with whatever effort flag your CLI version offers (`claude --help`); not wired in.
* **MountainCar for Stage B** (A2 hard tasks are done, see above).
* **Neuron-permutation control for A1**: `--shuffle` only accepts `none` and `tensor`. Add `neuron`, which permutes hidden units in
  each layer and the matching rows/columns of the next layer (the function is unchanged, so accuracy should stay the same).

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

## Still needs code changes (no command yet)

* **Label-permutation control** (Ahmed, arXiv 2611.08070): train nets whose output classes are in a shuffled order, to check the
  model answers from weights and not from the famous-dataset prior. Needs a `--label-perm` option in `wsp/make_lenet.py`.
* **Opus effort setting**: try `--claude-args` with whatever effort flag your CLI version offers (`claude --help`); not wired in.
* **Harder A2 tasks** (e.g. spiral classifier, MountainCar for Stage B): add entries to `TASKS` in `wsp/write_tasks.py`.
* **Neuron-permutation control for A1**: `--shuffle` only accepts `none` and `tensor`.

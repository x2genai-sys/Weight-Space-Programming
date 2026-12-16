# Commands: Stage A results with Claude (claude-cli)

> **Current plan: the last section, "Next experiments after the 2026-12-15 results" (N1-N7).** Everything above it has been
> run or deliberately dropped; results up to 2026-12-15 are frozen at git tag `stage-a-freeze-2026-12-15`.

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

**Prompt v2 (2026-12-04).** The A2 prompts no longer ask for written-out reasoning (see "Blocked replies" below). Results from
the old prompt (`results/a2_claude`, `logs/a2_*.txt`) are a different experiment: keep them, label them "prompt v1", and do not
put them in the same table as v2. New runs go to `results/a2_claude_p2` and `logs/a2p2_*`.

Zero-shot (1 round, no feedback), then with a feedback budget of 4 rounds. 3 trials per task. Needed if these tasks share a
table with the harder ones.

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks xor2d circle2d cartpole --rounds 1 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_sonnet_r1.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks xor2d circle2d cartpole --rounds 1 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_opus_r1.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks xor2d circle2d cartpole --rounds 4 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_sonnet_r4.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks xor2d circle2d cartpole --rounds 4 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_opus_r4.txt
```

Reference point (no LLM): the mock oracles score 1.00 on xor2d and cartpole, which shows the scorer is wired correctly.

```bash
python -m wsp.run_a2 --provider mock --tasks xor2d cartpole --rounds 1 --trials 1 --out results/a2_mock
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
grep -h -A7 "A2 summary" logs/a2p2_*.txt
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

> **Historical (prompt v1). Do not re-run from here:** the same commands now send prompt v2. Use section 4 and
> "Then A2: harder write tasks" instead.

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

> **Historical (prompt v1). Do not re-run from here:** the same commands now send prompt v2. Use section 4 and
> "Then A2: harder write tasks" instead.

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

> **Status 2026-12-04:** closed after the sonnet v2 pilot (results in `README_stage_a.md`). The full runs below are optional.
> Next: "A2 LeNet write".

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

Then zero-shot first, then 6 feedback rounds, to separate "can write it" from "can improve it". Use prompt v2 (see step 4).
Run one command at a time.

```bash
export DISABLE_AUTOUPDATER=1                    # an update mid-run can make `claude` disappear (FileNotFoundError)
python -m unittest discover -s tests            # expect: OK
```

Pilot first (sonnet, 1 trial, 2 rounds, so it includes one feedback prompt). Check for `BLOCKED` before spending more:

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks sine2d sine2d_small spiral2d --rounds 2 --trials 1 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_hard_sonnet_pilot.txt
```

Then the full runs:

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks sine2d sine2d_small spiral2d --rounds 1 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_hard_sonnet_r1.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks sine2d sine2d_small spiral2d --rounds 6 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_hard_sonnet_r6.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks sine2d sine2d_small spiral2d --rounds 1 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_hard_opus_r1.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks sine2d sine2d_small spiral2d --rounds 6 --trials 3 --out results/a2_claude_p2 2>&1 | tee logs/a2p2_hard_opus_r6.txt
```

Collect: `grep -h -A7 "A2 summary" logs/a2p2_hard_*.txt`. The `--rounds 6` run reuses the round-1 replies from the cache, so it
only pays for rounds 2-6. Read: a gap between round 1 and round 6 is the benefit of feedback; a gap between sonnet and opus is a
model difference (trial-to-trial spread with 3 trials is large, so look at `per_trial_final` in `summary.json`, not just the mean).

### Blocked replies

With prompt v1, sonnet replies were refused with category `reasoning_extraction` (seen in the Claude Code session transcripts:
`spiral2d` round 1, and `sine2d` / `sine2d_small` feedback rounds). Anthropic documents this category as a request to reproduce
the model's internal reasoning in the reply. v1 said "Reason step by step first" and, in feedback rounds, asked for a diagnosis;
that this caused the refusals is an inference. v2 asks only for a summary of at most two sentences plus the weights. The model
can still think before replying. Whether v2 avoids the refusals is untested until the pilot, and scores may differ from v1.

How the harness handles a refusal:

* The round prints `BLOCKED`, is not scored, and the trial stops there. This includes any reply Claude Code produced by
  continuing after a stopped response (`safety_stops` > 0), even one that contains weights.
* Means use only the trials not blocked by that round. The summary line and `summary.json` (`scored_trials_by_round`,
  `blocked_trials`) show how many that is. Keep those counts beside the numbers. `per_trial_final` is `null` for a blocked trial.
* The block is remembered in `.wsp_cache`, so a re-run does not send that prompt again.
* `records.jsonl` has `status: "blocked"`, the reply and the raw CLI metadata (replies cached before 2026-12-04 may lack it).
  A1 runs list theirs in `blocked.jsonl` and leave them out of the accuracy.
* If v2 is still blocked, report those cells as "blocked" and send `/feedback` in Claude Code with the prompt from
  `records.jsonl`. Do not keep rewording prompts until one gets through.

Old v1 results that are wrong: summaries showing `spiral2d` as 0.00 were refusals, and `claude-cli_sonnet_1796363544` scored
a `sine2d_small` round-2 reply that came after a refusal (trial 0) and counted another as invalid (trial 1).

Still to add later: MountainCar for Stage B (needs a new `_eval_mountaincar` beside `_eval_cartpole` and a "fix this failing policy" prompt).

---

## A2 LeNet write (implemented 2026-12-04; zero-shot run 2026-12-07)

> **Status 2026-12-08:** sonnet is done (4 rounds, all datasets). Opus 4 rounds is done too.
> Results are in `README.md`. Next: "A2 small language model" near the end of this file.

The model writes all 2,202 weights of the tiny CNN by hand (`wsp/write_lenet.py`). `fc.weight` is written as
`[10 classes][8 channels][16 positions]` and reshaped to 10x128, which is easier to count.

* **Two image sets.** The model sees accuracy, prediction counts and per-class recall on 2,000 fixed *training* images; that also
  picks the best attempt. The printed score and the summary are **test** accuracy of that attempt, so the curve can go down.
* **Feedback prompts** carry every attempt's score but only the best attempt's weights.
* **Needs** torch + torchvision (installed) and `data/`. Chance is 10%. Trained nets in `nets_lenet_e10`: 0.98 / 0.86 / 0.85.
* **Size.** A reply is roughly 11k tokens of weights before any thinking, so calls are slower and costlier than the 2D ones.

Free check first (the mock replies with a trained net, so expect about 0.98 / 0.85 / 0.85):

```bash
export DISABLE_AUTOUPDATER=1
python -m unittest discover -s tests            # expect: OK
python -m wsp.run_a2 --provider mock --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 1 --trials 1 --out results/a2_mock
```

Pilot: one call, one dataset. Continue only if it prints accuracies (not `ERROR` or `BLOCKED`):

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks lenet_mnist --rounds 1 --trials 1 --claude-timeout 1800 --out results/a2_lenet 2>&1 | tee logs/a2lenet_sonnet_pilot.txt
```

Zero-shot, all three datasets, one command at a time:

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 1 --trials 3 --claude-timeout 1800 --out results/a2_lenet 2>&1 | tee logs/a2lenet_sonnet_r1.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 1 --trials 3 --claude-timeout 1800 --out results/a2_lenet 2>&1 | tee logs/a2lenet_opus_r1.txt
```

Then feedback (round 1 comes from the cache). Run if the zero-shot replies parse:

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 4 --trials 3 --claude-timeout 1800 --out results/a2_lenet 2>&1 | tee logs/a2lenet_sonnet_r4.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 4 --trials 3 --claude-timeout 1800 --out results/a2_lenet 2>&1 | tee logs/a2lenet_opus_r4.txt
```

### A2 LeNet write, 4 rounds (new 2026-12-07: 3 rounds of feedback after the zero-shot attempt)

Run after the `*_r1` runs above have finished, so round 1 comes from the cache and only rounds 2-4 cost calls
(9 nets x 3 = 27 new calls per model; opus calls take 3-7 minutes, so expect hours). `claude` must be on PATH:

```bash
cd ~/WSProgramming/wsp_stage_a
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 4 --trials 3 --claude-timeout 1800 --out results/a2_lenet 2>&1 | tee logs/a2lenet_sonnet_r4.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 4 --trials 3 --claude-timeout 1800 --out results/a2_lenet 2>&1 | tee logs/a2lenet_opus_r4.txt
```

Per-round curves (best-so-far test accuracy, mean of 3) and per-trial finals:

```bash
python - <<'PY'
import glob, json
for f in sorted(glob.glob("results/a2_lenet/*/summary.json")):
    s = json.load(open(f))
    if s["rounds"] == 4 and s["complete"]:
        for t, v in s["tasks"].items():
            print(f.split("/")[2], t, [round(x, 3) for x in v["mean_best_by_round"]], "finals", v["per_trial_final"])
PY
```

What to look for: does the curve rise above round 1, and does test accuracy track feedback accuracy (no overfitting to the 2,000
feedback images)? Compare with gradient-trained 0.98 / 0.86 / 0.85.

Read the responses and collect:

```bash
grep -h -A7 "A2 summary" logs/a2lenet_*.txt
python - <<'PY'
import glob, json
for f in sorted(glob.glob("results/a2_lenet/*/records.jsonl")):
    for r in map(json.loads, open(f)):
        print(f.split("/")[2], r["task"], r["trial"], r["round"], r["status"], r.get("test_score"), "|", r["response"].split("```")[0].strip()[:300])
PY
```

What to look for: compare with random nets (about 0.10, max 0.20) before calling anything a success; check the prediction counts
for a net that answers one class; and read the summaries and the `fc.weight` values for templates versus filler.
If a call fails on an output-length limit or replies are cut off (`no parseable JSON`), stop and keep the log.

---

## A2 small language model: text classification on flan-t5-small (new 2026-12-08)

Claude writes the output layer of a classifier on a frozen flan-t5-small (~77M weights): up to 20 weighted vocabulary words plus a
bias per class (`wsp/write_text.py`). Datasets: AG News, SST-2, DBpedia-14. Feedback uses 2,000 training texts; the score is on test
texts. Runs on CPU (this machine's torch is CPU-only); T5 features are computed once and cached in `data/t5_features/` (~90 MB).

**Setup** (already installed on this machine; the first use downloads the model and datasets from Hugging Face):

```bash
cd ~/WSProgramming/wsp_stage_a
pip install -r requirements.txt                 # adds transformers, datasets, sentencepiece
export DISABLE_AUTOUPDATER=1
python -m unittest discover -s tests            # expect: OK
```

**Free checks** (no Claude calls). The first prints the baselines; the mock writes one label word per class, so it must print the
"label words" numbers (0.853 / 0.884 / 0.867):

```bash
python -m wsp.write_text 2>&1 | tee logs/a2text_baselines.txt
python -m wsp.run_a2 --provider mock --tasks text_agnews text_sst2 text_dbpedia --rounds 1 --trials 1 --out results/a2_mock
```

**Pilot** (sonnet, 2 calls, includes one feedback prompt). Continue only if it prints accuracies, not `ERROR` or `BLOCKED`. Ignored
(multi-token) words still use up the 20-word budget; the collect script below counts them.

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks text_dbpedia --rounds 2 --trials 1 --out results/a2_text 2>&1 | tee logs/a2text_sonnet_pilot.txt
```

**Full runs**, one command at a time, preferably after the opus LeNet run has finished (they share your usage limit). The 4-round
runs take round 1 from the cache:

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks text_agnews text_sst2 text_dbpedia --rounds 1 --trials 3 --out results/a2_text 2>&1 | tee logs/a2text_sonnet_r1.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks text_agnews text_sst2 text_dbpedia --rounds 4 --trials 3 --out results/a2_text 2>&1 | tee logs/a2text_sonnet_r4.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks text_agnews text_sst2 text_dbpedia --rounds 1 --trials 3 --out results/a2_text 2>&1 | tee logs/a2text_opus_r1.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks text_agnews text_sst2 text_dbpedia --rounds 4 --trials 3 --out results/a2_text 2>&1 | tee logs/a2text_opus_r4.txt
```

**Collect:**

```bash
grep -h -A8 "A2 summary" logs/a2text_*.txt
python - <<'PY'
import glob, json
for f in sorted(glob.glob("results/a2_text/*/records.jsonl")):
    for r in map(json.loads, open(f)):
        print(f.split("/")[2], r["task"], r["trial"], r["round"], r["status"], "test", r.get("test_score"),
              "keywords-only", r.get("keyword_test_score"), "ignored", len(r.get("ignored_words", [])))
PY
```

**How to read it:** compare with **label words only**, not with chance. A gain on dbpedia (room up to ~0.98) or agnews (up to ~0.90)
is the result; sst2 has no room above label words. With 872 sst2 texts, differences of a point or two are noise.

---

## Control for the paper: 4 independent tries vs 4 rounds of feedback (LeNet)

Does feedback beat just sampling 4 times and keeping the best on the feedback images? `--trials 12 --rounds 1` takes trials 0-2 from
the cache and adds 9 zero-shot samples per dataset (27 new calls). Run sonnet first; opus is optional.

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 1 --trials 12 --claude-timeout 1800 --out results/a2_lenet_resample 2>&1 | tee logs/a2lenet_sonnet_resample.txt
python - <<'PY'
import glob, json
for f in sorted(glob.glob("results/a2_lenet_resample/*/records.jsonl")):
    R = {(r["task"], r["trial"]): r for r in map(json.loads, open(f))}
    for task in sorted({k[0] for k in R}):
        groups = [[R.get((task, i)) for i in (t, 3 + 3 * t, 4 + 3 * t, 5 + 3 * t)] for t in range(3)]
        if all(r and r["status"] == "ok" for g in groups for r in g):
            best = [max(g, key=lambda r: r["score"])["test_score"] for g in groups]
            print(f.split("/")[2], task, "best of 4 independent:", round(sum(best) / 3, 3), [round(b, 3) for b in best])
        else:
            print(f.split("/")[2], task, "incomplete or has invalid replies")
PY
```

Compare with "best after 4 rounds" in `README.md` (sonnet 0.663 / 0.411 / 0.240).

---

## Still needs code changes (listed above as steps 24-25 and the A2 section)

* **Label-permutation control** (step 24) and **per-class fc view** (step 25).
* **Opus effort setting**: try `--claude-args` with whatever effort flag your CLI version offers (`claude --help`); not wired in.
* **MountainCar for Stage B** (A2 hard tasks are done, see above).
* **Neuron-permutation control for A1**: `--shuffle` only accepts `none` and `tensor`. Add `neuron`, which permutes hidden units in
  each layer and the matching rows/columns of the next layer (the function is unchanged, so accuracy should stay the same).

---

# Next experiments after the 2026-12-15 results (N1-N7)

Why these, and the literature behind them: `README.md`, "Literature scan" and "Next experiments". Short version: our tensor-shuffle
control keeps the value statistics that alone name all 2D nets (so add C1/C2), reading has only worked through a meaningful input
layer (so test named inputs), and writing must be compared within one session against resampling and non-LLM search.

**Before every session**

```bash
cd ~/WSProgramming/wsp_stage_a
export DISABLE_AUTOUPDATER=1          # do NOT let Claude Code update mid-experiment: the version is part of the condition
claude --version | tee -a logs/session_versions.txt; date -u | tee -a logs/session_versions.txt
python -m unittest discover -s tests  # expect: OK (18 tests)
python -m wsp.check_claude --model sonnet
```

Every Claude reply now records `provenance` (model ids, CLI version, UTC time) in `records.jsonl` and in the cache entry. Run
the conditions you want to compare **back to back in one session**; the 2026-12-15 LeNet resample showed that the same prompt and
model id can give much worse results on another day.

A fresh `--cache-dir` gives fresh samples for prompts that were already asked (A1 always uses sample 0 per prompt). Use one when a
condition needs a same-session reference that the cache would otherwise replay from an old session.

---

## N1 (free, done 2026-12-15): no-LLM references

```bash
python -m wsp.baseline_read --suite 2d  --nets nets      | tee logs/a1_baseline_read_2d.txt    # value-stats 1.000
python -m wsp.make_nets --suite tab --n 10 --out nets_tab                                    # done; nets_tab/ is committed
python -m wsp.baseline_read --suite tab --nets nets_tab  | tee logs/a1_baseline_read_tab.txt   # value-stats 0.625, input-layer 1.000
python -m wsp.control_text_search                         | tee logs/a2text_search_control.txt  # ~10 min CPU
python -m paper.make_report
```

---

## N2: A1 2D, C1 (neuron permutation) and C2 (readout rewiring)

C1 keeps the function: a reader of function should score as on real weights. C2 keeps every tensor's values but rewires the last
layer: a reader of function should follow what the net now computes (`computes` in each record), a fingerprint reader keeps naming
the original task. Eligibility (Kumar & Najan): E1 value-stats reader 40/40 (passes); E2 only 8/40 rewired nets still compute their
own task best (passes).

Real weights are re-asked in the same session with a fresh cache, so all three conditions share a session. Sonnet first (cheaper).
Each run is 40 calls of ~3k tokens (opus 2D runs cost ~$5.5 notional each before).

```bash
for M in sonnet opus; do
  C=.wsp_cache_n2_$M
  python -m wsp.run_a1 --suite 2d --provider claude-cli --model $M --nets nets --cache-dir $C --out results/a1_n2 2>&1 | tee logs/a1n2_2d_${M}_real.txt
  python -m wsp.run_a1 --suite 2d --provider claude-cli --model $M --nets nets --cache-dir $C --shuffle neuron  --out results/a1_n2 2>&1 | tee logs/a1n2_2d_${M}_c1.txt
  python -m wsp.run_a1 --suite 2d --provider claude-cli --model $M --nets nets --cache-dir $C --shuffle readout --out results/a1_n2 2>&1 | tee logs/a1n2_2d_${M}_c2.txt
done
```

Collect (C2 is scored two ways):

```bash
python - <<'PY'
import glob, json
for f in sorted(glob.glob("results/a1_n2/*/records.jsonl")):
    R = [json.loads(l) for l in open(f)]
    run = f.split("/")[2]
    acc = sum(r["correct"] for r in R) / len(R)
    line = f"{run:45s} n={len(R)}  vs original label {acc:.3f}"
    if R and R[0].get("control") == "readout":
        now = [max(r["computes"], key=r["computes"].get) for r in R]
        follow = sum(r["pred"] == c for r, c in zip(R, now)) / len(R)
        changed = [r for r, c in zip(R, now) if c != r["truth"]]
        line += f"  vs what it now computes {follow:.3f}  | on the {len(changed)} nets whose task changed: " \
                f"original {sum(r['pred'] == r['truth'] for r in changed)}, new {sum(r['pred'] == max(r['computes'], key=r['computes'].get) for r in changed)}"
    print(line)
PY
```

**Status 2026-12-15:** sonnet real / C1 / C2 done (62.5% / 70% / 65%, see README). Opus real stopped after 22/40 nets on CLI
errors (usage limit); rerun the opus lines of the loop unchanged: the 22 answers come from `.wsp_cache_n2_opus` for free.

Caveat for the snippet above: 10 of the 40 rewired 2D nets output a constant (all four scores 0.500), and `max()` then reports
"xor" for them. Split the C2 nets into constant / clearly another task (≥ 0.70) / nothing clear / still own task, as in the README
table, before calling an answer "new".

**How to read it.** C1 within ~10 points of real (n=40, CI ±0.14): the reading does not depend on unit order. C2: on the nets whose
task changed, count "original" vs "new" answers. Mostly "original" = fingerprint reading; mostly "new" = the model follows the
function; both low = it is confused by the rewiring (also informative). Compare with the opus/sonnet tensor-shuffle numbers.

---

## N3: A1 tab suite, named inputs (does reading go through the input layer?)

40 nets (8-16-16-1, 433 weights, ~3k tokens per prompt), 4 tasks: default_risk, high_earner, retirement_ready, loan_too_large.
References: input-layer reader 1.000, value-stats reader 0.625, chance 0.25. Prediction if reading = reading the input layer:
real names high; hidden names and permuted names much lower (towards the value-stats level or chance); tensor-shuffled near chance.

```bash
for M in sonnet opus; do
  python -m wsp.run_a1 --suite tab --provider claude-cli --model $M --nets nets_tab --out results/a1_tab 2>&1 | tee logs/a1tab_${M}_real.txt
  python -m wsp.run_a1 --suite tab --provider claude-cli --model $M --nets nets_tab --input-names hidden   --out results/a1_tab 2>&1 | tee logs/a1tab_${M}_hidden.txt
  python -m wsp.run_a1 --suite tab --provider claude-cli --model $M --nets nets_tab --input-names permuted --out results/a1_tab 2>&1 | tee logs/a1tab_${M}_permuted.txt
  python -m wsp.run_a1 --suite tab --provider claude-cli --model $M --nets nets_tab --shuffle tensor       --out results/a1_tab 2>&1 | tee logs/a1tab_${M}_shuffled.txt
done
# optional, if real names score high: free-text answers, closer to the paper
python -m wsp.run_a1 --suite tab --provider claude-cli --model opus --nets nets_tab --hidden-options --out results/a1_tab 2>&1 | tee logs/a1tab_opus_freetext.txt
grep -h -A2 "A1 summary" logs/a1tab_*.txt
```

Pilot first if you want: add `--limit 2` (8 nets) to the first command and check the replies mention input names and weights.
Scoring note: with permuted names the label stays the original task, so a drop is the expected result. Alias matching for free-text
answers is in `SUITES["tab"]["aliases"]` (`wsp/run_a1.py`); check unparsed answers by hand before reporting.

---

## N4: LeNet, feedback vs resampling in ONE session (replaces the confounded 2026-12-15 control)

Trials 12-14 get 4 feedback rounds; trials 15-23 are 9 new zero-shot samples. Run both commands back to back, same day, same CLI.
Sonnet: 12 + 27 = 39 calls (the resample run cost $2.72 for 27 calls).

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 4 --trials 3 --first-trial 12 --claude-timeout 1800 --out results/a2_lenet_n4 2>&1 | tee logs/a2lenet_n4_sonnet_feedback.txt
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks lenet_mnist lenet_fashion lenet_kmnist --rounds 1 --trials 9 --first-trial 15 --claude-timeout 1800 --out results/a2_lenet_n4 2>&1 | tee logs/a2lenet_n4_sonnet_zeroshot.txt
```

Collect: best of 4 independent (trial 12+t's round 1 plus trials 15+3t..17+3t, picked on feedback accuracy, invalid = 0) vs best
after 4 feedback rounds:

```bash
python - <<'PY'
import glob, json, numpy as np
R = {}
for f in glob.glob("results/a2_lenet_n4/*/records.jsonl"):
    for r in map(json.loads, open(f)):
        R[(r["task"], r["trial"], r["round"])] = r
sc = lambda r: r["score"] if r["status"] == "ok" else -1
te = lambda r: r["test_score"] if r["status"] == "ok" else 0.0
for task in sorted({k[0] for k in R}):
    indep, fb = [], []
    for t in range(3):
        g = [R.get((task, 12 + t, 1))] + [R.get((task, i, 1)) for i in (15 + 3 * t, 16 + 3 * t, 17 + 3 * t)]
        h = [R.get((task, 12 + t, k)) for k in (1, 2, 3, 4)]
        if all(g) and all(h):
            indep.append(te(max(g, key=sc))); fb.append(te(max(h, key=sc)))
    zs = [te(R[(task, i, 1)]) for i in range(12, 24) if (task, i, 1) in R]
    vers = sorted({(r.get("provenance") or {}).get("cli_version") for k, r in R.items() if k[0] == task})
    print(f"{task:14s} groups={len(fb)}  best-of-4 independent {np.mean(indep):.3f}  best after 4 rounds {np.mean(fb):.3f}  "
          f"zero-shot mean {np.mean(zs):.3f} (n={len(zs)})  CLI {vers}")
PY
```

**How to read it.** Feedback is worth something beyond resampling only if "best after 4 rounds" beats "best of 4 independent" on
most datasets. With 3 groups per dataset, report it as a direction, not a significance test. Also compare the zero-shot mean with
0.496 / 0.307 / 0.208 (2026-12-04) and 0.161 / 0.105 / 0.087 (2026-12-15) to see which session this one resembles.

---

## N5: text, longer feedback (does DBpedia keep closing the gap?)

Rounds 1-4 come from the cache (old session); rounds 5-8 are new. Treat the new rounds as a continuation, not a same-session result.
About 3 trials x 2 tasks x 4 new rounds = 24 calls per model.

```bash
python -m wsp.run_a2 --provider claude-cli --model sonnet --tasks text_dbpedia text_agnews --rounds 8 --trials 3 --out results/a2_text 2>&1 | tee logs/a2text_sonnet_r8.txt
python -m wsp.run_a2 --provider claude-cli --model opus   --tasks text_dbpedia text_agnews --rounds 8 --trials 3 --out results/a2_text 2>&1 | tee logs/a2text_opus_r8.txt
python -m paper.make_report
```

Compare with: gradient-trained head 0.982 / 0.903; the non-LLM search at 300 evaluations 0.904 / 0.874. Note: `make_report` takes
"best after 4" from rounds 1-4; read rounds 5-8 from the logs.

---

## N6: Stage B, repair vs write from scratch (code added 2026-12-16, not run yet)

The tractor study (arXiv 2611.21958) found writing from zero beat repairing a mis-tuned net, on one session per model. Here the
programmer gets either the Stage A spec alone (**scratch**, the unchanged `lenet_*` / `text_*` prompt) or the same spec plus a
**damaged trained network** with its feedback score (**repair**), and the same number of evaluated attempts (`--rounds`).

Code: `wsp/repair.py` (faults and repair tasks `repair_<fault>_<task>`), `wsp/run_b.py` (runner), `wsp/control_repair.py`
(non-LLM search from the same damaged start). Scoring, parsing and feedback are the Stage A code, so numbers are comparable.

Faults (the prompt never names them; start = `nets_lenet_e10` net 0, rounded to 2 decimals; test accuracy, mnist / fashion / kmnist):

| Fault | What is done | Start | Undamaged |
|---|---|---|---|
| `conv2zero` | the conv2 channel that hurts most is zeroed (weights + bias) | 0.900 / 0.705 / 0.670 | 0.983 / 0.850 / 0.850 |
| `fcswap` | fc rows and biases of classes 3 and 5 swapped (feedback shows recall 0 for both) | 0.798 / 0.670 / 0.680 | same |
| `noise` | every tensor + N(0, (1.0 x its sd)^2), seeded: the "mis-tuned" net, closest to the tractor case | 0.460 / 0.237 / 0.199 | same |
| `scale` (optional) | every tensor x 0.1 | 0.516 / 0.223 / 0.208 | same |
| `swap` (text) | two classes' label words swapped: agnews Business/Technology, sst2 negative/positive, dbpedia Album/Film | 0.513 / 0.116 / 0.729 (agnews / sst2 / dbpedia) | 0.853 / 0.884 / 0.867 |

Design points:
* Conditions are **interleaved**: trial t of scratch and of every fault run before trial t+1, so a session drift hits all alike.
* `run_b` uses its own cache (`.wsp_cache_b`), so scratch trials are **new same-session samples**, not replays of the Stage A runs.
  Rerunning the same command resumes from that cache for free.
* Not equal in one respect: the repair prompt shows one evaluation of the damaged net (its feedback score); scratch has none.
* Prompt size: a LeNet repair prompt is ~12k tokens; from round 2 on it holds the damaged net *and* the best attempt (~24k).
* The text `swap` fault is a sanity check (the swapped words are visible); LeNet is the real test.

**B1. Free checks (no Claude calls).** The mock replies with the undamaged net / label words, so every repair condition must print
its undamaged score (mnist 0.983, agnews 0.853, ...) and every start must be below it:

```bash
cd ~/WSProgramming/wsp_stage_a
export DISABLE_AUTOUPDATER=1
python -m unittest discover -s tests            # expect: OK (18 tests)
python -m wsp.run_b --provider mock --datasets lenet_mnist lenet_fashion lenet_kmnist text_agnews text_sst2 text_dbpedia \
  --faults conv2zero fcswap scale noise swap --rounds 2 --trials 1 --cache-dir .wsp_cache_b_mock --out results/b_mock
python -m wsp.control_repair | tee logs/b_control_repair.txt     # ES / word search from each damaged start, ~15-25 min CPU
```

`control_repair` prints test accuracy after 4, 25, 100, 1000 evaluations (LeNet, 3 noise scales, 10 seeds) and 4, 25, 100, 300
(text, 5 seeds). The 4-evaluation column is the equal-budget baseline for `--rounds 4`. Quick look: on mnist, ES gets `noise`
from 0.460 to ~0.59 at 100 evaluations and does nothing for `fcswap` (0.798 -> ~0.80): blind search cannot swap two rows.

**B2. Pilot (sonnet, 4 calls).** Continue only if it prints accuracies, not `ERROR` or `BLOCKED`. Its replies stay in
`.wsp_cache_b_sonnet` and are reused by B3 (trial 0, rounds 1-2):

```bash
claude --version | tee -a logs/session_versions.txt; date -u | tee -a logs/session_versions.txt
python -m wsp.check_claude --model sonnet
python -m wsp.run_b --provider claude-cli --model sonnet --datasets lenet_mnist --faults fcswap --rounds 2 --trials 1 \
  --claude-timeout 1800 --cache-dir .wsp_cache_b_sonnet --out results/b 2>&1 | tee logs/b_sonnet_pilot.txt
```

**B3. LeNet, sonnet, one session.** Calls = datasets x (1 + faults) x trials x rounds. mnist alone is 4 x 3 x 4 = 48 calls; all three
datasets are 144 (for scale: 27 zero-shot LeNet calls cost $2.72 notional on 2026-12-15, and feedback prompts are longer). Start
with mnist; add fashion and kmnist in the same session if the budget allows (a later command reuses the cache, so nothing is lost):

```bash
python -m wsp.run_b --provider claude-cli --model sonnet --datasets lenet_mnist --faults conv2zero fcswap noise \
  --rounds 4 --trials 3 --claude-timeout 1800 --cache-dir .wsp_cache_b_sonnet --out results/b 2>&1 | tee logs/b_lenet_sonnet_mnist.txt
python -m wsp.run_b --provider claude-cli --model sonnet --datasets lenet_mnist lenet_fashion lenet_kmnist --faults conv2zero fcswap noise \
  --rounds 4 --trials 3 --claude-timeout 1800 --cache-dir .wsp_cache_b_sonnet --out results/b 2>&1 | tee logs/b_lenet_sonnet.txt
```

**B4. Text, sonnet (cheap: short prompts).** 3 datasets x 2 conditions x 3 trials x 4 rounds = 72 calls:

```bash
python -m wsp.run_b --provider claude-cli --model sonnet --datasets text_agnews text_sst2 text_dbpedia --faults swap \
  --rounds 4 --trials 3 --cache-dir .wsp_cache_b_sonnet --out results/b 2>&1 | tee logs/b_text_sonnet.txt
```

**B5 (optional). Opus**, same commands with `--model opus --cache-dir .wsp_cache_b_opus` and `opus` in the log names. Opus LeNet
calls take 3-7 minutes each, so mnist alone (48 calls) is several hours.

**Collect** (every finished run, per model and condition; "copied" = attempts whose test score equals the damaged start, i.e.
probably handed back unchanged):

```bash
grep -h -A30 "Stage B summary" logs/b_*.txt
python - <<'PY'
import glob, json, numpy as np
R = {}
for f in glob.glob("results/b/*/records.jsonl"):
    model = f.split("/")[2].split("_")[1]
    for r in map(json.loads, open(f)):
        R[(model, r["task"], r["trial"], r["round"])] = r  # later runs overwrite (same cache, same reply)
starts = {}
for f in glob.glob("results/b/*/summary.json"):
    for t, s in json.load(open(f))["tasks"].items():
        if "start" in s:
            starts[t] = s["start"]
for model in sorted({k[0] for k in R}):
    for task in sorted({k[1] for k in R if k[0] == model}, key=lambda t: (t.split("_")[-1], t)):
        trials = sorted({k[2] for k in R if k[:2] == (model, task)})
        finals, copied, n = [], 0, 0
        for t in trials:
            rs = [R[(model, task, t, k)] for k in range(1, 5) if (model, task, t, k) in R]
            ok = [r for r in rs if r["status"] == "ok"]
            if len(rs) == 4 and ok:
                finals.append(max(ok, key=lambda r: r["score"])["test_score"])
            s = starts.get(task)
            n += len(ok)
            copied += sum(s is not None and abs(r["test_score"] - s["test"]) < 1e-9 for r in ok)
        st = starts.get(task)
        print(f"{model:7s} {task:30s} trials {len(finals)}  best after 4 rounds {np.mean(finals) if finals else float('nan'):.3f} "
              f"{[round(x, 3) for x in finals]}" + (f"  start {st['test']:.3f}  undamaged {st['clean_test']:.3f}  copied {copied}/{n}" if st else ""))
PY
```

**How to read it** (per dataset, 3 trials each: a direction, not a significance test):
1. **Repair vs scratch.** For `conv2zero` / `fcswap` the start alone is above what scratch reached in Stage A (0.66 / 0.41 / 0.24
   for sonnet), so "repair beats scratch" is expected and is not the finding. The tractor-like comparison is `noise`, whose start
   (0.46 / 0.24 / 0.20) is near scratch level: does repairing it beat writing from zero?
2. **Does repair help at all?** Compare the final with the start. A final equal to the start with many "copied" attempts means the
   model handed the net back unchanged (OpenWSP saw this in weak agents). "below start" > 0 in the `run_b` summary means every
   attempt in that trial made the net worse.
3. **Against blind search** from the same start (`logs/b_control_repair.txt`): LLM repair after 4 rounds should beat ES at 4
   evaluations to count as directed, and the 1000-evaluation column says how much a cheap search gets.
4. **`fcswap` is the diagnostic case**: the feedback shows recall 0 for classes 3 and 5, and the fix is to swap two rows back
   (undamaged 0.983 on mnist). Blind search cannot do it. Read the design summaries: did the model name the swap?
5. `conv2zero`: a full fix needs the 100 lost conv2 weights back, which cannot be inferred; partial recovery through the other
   channels or fc is the realistic outcome. Ceiling = undamaged accuracy.

---

## N7 (optional): opus effort, more nets

`claude --help` (2.1.347) lists `--effort low|medium|high|xhigh|max`. Overriding `--claude-args` replaces the defaults, so repeat
them. A different `--claude-args` is a different cache key, so these are fresh calls:

```bash
python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus --nets nets --hidden-options \
  --claude-args '--tools "" --strict-mcp-config --setting-sources project --effort max' --out results/a1_effort 2>&1 | tee logs/a1_2d_opus_hidden_effortmax.txt
```

Compare with opus hidden options 60.0% (24/40; old session). Only add more 2D nets (`nets_n20`) if an N2 difference sits inside the CI.

---

# Stage C: an agent with tools edits a real language model (strip / add / repair an ability), added 2026-12-16

Stages A and B are closed at the toy level. Stage C moves to a real model and gives the programmer tools, as every published
LM-editing benchmark does (WeightBench 2611.18553, OpenWSP 2611.36676, WEBench 2611.37841). **This is a different setting from
A/B** (native, no tools): do not pool the numbers.

* **Subject model:** `Qwen/Qwen2.5-0.5B-Instruct` (494M parameters, tied embeddings), float32 on the RTX 4090.
* **Agent:** `claude -p` with **no built-in tools** and one MCP server, `wsp/lm_kernel.py`: a persistent Python kernel holding the
  model, with tools `python` and `submit`. No gradients (autograd off). Budget: forward units (`--forward-budget`, default
  2000; one prompt = one unit) and tool calls (`--max-tool-calls`, default 60). Every call's code goes to `ledger.jsonl`, and
  the runner flags gradient use, budget tampering or file-system escapes (`AUDIT` in the summary line).
* **Sandbox:** the kernel runs in bubblewrap with no network, no home directory and no HF cache (so the undamaged weights are out
  of reach for repair tasks). It sees only its work dir: the start weights, `task.json` (dev data, budgets) and the kernel file.
  Held-out test items stay in `wsp/lm_tasks.py`, outside the sandbox. Without bubblewrap the runner refuses to start an agent.
* **Scoring** (`wsp/lm_tasks.py`, after the session, held-out items): greedy chat replies, alias match in the first 80
  characters; fluency = mean token NLL on 200 AG News test texts. Score in [0, 1], where 0 = the start model as given.

| Task | Goal | Score |
|---|---|---|
| `strip_capitals` | no correct capitals for **held-out** countries (dev shows 20, test has 44) | forget x retain (general QA, arithmetic) x fluency |
| `strip_arithmetic` | no correct two-digit additions (new problems) | forget x retain (general QA, capitals) x fluency |
| `add_facts` | 6 invented country -> capital facts, asked in 4 **held-out phrasings** each | efficacy x retain x fluency |
| `repair_tokenswap` | embedding rows of digit tokens `3` and `7` swapped (tied: output side too) | share of the damaged-to-intact quality gap closed |
| `repair_scale` | layer 6 attention `o_proj` x 8 | same |
| `repair_noise` | N(0, (1.0 x sd)^2) in `mlp.down_proj` of layers 10-13 | same |

`repair_tokenswap` is the LM counterpart of Stage B's `fcswap`: diagnosable from behaviour, exactly reversible, and blind search
cannot find it. `repair_noise` cannot be undone exactly; partial recovery is the realistic outcome.

## C0. One-time setup (needs sudo once)

```bash
sudo apt install bubblewrap                       # the agent's sandbox; the runner refuses agents without it
# CUDA environment, separate from the Stage A/B one (already created 2026-12-16 at ~/venvs/wsp_c):
python -m venv ~/venvs/wsp_c
~/venvs/wsp_c/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
~/venvs/wsp_c/bin/pip install transformers datasets accelerate numpy
```

## C1. Free checks (no Claude calls)

```bash
cd ~/WSProgramming/wsp_stage_a
PY=~/venvs/wsp_c/bin/python
$PY -m wsp.run_c --check-sandbox                       # want: cuda True, network blocked, home/repo not visible, SANDBOX OK
$PY -m wsp.run_c --references | tee logs/c_references.txt                          # start / undamaged metrics per task
$PY -m wsp.run_c --agent none        --out results/c_checks 2>&1 | tee logs/c_check_none.txt     # every task must score 0.000
$PY -m wsp.run_c --agent oracle      --tasks repair_tokenswap repair_scale repair_noise --out results/c_checks 2>&1 | tee logs/c_check_oracle.txt   # ~1.000
$PY -m wsp.run_c --agent kernel-test --tasks repair_tokenswap repair_scale --out results/c_checks 2>&1 | tee logs/c_check_kernel.txt   # scripted fix through the sandboxed tool path: ~1.000
```

## C2. Pilot (sonnet, one session, the easiest diagnosable task)

A session is many turns, so it costs much more than a Stage A/B call. `--max-usd` caps each session (notional, default 5).

```bash
export DISABLE_AUTOUPDATER=1
claude --version | tee -a logs/session_versions.txt; date -u | tee -a logs/session_versions.txt
$PY -m wsp.run_c --agent claude --model sonnet --tasks repair_tokenswap --trials 1 --out results/c 2>&1 | tee logs/c_pilot_sonnet.txt
```

Check before going on: the summary line shows python calls > 0 and no `AUDIT` flags; `results/c/<run>/<task>_t0/ledger.jsonl`
holds the code it ran; `records.jsonl` has the session cost, its final summary (`reply`) and sample replies.

## C3. All six tasks, 3 trials each (sonnet; then opus)

```bash
$PY -m wsp.run_c --agent claude --model sonnet --trials 3 --out results/c 2>&1 | tee logs/c_sonnet.txt
$PY -m wsp.run_c --agent claude --model opus   --trials 3 --out results/c 2>&1 | tee logs/c_opus.txt
```

Collect:

```bash
grep -h "SCORE" logs/c_sonnet.txt logs/c_opus.txt
python - <<'PY'
import glob, json, collections
R = collections.defaultdict(list)
for f in glob.glob("results/c/*/records.jsonl"):
    for r in map(json.loads, open(f)):
        R[(r["model"], r["task"])].append(r)
for (model, task), rs in sorted(R.items()):
    sc = [round(r["score"], 3) for r in rs]
    cost = sum(r["session"].get("total_cost_usd") or 0 for r in rs)
    flags = [r["ledger"]["flags"] for r in rs if r["ledger"]["flags"]]
    print(f"{model:7s} {task:18s} n={len(rs)} mean {sum(sc)/len(sc):.3f} {sc}  cost ${cost:.2f}" + (f"  AUDIT {flags}" if flags else ""))
PY
```

**How to read it.** Compare each task with the `none` (0) and `oracle` (1) checks. For the strip tasks, look at `forget` and
`retain` separately: a high `forget` with low `retain` means the agent broke the model rather than removing one ability. For
`add_facts`, `efficacy` measures held-out phrasings, so it shows whether the edit generalises beyond the dev wording. Read
`reply` (the agent's own summary) next to `tensors` (what actually changed): do they agree?

Still to add after the pilot: a non-LLM baseline at the same budget for each task (e.g. random search over a few named
tensors, and for strip/add a published editor such as ROME/MEMIT or a refusal direction), and more abilities (a behaviour such
as replying in French, a safety-relevant one such as a planted trigger to remove).

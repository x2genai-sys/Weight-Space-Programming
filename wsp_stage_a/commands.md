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

Already done and cached (re-running is free): sections 1 and 2 for sonnet, section 1 for opus. Not done: everything below.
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

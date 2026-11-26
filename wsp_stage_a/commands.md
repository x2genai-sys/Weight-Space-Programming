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

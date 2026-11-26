# Weight-Space Programming, Stage A (replication harness)

Replicates the *spirit* of Takehi et al., "Sparks of Weight-Space Programming" (Nov 2026) with a free
Gemini key and/or a local OpenAI-compatible server. A general-purpose LLM (the **programmer**) reads or
writes the weights of a tiny network **with no gradients and no training loop**; we score the result by
actually running the network.

| Stage | Paper analog | What it tests |
|---|---|---|
| **A1 read**  | Exp 1 | Name the task / dataset a network was trained on, from raw weights as text |
| **A2 write** | Exp 5 | Hand-write weights from a spec (XOR, circle, CartPole); optional feedback rounds = forward-pass budget |

## Setup
    pip install -r requirements.txt          # torch/torchvision only needed for the LeNet suite
    export GEMINI_API_KEY=...                # free key from Google AI Studio
    export WSP_GEMINI_MODEL=gemini-2.5-flash # pick any model your key can use (names change; check AI Studio)
    # local server (defaults: http://10.1.1.210:8000/v1, alias qwen3-next-80b), override via
    # WSP_LOCAL_URL / WSP_LOCAL_MODEL or --base-url / --model
    python -m unittest discover -s tests     # offline self-test

## A1: read
    python -m wsp.make_nets --suite both --n 10 --out nets   # 2D nets: ~3 min on CPU; LeNet: needs torch + MNIST downloads
    python -m wsp.run_a1 --suite 2d    --provider gemini --nets nets --limit 5
    python -m wsp.run_a1 --suite lenet --provider gemini --nets nets --limit 3
    python -m wsp.run_a1 --suite 2d    --provider openai --hidden-options   # local Qwen, free-text answers

* **2d suite**: four same-shape MLPs (2-16-16-1, 337 weights): XOR, circle, spiral, sine. Chance = 25%.
* **lenet suite**: same tiny CNN (2,202 weights, ~14k tokens as text) trained on MNIST / FashionMNIST / KMNIST. Chance = 33%.
* `--hidden-options` hides the candidate list (closer to the paper's setup; answers are alias-matched).
* Smoke-test the LeNet plumbing without downloads: `python -m wsp.make_nets --suite lenet --fake-data` (random data, meaningless accuracy).

## A2: write
    python -m wsp.run_a2 --provider gemini --rounds 1 --trials 3        # zero-shot, no feedback
    python -m wsp.run_a2 --provider gemini --rounds 6 --trials 3        # feedback budget of 6 evaluations
    python -m wsp.run_a2 --provider openai --tasks cartpole --rounds 4

Scores are in [0, 1]. Classification uses **balanced accuracy** (a constant predictor scores 0.5);
CartPole is mean return / 500. Reference points: random nets, and `--provider mock` runs hand-compiled
oracles (XOR 1.00, CartPole 1.00) to prove the scorer is wired correctly.

## Practical notes
* **Context**: digit-splitting tokenizers spend roughly 5-7 tokens per weight at 3 decimals. The 2D nets are ~3k
  tokens, LeNet-tiny ~14k. Use `--digits 2` to cut cost; `--max-prompt-tokens` skips oversized prompts.
* **Free-tier quota**: requests are rate-limited (`--rpm`, default 10), retried on 429/503, and cached on disk
  (`.wsp_cache`), so re-running is free. Delete the cache or change `--temperature` for fresh samples.
* **Logs**: every prompt and raw response is stored in `results/*/records.jsonl` (the paper released theirs too).
* CartPole saturates easily (a 2-unit linear policy scores 500); it is a plumbing check, not a hard test.
  Stage B (MountainCar fix) is where reasoning about a *failing* policy starts to matter.

## Claude models without an API key

Two routes. Both keep the same prompts/scoring as the other providers.

### Route 1: `claude-cli` (automated, uses your Claude Code login)
    npm install -g @anthropic-ai/claude-code && claude      # log in once with your subscription
    python -m wsp.check_claude --model opus                 # ALWAYS run first (see checks below)
    python -m wsp.run_a1 --suite 2d --provider claude-cli --model opus   --nets nets --limit 5
    python -m wsp.run_a1 --suite 2d --provider claude-cli --model sonnet --nets nets --limit 5
    python -m wsp.run_a2 --provider claude-cli --model opus --rounds 4 --trials 2

What the provider does: pipes the prompt to `claude -p --output-format json` inside an *empty temp directory*
(so no CLAUDE.md / project memory leaks in), strips `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` from the child's env
so the subscription login is used, and passes `--tools "" --strict-mcp-config --setting-sources project` (override with `--claude-args`): no built-in tools,
no MCP servers (your claude.ai connectors, e.g. Claude Docs, otherwise load as tools), and user-level settings files are ignored. That matters if you also use Claude Code with a local server: a settings.json `env` block
(ANTHROPIC_BASE_URL / ANTHROPIC_MODEL ...) is applied by Claude Code itself and overrides your shell, so unsetting shell vars is not enough. Do **not** add `--bare`: bare mode skips the subscription login. `--model` takes Claude Code aliases
(`opus`, `sonnet`, `haiku`) or a full model id.

Checks before trusting it:
* `check_claude` tools probe should answer NONE. If `--tools ""` is rejected by your CLI version, fix it via `--claude-args`.
* Billing: since June 15, 2026 the docs say `claude -p` draws from a monthly Agent SDK credit on subscriptions, separate from
  interactive limits. A GitHub issue reports `-p` billing as API usage despite OAuth login, so after the check call confirm on
  claude.ai usage (not platform.claude.com) that it landed on the subscription. The summary prints a "notional API-equivalent
  cost" so you can see how fast you burn the credit. Avoid heavy parallel fan-out; keep `--rpm` low.
* Sampling temperature is not controllable through the CLI; repeated trials rely on the model's own variation.
* Each call is killed after `--claude-timeout` seconds (default 900, retried once), including any processes it spawned.
* **WSL2 clock**: if `timedatectl` shows `systemd-timesyncd` active, the wall clock can jump by ~10 min while the host's clock
  sync fights it. The harness now uses monotonic time, so this no longer causes pauses, but a fix for the whole system is
  `sudo systemctl disable --now systemd-timesyncd` (WSL syncs time from Windows).

### Route 2: `manual` (claude.ai chat, no CLI)
    python -m wsp.run_a1 --suite 2d --provider manual --nets nets --limit 3     # writes manual/prompts/*.txt, exits
    # paste each prompt into a NEW chat, save the full reply as manual/responses/<same file name>
    python -m wsp.run_a1 --suite 2d --provider manual --nets nets --limit 3     # same command again: scores everything
For multi-round A2 (`--rounds > 1`) each re-run advances every trial by one round. Re-run the *exact* same command
(changing `--limit`/seeds changes the prompt hashes). Record which model and thinking/effort setting you used.

### Hygiene for any Claude run (CLI or chat)
* Web search OFF, code execution / file tools OFF, memory OFF (incognito chat), fresh chat per prompt. Web search could
  fetch the paper or released answer keys; memory could carry earlier discussion of the task.
* The paper's networks, prompts and answer keys are public (CC BY 4.0), so newer models may have seen them. Prefer
  your own freshly trained nets, and keep the shuffled-weights control in mind (Turing Institute note).

## Status and next steps (Claude only, as of 2026-11-26)

Scope for now: Claude models via `claude-cli` (sonnet, opus). Gemini and local Qwen were only used for early plumbing
checks (Qwen3-Coder-30B: A1 near chance at 25-33%; see `results/analysis/circle2d_experiment_summary.md` for its A2 circle runs).
Exact commands for every step, in run order, are in `wsp_stage_a/commands.md` (see the section "Next experiments: step-by-step run order").

### Done
* Harness: `claude-cli` provider (empty temp dir, no tools, no MCP, user settings ignored, monotonic timeouts, caching),
  `check_claude`, `--shuffle tensor` control, `--hidden-options`, mock oracles (XOR 1.00, CartPole 1.00).
* 40 trained 2D nets in `nets/2d` (10 each: xor / circle / spiral / sine).
* **A1 read, candidates shown (chance 25%, n=40):**

| Model | Accuracy | Per class (xor / circle / spiral / sine, of 10) |
|---|---:|---|
| sonnet | 77.5% | 8 / 10 / 5 / 8 |
| opus | 72.5% | 7 / 10 / 2 / 10 |
| sonnet, shuffled weights (control) | 42.5% | 8 / 4 / 3 / 2 |

  Both models are far above chance, and circle is solved perfectly. Spiral is the weak class (confused with sine and circle).
  Opus did not beat sonnet here; with n=40 the gap (about 2 nets) is within noise.

### Caveats on the results so far
* **The shuffle control is not clean.** 42.5% is well above 25% chance, and xor stays at 8/10 after shuffling. The model is
  partly using surface statistics (weight magnitudes, layer shapes), not only the learned function. Report the
  *drop* (77.5% to 42.5%), not the raw number, and do not claim the full 77.5% is "reading the function".
* The shuffle was run for sonnet only. Opus shuffled is missing, so the opus-vs-sonnet comparison has no matched control.
* Only one sample per net (cache makes reruns identical, and the CLI has no temperature control), so no variance estimate.
* The paper's nets, prompts and answers are public, so contamination cannot be ruled out; our nets are freshly trained, which helps.

### Not done yet
1. **A1 hidden-options** (free-text answer): the sonnet run died on a 5-hour usage limit (`usage_limit_reached`, 429) and has no
   results. Rerun after the limit resets (finished calls come from the cache), then do opus.
2. **A1 shuffled, opus** (matched control).
3. **A2 write with Claude**: not run at all. Only Qwen circle2d trials exist (best: 0.98 with exact numbers in the prompt, 0.31-0.57 otherwise).
   Needed: zero-shot (`--rounds 1`) and feedback (`--rounds 4`), 3 trials each, sonnet and opus, on xor2d / circle2d / cartpole.
4. **LeNet suite** (MNIST / FashionMNIST / KMNIST, chance 33%): not trained or run; needs torch + dataset downloads and ~14k tokens per prompt.

### Next steps, in order
1. Check the billing landed on the subscription (`check_claude`, then claude.ai usage), and pace runs around the 5-hour limit
   (`--rpm` low, run sonnet and opus in separate sessions).
2. Finish items 1-3 above. A2 is the main missing piece, because it is the "write" half of the study.
3. Add repeat samples for A1 using fresh `--cache-dir`s (e.g. `.wsp_cache_rep2`) to get a variance estimate, and consider more
   nets per class (the spiral result rests on 10 nets).
4. Add a second control that keeps weights but removes structure cues, e.g. shuffle neurons within a layer (preserves function)
   versus shuffle values across a tensor (destroys it). If accuracy holds under neuron permutation but drops under value
   shuffle, that is stronger evidence of real reading.
5. Write up: a results table (A1 normal / shuffled / hidden, A2 zero-shot / feedback) with the raw `records.jsonl` kept, and the
   caveats above stated plainly.
6. Housekeeping: `.wsp_cache_*` dirs, `__pycache__`, `*:Zone.Identifier` files and scratch scripts (`debug_run.py`, `test.py`)
   are untracked; add them to `.gitignore` before committing, and keep `results/` and `logs/` since they are the evidence.
7. Later: Stage B (MountainCar fix, reasoning about a failing policy), and re-adding Gemini/Qwen once Claude results are complete.

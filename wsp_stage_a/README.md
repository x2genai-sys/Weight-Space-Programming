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

## Status and next steps (Claude only, as of 2026-12-01)

Scope for now: Claude models via `claude-cli` (sonnet, opus). Gemini and local Qwen were only used for early plumbing
checks (Qwen3-Coder-30B: A1 near chance at 25-33%; see `results/analysis/circle2d_experiment_summary.md` for its A2 circle runs).
Exact commands for every step, in run order, are in `wsp_stage_a/commands.md` (see the section "Next experiments: step-by-step run order").

### Done
* Harness: `claude-cli` provider (empty temp dir, no tools, no MCP, user settings ignored, monotonic timeouts, caching),
  `check_claude`, `--shuffle tensor` control, `--hidden-options`, mock oracles (XOR 1.00, CartPole 1.00).
* 40 trained 2D nets in `nets/2d` (10 each: xor / circle / spiral / sine); 15 trained LeNets in `nets/lenet` (5 per dataset, 3 epochs).

### A1 read, 2D suite (chance 25%, n=40, 95% CI roughly +/-0.14)

| Model | Candidates shown | Shuffled weights (control) | Drop | Hidden options (free text) |
|---|---:|---:|---:|---:|
| sonnet | 77.5% (31/40) | 42.5% (17/40) | 35 pts | 57.5% (23/40) |
| opus | 72.5% (29/40) | 22.5% (9/40) | 50 pts | 60.0% (24/40) |

Per class (xor / circle / spiral / sine, of 10):

| Run | xor | circle | spiral | sine |
|---|---:|---:|---:|---:|
| sonnet shown | 8 | 10 | 5 | 8 |
| opus shown | 7 | 10 | 2 | 10 |
| sonnet shuffled | 8 | 4 | 3 | 2 |
| opus shuffled | 2 | 0 | 5 | 2 |
| sonnet hidden | 9 | 10 | 4 | 0 |
| opus hidden | 8 | 10 | 5 | 1 |

* Both models are far above chance on real weights, and circle is solved 10/10 by both in every setting.
* **Opus shuffled falls to chance (22.5%)**, so opus is reading the learned weights, not value statistics. It mostly guesses
  "spiral" when structure is destroyed (23 of 40 answers).
* **Sonnet shuffled stays at 42.5%**, mostly from xor (8/10 survives shuffling), so sonnet partly uses surface cues.
* Opus is not better than sonnet on normal weights (2 nets apart, within noise), but it is cleaner under the control.
* **Hidden options: both models drop about 15-20 points (to 57.5% / 60%), still well above chance.** The earlier worry about an
  alias-matching gap is resolved: all 18 unparsable answers (sonnet 10, opus 8) are not parser failures. The model answered
  "two moons" (a task that is not in the candidate list), 15 of them for sine nets and 3 for spiral. The sine boundary looks like
  two interleaved crescents, so this is a plausible wrong answer, not noise. Sine goes from 8-10/10 with options shown to 0-1/10
  without, i.e. sine was only found by elimination. If "two moons" is counted as a sine-class near-miss, hidden accuracy would be
  roughly 75% / 77%, but we report the strict numbers.

### A1 read, LeNet suite (chance 33%, sonnet only, 3 nets per dataset, n=9)

| Run | Accuracy | Predictions (mnist / fashion / kmnist) |
|---|---:|---|
| sonnet normal | 33.3% (3/9, CI 0.12-0.65) | 2 / 7 / 0 |
| sonnet shuffled | 33.3% (3/9, CI 0.12-0.65) | 3 / 6 / 0 |

Result: **indistinguishable from chance, and unchanged by shuffling**, so there is no evidence that sonnet reads dataset identity
from these weights. Opus was not run on LeNet. Cost was about $0.58 per run.

**Why LeNet did not work (analysis).** The numbers are from `logs/a1_lenet_sonnet*.txt`, the replies in
`results/a1_claude/lenet_claude-cli_sonnet_1796112311/records.jsonl`, and the trained nets.
1. *The model guessed from a stereotype and the stereotype is wrong for these nets.* Seven of nine answers were fashion-mnist and
   kmnist was never predicted. In every reply the reasoning is "smooth, blob-like, mostly-positive filters mean large filled
   garments; thin mixed-sign stroke filters mean digits". But the tiny net (4 conv1 filters, 3 epochs) learns smooth filters on
   all three datasets. All 3 kmnist nets were called fashion-mnist, because kmnist's conv1 filters are the most positive and
   blob-like (kernel sums up to +6; mean |w| 0.27-0.30, versus 0.20-0.21 for fashion and 0.24-0.27 for mnist). The cue the
   model used points the wrong way, and the cue that does vary (weight magnitude, lowest for fashion) was never quantified.
2. *The 2D tasks have a geometric answer; these do not.* In the 2D nets the weights encode a decision boundary whose shape
   (radial, periodic, spiral) can be inferred and matched to a name. Here the answer would require simulating 5x5 convolutions on
   unseen 28x28 images and recognising stroke statistics, which the model cannot do in text without running code. It can only
   pattern-match filter shapes, and that is a weak signal. The datasets also share the 10-class output, so the fc layer carries no
   label information.
3. *Small, under-trained targets.* About 2.2k weights and 3 epochs give 97.5% (mnist) but only about 80-83% (fashion, kmnist).
   Several filters are near-generic, and the model itself said "evidence is weak" in nearly every reply.
4. *Long, undifferentiated context.* ~14.5k tokens of 3-decimal numbers, mostly conv2 (1,600 weights) and fc (1,280), where
   the model found nothing concrete. Its cited evidence is almost all from the 100 conv1 weights.
5. *Miscalibrated confidence.* Reported confidence was 0.4-0.62 on all answers, wrong ones included (the highest, 0.62, was a
   wrong kmnist call), so confidence does not separate hits from misses.
6. *The shuffle control tells the same story.* Shuffled score equals normal score (3/9 each), which is what you would expect
   if the 3/9 came from a prior toward "fashion-mnist" and not from the weights. By contrast the 2D suite showed a 35-50 point drop.

Caveats: n=9 gives a CI of 0.12-0.65, so this does not prove the model can never do it, only that nothing detectable shows up
here. These reasons (especially 1 and 2) are read from the model's replies and the weight statistics, not tested by ablation.

### A2 write (Claude, 3 trials per task, score in [0,1]; random nets: xor 0.46, circle 0.50, cartpole 0.08)

| Model | Rounds | xor2d | circle2d | cartpole | Cost (notional) |
|---|---:|---:|---:|---:|---:|
| sonnet | 1 (zero-shot) | 1.00 | 0.99 | 1.00 | $0.19 |
| opus | 1 (zero-shot) | 1.00 | 0.99 | 1.00 | $0.40 |
| sonnet | 4 (feedback, by round) | 1.00 / 1.00 / 1.00 / 1.00 | 0.99 / 1.00 / 1.00 / 1.00 | 1.00 x4 | $0.68 |

* Both models hand-write working weights zero-shot on all three tasks, far above the random baselines. Feedback adds only 0.01 on
  circle. This is a ceiling effect: **these three tasks are too easy to separate the models or show a benefit from feedback**,
  and cartpole in particular is a plumbing check (a 2-unit linear policy scores 500). Harder tasks are needed (Stage B).
* The mock oracle (`results/a2_mock`) reproduces XOR 1.00 and CartPole 1.00, so the scorer is wired correctly.
* Opus `--rounds 4` was not run (no point until the tasks are harder).

### Caveats on the results so far
* The sonnet shuffle control on 2D is not clean (see above); report the drop, not the raw number. The opus control is clean.
* Only one sample per net (cache makes reruns identical, and the CLI has no temperature control), so no variance estimate.
  Several runs in `results/a1_claude` are repeats of the same cached command and give identical numbers.
* The paper's nets, prompts and answers are public, so contamination cannot be ruled out; our nets are freshly trained, which helps.
* Notional cost: opus 2D hidden $6.96, opus 2D shuffled $5.52, LeNet sonnet about $0.58 per run.

### Not done yet
1. **A1 repeats** with fresh cache dirs for a variance estimate.
2. **LeNet**: only sonnet, 9 of 15 nets, 3 samples per class. Needed to confirm the null: all 15 nets, opus, and `--digits 2`.
3. **A2 on harder tasks** (ceiling reached), then opus with feedback rounds.
4. **Neuron-permutation control** for A1 (not implemented yet).

### Next steps, in order
1. Decide whether LeNet is worth more budget. Cheap test of the "stereotype" explanation: run all 15 nets with opus and look at
   whether kmnist is ever predicted. A no-LLM baseline (leave-one-out nearest centroid on 8 weight statistics, `commands.md` step 8) already scores 9/15 = 60% (chance 33%), so some signal exists in simple statistics that sonnet did not use.
2. Make A2 discriminating: a harder write task (e.g. spiral or MountainCar, Stage B), where zero-shot is not at 1.00.
3. Add repeat samples for A1 using fresh `--cache-dir`s (e.g. `.wsp_cache_rep2`) and consider more nets per class (the spiral
   result rests on 10 nets).
4. Add the function-preserving neuron-permutation control (shuffle hidden units within a layer, with matching next-layer
   columns) versus the value shuffle that destroys the function.
5. Write up: the tables above with raw `records.jsonl` kept, and the caveats stated plainly.
6. Housekeeping: `.wsp_cache*/`, `__pycache__`, `*:Zone.Identifier`, `data/` and scratch scripts (`debug_run.py`, `test.py`)
   are untracked; add them to `.gitignore` before committing, and keep `results/` and `logs/` since they are the evidence.
7. Later: Stage B (MountainCar fix), and re-adding Gemini/Qwen once Claude results are complete.

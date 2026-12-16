# Weight-Space Programming, Stage A (replication harness)

Replicates the *spirit* of Takehi et al., "Sparks of Weight-Space Programming" (Nov 2026) with a free
Gemini key and/or a local OpenAI-compatible server. A general-purpose LLM (the **programmer**) reads or
writes the weights of a tiny network **with no gradients and no training loop**; we score the result by
actually running the network.

| Stage | Paper analog | What it tests |
|---|---|---|
| **A1 read**  | Exp 1 | Name the task / dataset a network was trained on, from raw weights as text |
| **A2 write** | Exp 5 | Hand-write weights from a spec (2D tasks, CartPole, a tiny CNN, the output layer on a small language model); optional feedback rounds = forward-pass budget |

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
* **tab suite** (added 2026-12-15): same-shape MLPs (8-16-16-1) with 8 *named* inputs (age, income, debt, ...), four credit-style
  tasks that use different inputs (`wsp/datatab.py`). `python -m wsp.make_nets --suite tab --n 10 --out nets_tab` (~1 min).
  `--input-names real|hidden|permuted` tests whether reading depends on the meaning of the inputs. Chance = 25%.
* Controls: `--shuffle tensor` (permute each tensor's entries), `--shuffle neuron` (C1: permute hidden units consistently, same
  function), `--shuffle readout` (C2: permute the last layer's columns, same values, different function; each record's `computes`
  field says which task the rewired net now matches). C1/C2 work for the MLP suites (2d, tab).
* Free no-LLM readers for comparison: `python -m wsp.baseline_read --suite 2d|tab`.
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

## Status and next steps (Claude only, as of 2026-12-15, evening; results up to the N1 checks frozen at git tag `stage-a-freeze-2026-12-15`)

Scope for now: Claude models via `claude-cli` (sonnet, opus). Gemini and local Qwen were only used for early plumbing
checks (Qwen3-Coder-30B: A1 near chance at 25-33%; see `results/analysis/circle2d_experiment_summary.md` for its A2 circle runs).
Exact commands for every step, in run order, are in `wsp_stage_a/commands.md`; the current plan is its last section, "Next experiments after the 2026-12-15 results".

### Done
* Harness: `claude-cli` provider (empty temp dir, no tools, no MCP, user settings ignored, monotonic timeouts, caching),
  `check_claude`, `--shuffle tensor` control, `--hidden-options`, mock oracles (XOR 1.00, CartPole 1.00).
* 40 trained 2D nets in `nets/2d` (10 each: xor / circle / spiral / sine); 15 trained LeNets in `nets/lenet` (5 per dataset, 3 epochs) and 15 better-trained LeNets in `nets_lenet_e10` (10 epochs).
* LeNet fixes 1-3 (commands steps 15-19) have been run: 10-epoch nets, `--view scaled`, binary tasks via `--classes`.
* A2: 2D/CartPole, harder 2D, LeNet (4 rounds, noise control, resampling control) and T5 output layer (both models, 4 rounds).
* Added 2026-12-15 for the next block: provenance per call (model id, CLI version, time), `run_a2 --first-trial`, A1 controls
  `--shuffle neuron` (C1) and `--shuffle readout` (C2), the named-input `tab` suite (`nets_tab/`, `--input-names`),
  `wsp/baseline_read.py` and `wsp/control_text_search.py`.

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
* **No-LLM reader (added 2026-12-15, `logs/a1_baseline_read_2d.txt`)**: a leave-one-out nearest centroid on per-tensor value
  statistics (mean, sd, mean |w|, max |w|, share > 0, 5 quantiles per tensor) names **40/40** nets. These statistics are
  *identical* in the tensor-shuffled control, so a reader that used only them would also score ~100% on shuffled nets. Opus falls
  to 22.5% there, so opus is not reading value statistics; it needs the structure. Sonnet's 42.5% leaves room for partial use.
  It also means the shuffled control cannot show *how* a model reads; the C1/C2 controls in "Next experiments" can.
* **Hidden options: both models drop about 15-20 points (to 57.5% / 60%), still well above chance.** The earlier worry about an
  alias-matching gap is resolved: all 18 unparsable answers (sonnet 10, opus 8) are not parser failures. The model answered
  "two moons" (a task that is not in the candidate list), 15 of them for sine nets and 3 for spiral. The sine boundary looks like
  two interleaved crescents, so this is a plausible wrong answer, not noise. Sine goes from 8-10/10 with options shown to 0-1/10
  without, i.e. sine was only found by elimination. If "two moons" is counted as a sine-class near-miss, hidden accuracy would be
  roughly 75% / 77%, but we report the strict numbers.

### A1 read, 2D: C1 and C2 controls (step N2, run 2026-12-15; sonnet complete, opus partial)

All conditions in one session with a fresh cache (`.wsp_cache_n2_<model>`), CLI 2.1.347; every sonnet record shows
`claude-sonnet-5-5`. `results/a1_n2`, `logs/a1n2_2d_*.txt`. Candidates shown, chance 25%, n=40.

| sonnet, 2026-12-15 | Accuracy (95% CI) | xor / circle / spiral / sine (of 10) | Cost |
|---|---:|---|---:|
| real weights | 62.5% (25/40, 0.47-0.76) | 5 / 10 / 0 / 10 | $1.20 |
| C1, hidden units permuted (same function) | 70.0% (28/40, 0.55-0.82) | 5 / 10 / 5 / 8 | $1.20 |
| C2, readout columns permuted (different function), vs original label | 65.0% (26/40, 0.50-0.78) | 6 / 9 / 4 / 7 | $1.18 |

What the C2 nets compute (balanced accuracy of each rewired net against all four tasks, the `computes` field): the original
task drops to 0.46 on average (chance level). Only 7 nets still compute their own task best, 10 output a constant, 4 clearly compute
another task (≥ 0.70), and 19 compute nothing clear.

| C2 nets by what they now compute | n | sonnet names the original task | sonnet names the new task |
|---|---:|---:|---:|
| constant output (computes nothing) | 10 | 5 | - |
| clearly another task (≥ 0.70) | 4 | 1 | 2 |
| nothing clear (best < 0.70) | 19 | 15 | 3 |
| still their own task | 7 | 5 | - |

* **C1 does not hurt** (70% vs 62.5%, inside the CI): sonnet's reading does not depend on the printed order of hidden units.
* **C2 does not change sonnet's answers.** The rewired nets no longer do their task, yet sonnet names the original task as often as
  on intact nets (65% vs 62.5%), including 5 of the 10 nets whose output is now constant. So sonnet does **not** follow the function
  the network computes. It reads something C2 leaves intact: the first two layers (the hidden features of the input), plus the
  per-tensor value statistics. This matches Goworek et al.: reading weights is mostly reading the input layer.
* Sonnet on intact weights is lower than in the 2026-12-08 session (62.5% vs 77.5%, CIs overlap). Spiral went from 5/10 to 0/10
  (7 of 10 called circle). This could be noise or the same session drift seen on LeNet; it is why all three conditions were
  rerun together.
* **Opus (partial)**: the real-weights run stopped after 22 of 40 nets on CLI errors (`claude exited 1`, most likely the usage
  limit; no `records.jsonl` is written for an unfinished A1 run). From the log: 20/22 right (circle 10/10, sine 10/10, spiral 0/2;
  xor not reached). The 22 replies are cached in `.wsp_cache_n2_opus`, so rerunning the same command resumes for free.
* The decisive comparison is opus under C2, because opus fell to chance on the tensor shuffle (it needs structure). Still to run.

### A1 read, LeNet suite (chance 33%, n=15: 5 nets per dataset)

| Run | Accuracy (95% CI) | Predicted mnist / fashion / kmnist | Cost |
|---|---:|---|---:|
| sonnet normal | 26.7% (4/15, 0.11-0.52) | 3 / 12 / 0 | $0.64 |
| sonnet shuffled | 40.0% (6/15, 0.20-0.64) | 4 / 9 / 2 | $0.76 |
| sonnet normal, `--digits 2` | 20.0% (3/15, 0.07-0.45) | 5 / 10 / 0 | cached |
| opus normal | 46.7% (7/15, 0.25-0.70) | 8 / 7 / 0 | $1.97 |
| opus shuffled | 40.0% (6/15, 0.20-0.64) | 6 / 9 / 0 | $1.97 |
| no-LLM baseline (8 weight statistics, leave-one-out) | 60.0% (9/15) | n/a | free |

Per class (mnist / fashion / kmnist, of 5): sonnet 1 / 3 / 0, opus 4 / 3 / 0.

Result: **the LLM does not read dataset identity from these weights.** Every CI contains chance (33%), shuffled weights score
as well as or better than real weights for both models (sonnet 40% vs 27%, opus 40% vs 47%), and **kmnist was never identified
by either model in any normal run (0/10)**. Opus is the best at 47%, but its 7 points over the shuffled control are 1 net.
The first 9-net result (3/9) was not a fluke of small n. Shortening the prompt (`--digits 2`, ~12.7k vs ~14.6k tokens, only 13% fewer) did not help.
Opus was also more confident on its one clearly right answer (fashion_0, 0.8), but otherwise stayed at 0.4-0.6 whether right or wrong.

**Why LeNet did not work (analysis).** Evidence: `logs/a1_lenet_*.txt`, the replies in `results/a1_claude/lenet_*/records.jsonl`,
the trained nets, and the no-LLM baseline. Points 1 and 2 are read from the replies and weight statistics, not tested by ablation.
1. *The model guesses from a stereotype that is wrong for these nets.* Sonnet answered fashion-mnist for 12 of 15 nets; opus split
   mnist/fashion. The reasoning in each reply is "smooth, blob-like, mostly-positive filters mean filled garments; thin mixed-sign
   filters mean strokes". These tiny nets (4 conv1 filters, 3 epochs) learn smooth filters on all three datasets, and the kmnist
   nets have the most positive, blob-like conv1 filters (mean |w| 0.27-0.30, vs 0.20-0.21 for fashion). So the cue points the
   wrong way for kmnist. The cue that does vary (weight magnitude) is never quantified by the model.
2. *No semantic anchor on the input.* The 2D tasks have a geometric answer in weight space. In the published work, reading
   succeeds when the input layer has meaning the model can map: a labelled 10x10 game grid (Goworek et al.: 12/12 game names,
   collapsing to chance under shuffling; "reading weights is mostly reading the input layer"). Our conv1 sees unlabelled pixels, and
   the answer would require simulating convolutions on images. Even there the same authors found layout recovered but mechanics missed.
3. *Famous-dataset priors dominate when structure is weak.* Ahmed (arXiv 2611.08070) saw the same failure mode with Opus 5.5 on
   larger CNNs: KMNIST named "MNIST" at 80-85%, CIFAR-10 named even after relabelling the outputs, confident (70-85%) wrong answers on
   SAT-6, and no notice that shuffled weights were scrambled. Our result (never says kmnist, high confidence on wrong answers) matches.
4. *Under-trained, tiny targets.* About 2.2k weights, 3 epochs: 97.5% test accuracy on mnist but 79-84% on fashion and kmnist
   (`nets/lenet/*.npz` metadata), so features are generic.
5. *Long context of mostly uninformative numbers.* conv2 (1,600) and fc (1,280) weights supply no concrete evidence; replies cite conv1.
6. *The weights do contain signal.* A leave-one-out nearest-centroid on 8 simple statistics (conv1/conv2/fc mean |w|, conv1
   kernel-sum spread, biases) gets 9/15 = 60%. The LLM did not use it, and 15 nets is too few to say how robust the 60% is.

### A1 read, LeNet fixes (10-epoch nets, compact view, binary tasks; run 2026-12-02/03)

**Fix 1, better-trained nets (`nets_lenet_e10`).** Test accuracy rose to mnist 98.2-98.5%, fashion 85-87%, kmnist 84-86% (was
97.5% / 79-84% / 79-84%). The free no-LLM baseline did **not** improve: 9/15 = 60% (same as the 3-epoch nets). By the decision rule
in step 15, longer training did not make the datasets easier to tell apart from these statistics.

**Fix 2, `--view scaled` (conv kernels as integers -9..9), n=15, chance 33%.**

| Run (10-epoch nets) | Accuracy (95% CI) | Predicted mnist / fashion / kmnist | Per class m / f / k (of 5) |
|---|---:|---|---|
| sonnet scaled | 33.3% (5/15, 0.15-0.58) | 9 / 5 / 1 | 4 / 1 / 0 |
| sonnet scaled, shuffled | 20.0% (3/15, 0.07-0.45) | 9 / 3 / 3 | 2 / 0 / 1 |
| opus scaled | 46.7% (7/15, 0.25-0.70) | 12 / 3 / 0 | 5 / 2 / 0 |
| opus scaled, shuffled | 53.3% (8/15, 0.30-0.75) | 11 / 2 / 3 | 5 / 1 / 2 |
| opus plain 3-decimal prompt (isolates training) | 46.7% (7/15, 0.25-0.70) | 10 / 5 / 0 | 4 / 3 / 0 |

**Fix 3, binary tasks (opus, scaled view, n=10, chance 50%).**

| Task | Real weights | Shuffled control | Predicted (real) |
|---|---:|---:|---|
| mnist vs fashion-mnist | 40% (4/10, 0.17-0.69) | 70% (7/10, 0.40-0.89) | 9 mnist / 1 fashion |
| mnist vs kmnist | 60% (6/10, 0.31-0.83) | 30% (3/10, 0.11-0.60) | 9 mnist / 1 kmnist |

**Result: none of the three fixes made the LLM read dataset identity.**
* Opus gets the same 7/15 on the 10-epoch nets whether it sees the plain or the scaled view, and the same 7/15 as on the 3-epoch nets.
  Neither better training nor the compact view moved it. Sonnet scaled (33%) is at chance.
* The shuffled control is as good as or better than real weights for opus (53% vs 47% on 3 classes; 70% vs 40% on mnist/fashion).
  The only run where real beats shuffled is mnist vs kmnist (60% vs 30%), which is 2 nets apart and inside the CI.
* **The models mostly just answer "mnist"**: opus 12/15 on scaled, 9/10 in both binary runs. Kmnist is still almost never predicted
  (0/15 plain and scaled for opus; 1/10 in the binary run; 1/15 for sonnet). In the binary mnist/fashion run fashion was right 0/5.
  Accuracy is then mostly "how many mnist nets are in the sample", which is why the mnist class scores 4-5/5 everywhere.
* Binary tasks did not make it easier: no run reaches the 80% bar set in step 17, and every binary CI contains 50%.
* Conclusion for Stage A1: **reading the training dataset from conv/fc weights is not something these models can do at this net size**,
  while reading 2D function shape (xor / circle / sine) is. The no-LLM baseline (60%) shows a weak signal exists but is small.
* Caveats: n=10-15 per run, one sample per net, and the `a1_lenet_e10_opus_scaled*` and sonnet logs show 0 LLM calls because they were
  re-runs from the cache (the cost was recorded in the first run, so no cost is quoted for them).

Model versions: the headless-run session transcripts on this machine show `claude-sonnet-5-5` and `claude-opus-5-5` behind the
`sonnet` and `opus` aliases.

### A2 write (Claude, 3 trials per task, score in [0,1]; random nets: xor 0.46, circle 0.50, cartpole 0.08)

| Model | Rounds | xor2d | circle2d | cartpole | Cost (notional) |
|---|---:|---:|---:|---:|---:|
| sonnet | 1 (zero-shot) | 1.00 | 0.99 | 1.00 | $0.19 |
| opus | 1 (zero-shot) | 1.00 | 0.99 | 1.00 | $0.40 |
| sonnet | 4 (feedback, by round) | 1.00 x4 | 0.99 / 1.00 / 1.00 / 1.00 | 1.00 x4 | $0.68 |
| opus | 4 (feedback, by round) | 1.00 x4 | 0.99 / 0.99 / 1.00 / 1.00 | 1.00 x4 | $1.63 |

* Both models hand-write working weights zero-shot on all three tasks. Feedback adds at most 0.01. This is a ceiling effect:
  **these three tasks cannot separate the models or show a benefit from feedback.** Harder tasks are needed (Stage B).
* The mock oracle (`results/a2_mock`) reproduces XOR 1.00 and CartPole 1.00, so the scorer is wired correctly.

### A2 write, harder 2D tasks (run 2026-12-04; balanced accuracy, 0.5 = constant predictor)

Reference points for the same architectures:

| | sine2d (2-12-1) | sine2d_small (2-4-1) | spiral2d (2-16-16-1) |
|---|---:|---:|---:|
| random nets, mean / max of 20 | 0.54 / 0.89 | 0.52 / 0.84 | 0.51 / 0.57 |
| gradient-trained | 0.99 | 0.98 | 0.98 |

**Prompt v1** ("Reason step by step first"; `results/a2_claude`), zero-shot:

| Model | sine2d | sine2d_small | spiral2d |
|---|---:|---:|---:|
| sonnet | 0.998 (3 trials) | 0.971 (3 trials) | refused, 3 of 3 |
| opus | 0.992 (3 trials) | 0.960 (3 trials) | 0.935 (2 trials; run interrupted) |

* No sonnet v1 feedback result exists: in the 6-round run every round-2 call on `sine2d` and `sine2d_small` was refused. In two
  `sine2d_small` trials Claude Code continued after the refusal; `claude-cli_sonnet_1796363544` recorded those continuations as a
  score and as an invalid reply, and they must not be used.
* The refusals carried the category `reasoning_extraction` in the session transcripts. Anthropic documents it as a request to
  reproduce the model's internal reasoning in the reply; that our "reason step by step" wording caused them is an inference.
* Opus v1 feedback runs were stopped before any round 2 finished.
* Older summaries showing sonnet `spiral2d` as 0.00 were refusals, not scores.

**Prompt v2** (summary of at most two sentences, then weights; `results/a2_claude_p2`). Pilot only: sonnet, **1 trial**, 2 rounds,
6 calls, $0.26 notional, no refusals.

| Task | Round 1 (zero-shot) | Round 2 (one round of feedback) |
|---|---:|---:|
| sine2d | 0.998 | 0.999 |
| sine2d_small | 0.962 | 0.975 |
| spiral2d | 0.670 | 0.945 |

* Sonnet hand-writes both sine nets close to the gradient-trained reference without feedback.
* `spiral2d` is the one task here where feedback made a large difference (0.67 to 0.95). It is a single trial, so treat it as a lead,
  not an estimate.
* The full v2 runs (3 trials, 6 rounds, both models) were not run. v1 and v2 numbers come from different prompts: do not pool them.

### A2 write, LeNet (run 2026-12-07/08; prompt v2, 3 trials per task)

Tasks `lenet_mnist`, `lenet_fashion`, `lenet_kmnist`: write all 2,202 weights of the tiny CNN used in A1. Feedback and choice of the
best attempt use 2,000 fixed training images; the reported score is accuracy on the 10,000 test images (chance 0.10).

| Test accuracy | mnist | fashion | kmnist |
|---|---:|---:|---:|
| random nets, mean / max of 20 | 0.11 / 0.19 | 0.12 / 0.20 | 0.09 / 0.14 |
| gradient-trained, 10 epochs (`nets_lenet_e10`, mean of 5) | 0.98 | 0.86 | 0.85 |
| sonnet, round 1 | 0.496 | 0.307 | 0.208 |
| sonnet, best after 4 rounds | **0.663** | **0.411** | **0.240** |
| opus, round 1 | 0.511 | 0.437 | 0.138 |
| opus, best after 4 rounds | **0.574** | **0.562** | **0.165** |

Best-so-far by round (mean of 3 trials) and per-trial finals:

| Model, task | Round 1 → 2 → 3 → 4 | Finals |
|---|---|---|
| sonnet mnist | 0.496 → 0.496 → 0.587 → 0.663 | 0.59, 0.67, 0.72 |
| sonnet fashion | 0.307 → 0.360 → 0.384 → 0.411 | 0.34, 0.45, 0.44 |
| sonnet kmnist | 0.208 → 0.224 → 0.228 → 0.240 | 0.24, 0.25, 0.23 |
| opus mnist | 0.511 → 0.543 → 0.556 → 0.574 | 0.52, 0.63, 0.57 |
| opus fashion | 0.437 → 0.447 → 0.557 → 0.562 | 0.59, 0.60, 0.50 |
| opus kmnist | 0.138 → 0.155 → 0.155 → 0.165 | 0.16, 0.15, 0.18 |

* **Feedback helps, by a modest amount**: for sonnet +0.17 (mnist), +0.10 (fashion) and +0.03 (kmnist); for opus +0.06, +0.13 and +0.03.
  All stay far below gradient training.
* Single revisions are often worse than the previous attempt (opus mnist trial 2 fell to 0.22 in round 3); the gain comes from
  keeping the best of several tries as much as from steady improvement.
* No model ranking: sonnet ends higher on mnist, but the per-trial ranges (0.59-0.72 vs 0.52-0.63) overlap with n=3.
* **kmnist is close to the floor** (opus round 1, 0.138, is below the best of 20 random nets). Its feedback accuracy runs above test
  accuracy already at round 1, so that gap is not by itself a sign of overfitting.

**Control: random tweaks instead of Claude's revisions** (`wsp/control_tweaks.py`, `logs/a2lenet_control_tweaks.txt`). Same round-1
net, same 3 extra evaluations on the feedback images, Gaussian noise (0.1, 0.3 or 1.0 x each tensor's sd), 20 seeds. The best noise
scale gains at most 0.04 over round 1 (sonnet mnist 0.496 → 0.532), and Claude's 4-round result is above it on all six model/dataset
pairs. So the revisions are directed. This is a weak optimiser.

**Control: 4 independent zero-shot samples instead of 4 rounds** (sonnet, run 2026-12-15, `results/a2_lenet_resample`,
`logs/a2lenet_sonnet_resample.txt`; 9 new samples per dataset, trials 3-11, 27 calls, $2.72 notional). Each of the 3 original trials
is grouped with 3 new samples; the best of 4 is picked on the feedback images and scored on test (an invalid reply scores 0).

| sonnet, test accuracy | mnist | fashion | kmnist |
|---|---:|---:|---:|
| best of 4 independent samples | 0.496 | 0.307 | 0.208 |
| best after 4 feedback rounds | **0.663** | **0.411** | **0.240** |
| zero-shot mean, trials 0-2 (2026-12-04, CLI 2.1.336) | 0.496 | 0.307 | 0.208 |
| zero-shot mean, trials 3-11 (2026-12-15, CLI 2.1.337) | 0.161 (2 invalid) | 0.105 (1 invalid) | 0.087 (1 invalid) |

* Feedback beats resampling on all three datasets, but **the comparison is confounded**: the 27 new samples are much worse than the
  3 old ones. In every group the best of 4 is the old sample. In fashion and kmnist the 3 old samples are exactly the top 3 of 12;
  if the samples were exchangeable that would happen with probability 1/220 each.
* What is the same: the prompt (identical hash), the model id (`claude-sonnet-5-5` in the session transcripts) and the strategy (all
  12 replies build stroke detectors in conv1 and per-class 4x4 templates in fc). What differs: the date and the Claude Code version
  (2.1.336 -> 2.1.337, which can change the system prompt). Many new nets predict one class (test ~0.10), i.e. the same plan is
  executed less carefully. Cause unknown.
* Consequences: (1) compare conditions only **within one session**; (2) provenance is now recorded (model id, CLI version and time
  for every call, in the cache entry and in each record); (3) the clean control is step N4 below.

### A2 write, small language model (added 2026-12-08; Claude runs 2026-12-11/15)

Tasks `text_agnews` (4 topics), `text_sst2` (sentiment), `text_dbpedia` (14 kinds) in `wsp/write_text.py`. The network is a frozen
**flan-t5-small (~77M weights)**. The programmer does not write those; it writes the **output layer over named vocabulary words**:
at most 20 (word, weight) pairs and a bias per class, applied to T5's standardized log-probability of each word as its first
answer word. Words that are not a single T5 token are ignored and reported back in the feedback.

Reference points measured here (test accuracy, no LLM programmer; `logs/a2text_baselines.txt`):

| | agnews | sst2 | dbpedia |
|---|---:|---:|---:|
| test texts | 7,600 | 872 (validation split) | 7,600 (sample of 70,000) |
| random word lists, mean / max of 20 | 0.22 / 0.31 | 0.52 / 0.85 | 0.08 / 0.16 |
| **label words only** (one word per class; the bar to beat) | 0.853 | 0.884 | 0.867 |
| gradient-trained linear head on T5's 512 features (8,000 texts) | 0.903 | 0.880 | 0.982 |
| label words as plain keywords, no T5 | 0.279 | 0.509 | 0.484 |

* The small model does most of the work, so a high score alone says nothing. A result counts only as the **gain over label words**.
* Headroom: dbpedia about 0.11, agnews about 0.05, **sst2 none** (keep sst2 as a sanity check; random lists reach 0.85 there).
* Each run also scores the written word lists as keyword counting without T5, to separate the programmer's word knowledge from T5.

**Claude results** (prompt v2, 3 trials, test accuracy of the best attempt picked on 2,000 feedback texts; no invalid or blocked
replies in any run; `results/a2_text`, `logs/a2text_{sonnet,opus}_r{1,4}.txt`; opus 4 rounds $1.45 notional):

| | agnews | sst2 | dbpedia |
|---|---:|---:|---:|
| label words only (the bar) | 0.853 | 0.884 | 0.867 |
| sonnet round 1 | 0.868 | 0.874 | 0.916 |
| sonnet best after 4 rounds | 0.873 | 0.880 | **0.945** |
| opus round 1 | 0.856 | 0.876 | 0.921 |
| opus best after 4 rounds | 0.871 | 0.875 | **0.944** |
| gradient-trained linear head | 0.903 | 0.880 | 0.982 |
| non-LLM search from label words, 4 evaluations (5 seeds) | 0.855 | 0.881 | 0.869 |
| non-LLM search, 300 evaluations | 0.874 | 0.877 | 0.904 |
| same word lists as plain keywords, no T5 (sonnet / opus, 4 rounds) | 0.587 / 0.470 | 0.570 / 0.541 | 0.788 / 0.727 |

DBpedia by round (mean best-so-far): sonnet 0.916 -> 0.923 -> 0.944 -> 0.945, opus 0.921 -> 0.935 -> 0.940 -> 0.944.

* **DBpedia is a real result**: +0.05 over label words zero-shot, +0.08 after 3 rounds of feedback, i.e. about 70% of the gap to the
  gradient-trained head ((0.945 - 0.867) / (0.982 - 0.867)). All 6 per-trial finals are 0.941-0.949.
* **AG News: small gain** (+0.02 after feedback, ~40% of a gap of only 0.05). **SST-2: none** (as expected; no headroom).
* **Equal-budget search does not get there** (`wsp/control_text_search.py`, `logs/a2text_search_control.txt`): a hill-climber that
  adds T5-neighbour words and tweaks weights, starting from label words, gains +0.002 with Claude's budget of 4 evaluations. At 300
  evaluations it matches Claude's 4 rounds on AG News (0.874) but stays below Claude's *zero-shot* lists on DBpedia (0.904 vs
  0.916-0.921). On DBpedia the gain comes from what the programmer knows about words and classes, not from feedback-driven search alone.
* The two models are indistinguishable after feedback. Sonnet's lists work better as plain keywords without T5 (0.79 vs 0.73 on
  DBpedia), opus's lists lean more on T5, but both end at the same accuracy with T5.
* Feedback adds about +0.03 on DBpedia (round 1 to 4), similar in size to LeNet. As on LeNet, single revisions sometimes go down.
* Superseded partial runs: `results/a2_text/claude-cli_opus_1796713219` and `_1796713663` (interrupted); later folders repeat
  the same cached replies.

### Caveats on the results so far
* The sonnet shuffle control on 2D is not clean; report the drop, not the raw number. The opus control is clean.
* **Session drift**: the same prompt and model id gave much worse LeNet nets on 2026-12-15 than on 2026-12-04 (see the resampling
  control). Numbers from different sessions are not directly comparable; run the conditions you compare back to back. Records written
  after 2026-12-15 carry `provenance` (model ids, CLI version, UTC time); older ones do not.
* The tensor-shuffle control keeps every tensor's value statistics, which alone name all 40 2D nets; it rules out value-statistics
  reading only for a model that falls to chance on it (opus). Use the C1/C2 controls for anything finer.
* Only one sample per net (cache makes reruns identical; no temperature control through the CLI), so no variance estimate.
  The A1 repeat runs (old step 13) were dropped as not worth the time. The LeNet results are n=15, so CIs are wide.
* The paper's nets, prompts and answers are public, so contamination cannot be ruled out; our nets are freshly trained.
* Notional cost: opus 2D hidden $6.96, opus 2D shuffled $5.52, opus LeNet $1.97 per 15-net run.

### No-LLM references added 2026-12-15 (free, no Claude calls)
* `python -m wsp.baseline_read --suite 2d|tab`: value-statistics reader (the eligibility check below), input-layer reader (tab),
  function ceiling. 2D: value-stats 40/40. Tab: value-stats 62.5% (25/40), input-layer 100%.
* `python -m wsp.control_text_search`: equal-budget non-LLM search on the T5 word lists (table above).

### Literature scan (2026-12-15): what others did and what it changes here
The field moved fast since the original post (Nov 2026). Summaries come from delegated reads of the arXiv HTML pages (parts of the
longer papers were only summarised by the fetch tool) and are not checked against the PDFs.

| Work | Networks / tasks | Models, access | What matters for us |
|---|---|---|---|
| Goworek et al. 2611.21449 | games, programs compiled to weights | frontier LLMs, native | Reading works through a meaningful input layer; layout recovered, mechanics missed |
| Ahmed 2611.08070 | CNNs, dataset naming | Opus 5.5, native | Famous-dataset prior, label-permutation and shuffle controls (our LeNet result matches) |
| Kumar & Najan 2611.29120 (C2) | 4-8-3 MLPs, size ladder 67-4,099 params, Schürholt CNN zoos | GPT-6.1 Sol (CLI, no tools), Qwen3.8-27B | **C1** = hidden-unit permutation (same function); **C2** = permute the readout's columns (same per-tensor values, new function). Eligibility: E1 a C2-invariant predictor must beat a constant; E2 C2 must really change the function; E3 attested reader. Frontier reader 1.000 on original, permuted and rewired nets |
| WeightBench 2611.18553 | 42 tasks, 2K-param policies to 7B LMs: read, fix, write, infeasibility, compression | Claude Opus/Sonnet/Haiku 5.5, GPT-6.1-sol, DeepSeek; code sandbox, forward passes banned | Writing control policies works (Opus 0.83 on write track); infeasibility detection at chance (~0.49); LM patching and data-free compression fail. Two samples per task |
| OpenWSP 2611.36676 | 152 tasks on 360M-1.7B open LMs, weights disguised by function-preserving permutations | 11 agents, Python + metered forward passes | No-weights baseline for read tasks; budgets 10/25/50 passes; weak models often return the unedited model; bootstrap CIs |
| WEBench 2611.37841 | 210 tasks, 10 operations, nets up to ~400K learned params | GPT-6 Astra with tools; 7 models on a 30-instance subset | 83% pass; failures concentrate on learned weights with unseen data; dominant failure = an unchecked false assumption |
| Tractor 2611.21958 | 253-param steering net, sim + real tractor | GPT-6 Astra, Claude Fable 5.1, native, 25 evals | Equal-budget (1+1)-ES baseline; **writing from zero beat repairing** a mis-tuned net; one session per model |
| WSP without transformers 2611.22055 | LLM-written fact tables for ARC QA | Opus 5.5, GPT-6.1 Sol, Astra | Baselines to beat: BM25 over the writer's own text, same-size GD model |
| Weight Oracles 2610.07334 | ~2K-param toy transformers, backdoor audit | fine-tuned Qwen2.5-3B + external computation | A small learned detector on the same data is the missing baseline; scaling is the open problem |

What this means for this repo:
1. **Our tensor-shuffle control is not enough.** It keeps each tensor's value statistics, and those alone name 40/40 2D nets. Use C1
   (should not hurt) and C2 (should change the answer *to what the rewired net computes*), and report the value-stats reader as E1.
2. **Reading needs a meaningful input layer.** All published reading successes have one; our LeNet naming (pixels) failed five ways.
   Test this directly with named tabular inputs, with names hidden and names permuted as controls.
3. **Writing must be compared with equal-budget non-LLM search and with resampling.** Done for T5 (search) and partly for LeNet
   (noise tweaks; resampling confounded by the session shift).
4. **Provenance and same-session comparisons.** Benchmarks fix seeds and record versions; our resample shows why.
5. **Repair vs write-from-scratch** is open (the tractor result rests on one session per model). It is the natural Stage B.
6. Most benchmarks give agents tools and forward passes. We stay native (no tools, feedback only through our scorer), which is the
   original "Sparks" setting and the tractor setting; say so when comparing numbers.

### Not done yet
1. **Label-permutation control** for LeNet (Ahmed). Low priority now: LeNet naming is closed as a negative result.
2. **Stage B** (repair): code added 2026-12-16 (`wsp/repair.py`, `wsp/run_b.py`, `wsp/control_repair.py`), not run yet. Commands: N6 in `commands.md`.
3. **A1 read on a small language model**: not implemented.
4. **Opus effort setting**: not wired in (try via `--claude-args` once your CLI has an effort flag; check `claude --help`).

### Next experiments (in order; exact commands in `commands.md`, section "Next experiments after the 2026-12-15 results")
* **N1, free (done 2026-12-15).** No-LLM readers and the T5 search control (above).
* **N2. A1 2D, C1 and C2 controls** (sonnet and opus, 40 nets each; `--shuffle neuron`, `--shuffle readout`). **Sonnet done
  (2026-12-15, results above): C1 70%, C2 65% vs real 62.5%, so its answers do not follow the rewired function. Opus: real
  weights 22/40 done (cached), C1 and C2 still to run.** Prediction if the model
  reads function: C1 ≈ real-weights accuracy; under C2 the answer follows the `computes` field (what the rewired net now does), not
  the original label. If C2 accuracy against the original label stays near real-weights accuracy, the model reads fingerprints.
  E1 holds (value-stats 40/40). E2 holds: only 8/40 rewired 2D nets still compute their own task best.
* **N3. A1 tab suite: named inputs** (new; `nets_tab/`, 40 nets, 8 named inputs, 4 credit-style tasks). Conditions: real names,
  names hidden (x0..x7), names permuted, tensor-shuffled. References: input-layer reader 100%, value-stats 62.5%, chance 25%.
  The claim "reading = reading the input layer" predicts real names >> hidden ≈ permuted.
* **N4. LeNet, feedback vs resampling in one session** (sonnet; `--first-trial 12`): 3 new 4-round feedback trials and 9 new
  zero-shot samples, run back to back. This replaces the confounded comparison above.
* **N5. Text, longer feedback** (dbpedia and agnews to 8 rounds, both models; rounds 1-4 come from the cache). Does DBpedia keep
  closing the gap to 0.982, and does the 300-evaluation search ever catch up?
* **N6 (code ready 2026-12-16, not run). Stage B, repair vs write from scratch** on the same budget: give Claude a damaged trained LeNet (one conv2
  channel zeroed / two fc rows swapped) or a T5 head with two classes' words swapped, and compare with writing from zero
  (tractor paper). Multiple trials per condition, in one session.
* **N7 (optional).** More 2D seeds (nets_n20 exists) only if a C1/C2 difference is within noise.

Stopped: more LeNet-naming variants (five framings failed; rerunning only tightens the CI around chance).

### References used for the LeNet fixes
* Goworek et al., "Replicating and Extending Weight-Space Programming" ([arXiv 2611.21449](https://arxiv.org/abs/2611.21449)):
  game naming 12/12 from input-layer structure, chance under shuffling, layout recovered but mechanics missed.
* Ahmed, "Can an LLM Actually Reason and Program about Neural Network's Weights?" ([arXiv 2611.08070](https://arxiv.org/abs/2611.08070)):
  CNN dataset naming from text weights, famous-dataset prior, label-order and shuffle controls.
* Takehi et al., "Sparks of Weight-Space Programming" (the original post, Nov 2026).
* Model-zoo work (Unterthiner et al., Small CNN Zoo; Schürholt et al., Hyper-Representations) shows that statistics of CNN weights
  predict properties of the training run, consistent with our 60% no-LLM baseline.
These summaries come from a delegated fetch of the HTML versions and web-search snippets; the papers are v1 preprints and I did not
verify every number against the PDFs.

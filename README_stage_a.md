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

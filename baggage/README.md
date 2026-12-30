# Weight-Space Programming for X-ray baggage threat detection (`bwsp`)

A programmer LLM changes the weights of a detector directly (no gradients, no training loop) so that it detects prohibited
items in X-ray baggage scans. Every result is scored by running the edited detector on held-out images the programmer never
saw. This follows the method of `../wsp_stage_a` (A2 write, Stage C agent with tools) on a real detection problem.

| Phase | Edited model | Forms |
|---|---|---|
| **1 (now)** | YOLO (ultralytics YOLOv8/YOLO11 Detect head; default `yolo11n`) | **agent**: sandboxed Python kernel + forward budget (like Stage C); **text**: write the class-head rows as numbers (like A2) |
| 2 (later) | a small VLM | same harness, a new `tasks`/kernel pair for the VLM (see "Phase 2" below) |

Programmers: **Claude** (`claude -p`, subscription login), **Codex** (`codex exec`, ChatGPT login), **local** llama.cpp
(`llama-server --jinja`, OpenAI-compatible). Dataset: **PIDray** (12 classes; academic, non-commercial use only).

## Results so far (2026-12-30)

Full tables, the reading of them and the open questions: `results.md`. Test mAP50-95, mean over trials, full test split.

| task | best LLM run | strongest baseline (no LLM) | gradient reference |
|---|---|---|---|
| `relearn_novel` | Opus 0.366 (6 trials); Sonnet with `--guide notes` 0.352 (3); Codex 0.174 (6) | `ridge` 0.370 | `finetune` 0.236; `gradlinear` 0.165 |
| `add_novel` | Sonnet with `--guide program` 0.021 (3); Opus with `--guide program` 0.018 (6) | `ridge` 0.014 | `finetune` 0.079 |
| `add_yoloe` | Opus with `--guide program` 0.080 (6); Opus unguided 0.070 (3); Sonnet with `--guide program` 0.054 (3); Codex unguided 0.019 (3) | `vprompt` 0.033 | `gradlinear` 0.018 |
| `add_coco` | not run with an LLM yet | `ridge` 0.022 (1 trial) | `gradlinear` 0.008 |

Codex with `--guide program` has no valid trial: its runs stopped for lack of workspace credit before any tool call (void).
The local model is dropped. Repair tasks have not been run with an LLM yet. Commands still to run: `commands.md`.

## What makes the numbers trustworthy

* **Held-out scoring.** The agent's work dir contains only the start weights, the k-shot dev images and labels (from PIDray
  *train*) and three self-contained files. Scoring uses the easy / hard / hidden *test* splits, outside the sandbox.
* **One evaluator.** `yolo_core.py` runs the raw, *unfused* DetectionModel (ultralytics' predictor fuses Conv+BN in place,
  which would make the agent edit a different object than the one scored). The kernel and the scorer use the same file.
  Tests check it against ultralytics' predictor, and `train_refs --crosscheck` compares it with ultralytics `val`.
* **mAP = COCOeval.** `metrics.py` is a port of pycocotools' bbox evaluation; the tests require equality with pycocotools to
  1e-9 on random cases.
* **Baselines next to every LLM number.** `none` (start, the floor); `imprint`, `lda` (closed-form Fisher rows, keeps the
  base classes) and `ridge` (the recipe distilled from the Claude agents' own programs, the strongest on `relearn_novel`): scripted, no-LLM, no-gradient solutions sent through the same MCP kernel path (the bar an LLM must beat);
  `vprompt` (YOLOE's own visual prompts, `add_yoloe`); `gradlinear`: the same head rows fitted with gradients on the same dev
  data, and `finetune`: ordinary ultralytics fine-tuning of the whole model on the same dev images (references, **not** WSP;
  `finetune` is the ceiling for the data); `oracle` for repair/relearn (the undamaged model).
* **Provider routing is pinned.** Claude runs with `ANTHROPIC_*` stripped, no tools, no MCP besides the kernel, user settings
  ignored. **Codex runs in a fresh temporary `CODEX_HOME`** that holds only a link to `~/.codex/auth.json`, with
  `--ignore-user-config` and `model_provider="openai"`: this machine's `~/.codex/config.toml` sets `model_provider = "llamacpp"`,
  so without that a "codex" run would really be local Qwen; your Codex skills, memories and rules are not loaded either. Its
  shell, apps, browser, plugins, multi-agent, hooks, image generation and web search are switched off. What remains is Codex's
  own system prompt and the list of its bundled system skills (about 7k characters of generic text; no switch found to drop it).
  Model ids seen in each session are recorded.
* **Audit.** Every kernel call is logged (code, forward units); the runner flags gradient use, budget tampering and file
  access outside `/work`. Any shell command Codex still runs is recorded (there should be none).
* **Same-information control for the text form.** The LLM sees per-channel statistics of the head inputs; the imprint
  baseline is computed from exactly those statistics.

## Setup

```bash
uv venv --python 3.12 ~/venvs/bwsp
uv pip install --python ~/venvs/bwsp/bin/python -r requirements.txt
source ~/venvs/bwsp/bin/activate
cd ~/WSProgramming/baggage
python -m pytest -q tests                      # offline: synthetic data + random YOLO11n
python -m bwsp.run_agent --check-sandbox       # bubblewrap: GPU yes, network no, home no
```

### Data (PIDray)
Download from the dataset page (github.com/bywang2018/security-dataset: Google Drive or Baidu links), extract, then:
```bash
python -m bwsp.convert_pidray --src ~/datasets/pidray --out data/pidray
```
The README does not document file names, so the converter finds the COCO json files itself, maps categories **by name** (it
stops on any unknown name), symlinks the images, carves 5% of train into `val`, and prints a per-class count table. Check it.

### Reference detectors (gradient training; setup only)
```bash
python -m bwsp.train_refs --which full12 --epochs 50    # clean model for repair_*        -> refs/full12.pt
python -m bwsp.train_refs --which base8  --epochs 50    # 8 base classes, start of add_novel -> refs/base8.pt
python -m bwsp.train_refs --crosscheck refs/full12.pt --split easy --limit 500   # our mAP vs ultralytics val
```

### Providers
```bash
python -m bwsp.check_providers --provider claude-cli --model sonnet
codex login                                                        # once, with your ChatGPT account (currently: not logged in)
python -m bwsp.check_providers --provider codex                    # [--model <name>]
llama-server -m <model.gguf> -ngl 999 -c 65536 --jinja --host 127.0.0.1 --port 8000   # --jinja is needed for tool calls
python -m bwsp.check_providers --provider openai --base-url http://127.0.0.1:8000/v1
```

## Tasks (phase 1)

| Task | Start | Goal | Score |
|---|---|---|---|
| `add_novel` | YOLO trained on 8 base classes (gun, knife, lighter, sprayer unlabelled) + 4 empty class slots | detect the 4 novel classes | test mAP50-95 of the 4; base-class retention reported |
| `add_coco` | COCO-pretrained yolo11n + 12 empty slots | detect all 12 PIDray classes | test mAP50-95 of the 12 |
| `relearn_novel` | `full12` with the 4 novel classes' rows erased (the features did learn them) | detect the 4 again, keep the 8 | test mAP50-95 of the 4; retention and `of_intact` (share of the intact rows' mAP) |
| `add_yoloe` | YOLOE-11s (open-vocabulary), 12 rows fused from text prompts of the class names | detect the 12 in X-ray | test mAP50-95 of the 12 |
| `repair_swap` / `_scale` / `_noise` | full 12-class model, damaged (gun/knife rows swapped; one backbone conv x0.1; noise on the class branch) | restore it | share of the mAP50-95 gap closed |

An empty slot is a class row with weight 0 and bias -12: the start detects nothing new and is otherwise unchanged (tested).
Dev data: `--k` images per target class (default 10) from PIDray train, seeded. Test: all easy / hard / hidden images, or a
fixed subset per split with `--test-limit N` (report it when you do).

## Running

Agent form:
```bash
python -m bwsp.run_agent --references --tasks add_novel            # start scores only
python -m bwsp.run_agent --agent none       --tasks add_novel
python -m bwsp.run_agent --agent imprint    --tasks add_novel      # no-LLM baseline through the kernel
python -m bwsp.run_agent --agent ridge      --tasks add_novel      # strongest closed-form baseline
python -m bwsp.run_agent --agent gradlinear --tasks add_novel      # USES GRADIENTS (reference)
python -m bwsp.run_agent --agent replay --replay results/agent/<run>/<task>_t0 --tasks <task> --dev-seed 1   # kept program, no LLM
python -m bwsp.run_agent --agent claude --model sonnet --tasks add_novel --trials 3
python -m bwsp.run_agent --agent codex                --tasks add_novel --trials 3
python -m bwsp.run_agent --agent local --base-url http://127.0.0.1:8000/v1 --tasks add_novel --trials 3
```
Text form:
```bash
python -m bwsp.run_text --provider mock       --tasks add_novel    # must reproduce the imprint score (plumbing check)
python -m bwsp.run_text --provider claude-cli --model sonnet --tasks add_novel --rounds 1 --trials 3
python -m bwsp.run_text --provider codex      --tasks add_novel --rounds 4
python -m bwsp.run_text --provider openai     --tasks add_novel
```
Records (prompt, reply, provenance, ledger audit, all metrics, references) go to `results/<form>/<run>/records.jsonl`.
`--keep-work` keeps the trial work dir (start weights, submission, dev copies).
`--guide notes|program` adds techniques (and the `ridge` source) to the agent prompt; it is a separate condition (`bwsp/guide.py`).
All results: `results.md`, rebuilt with `python -m bwsp.collect`. Today's commands: `commands.md`.

### What the first round showed (details and sources: `LITERATURE.md`)
`add_novel` and `add_coco` cannot be solved by editing class rows: even gradient-fitted rows reach < 0.01 mAP, because the
start features do not separate the new classes (base8 learned them as background). Full gradient fine-tuning on the same 40
images reaches 0.11, so those two tasks now measure "can the LLM edit features", and they are kept as such. The tasks where a
weight edit can work, and closed-form baselines leave room, are `relearn_novel` and `add_yoloe` (plus the `repair_*` tasks).

## Layout

```
bwsp/
  yolo_core.py      letterbox, unfused forward, decoding/NMS, head access, cell labels   (copied into the sandbox)
  metrics.py        COCOeval-equivalent mAP, image-level screening metrics               (copied into the sandbox)
  kernel.py         MCP tool server: python + submit, forward budget, ledger              (copied into the sandbox)
  data.py           YOLO-format splits, k-shot sampling, synthetic test data
  convert_pidray.py PIDray COCO json -> YOLO layout, by category name, with checks
  tasks.py          task definitions, start models, damage, Scorer, submission checks
  imprint.py        class statistics + imprinting, Fisher (lda) and ridge baselines (trusted side only)
  guide.py          optional prompt additions (--guide)      collect.py   results/ -> results.md
  references.py     gradlinear (rows) and finetune (whole model) gradient references
  yoloe.py          YOLOE start (text prompts, fused) and the visual-prompt baseline
  agents.py         bubblewrap sandbox, MCP client, claude / codex / local agents
  llm.py            text providers: claude-cli, codex, openai (llama.cpp), mock; disk cache
  run_agent.py      agent form runner          run_text.py   text form runner
  train_refs.py     reference detectors + evaluator cross-check
  check_providers.py
tests/              pytest: metrics vs pycocotools, pipeline equalities, kernel budget/autograd, mock = imprint
```

## Phase 2 (VLM as the edited model): where it plugs in
The runners only need, per target model: a start/damage builder and Scorer (`tasks.py`), a self-contained inference core
for the sandbox (`yolo_core.py`), and the kernel's preloaded helpers. A VLM phase adds `vlm_core.py` + `vlm_tasks.py` with
the same interfaces; providers, sandbox, audit, ledger and records are reused unchanged.

## Caveats
* PIDray test images all contain prohibited items, so image-level screening metrics (AUROC, recall at a fixed false-alarm
  rate) need threat-free images from elsewhere; `metrics.image_level` returns n/a without them.
* `claude -p` has no temperature control; repeated trials rely on the model's own variation (as in Stage A).
* The budget counts images through the model; it assumes an honest agent and is checked through the ledger audit.
* GPU inference runs in full fp32 (TF32 off in `yolo_core`), in the scorer and the kernel alike.
* torch is pinned to 2.11.0: the 2.16 wheel (CUDA 13.2) segfaults on CUDA init on this WSL machine.

# bwsp commands, in run order

Run everything from `~/WSProgramming/baggage` with the bwsp venv active. Each command saves its console output to `logs/` with
`tee`; results go to `results/<form>/<run>/records.jsonl`. Steps marked **(free)** make no LLM calls.

```bash
cd ~/WSProgramming/baggage
source ~/venvs/bwsp/bin/activate
mkdir -p logs
```

## 0. Put the code on its own branch (once)

The repo root is `~/WSProgramming`. Add only `baggage/`: the untracked Stage A files (`wsp_stage_a/logs/c_*.txt`,
`wsp_stage_a/results/c_checks/`) are not part of this change. Data, weights (`*.pt`), caches and results are excluded by
`baggage/.gitignore`.

```bash
cd ~/WSProgramming
git switch -c baggage-wsp
git add baggage/
git status                      # check: only baggage/ files staged, no *.pt, no data/
git commit -m "Add bwsp: weight-space programming for X-ray baggage threat detection (phase 1, YOLO)"
cd baggage
```

## 1. Environment and checks (free)

The venv already exists on this machine. To rebuild it elsewhere:

```bash
uv venv --python 3.12 ~/venvs/bwsp
UV_HTTP_TIMEOUT=900 uv pip install --python ~/venvs/bwsp/bin/python -r requirements.txt
```

`requirements.txt` pins torch 2.11.0: the 2.16 wheel (CUDA 13.2) segfaults on CUDA init on this WSL machine.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # want: 2.11.0+cu130 True
python -m pytest -q tests 2>&1 | tee logs/tests.txt                              # want: 35 passed
python -m bwsp.run_agent --check-sandbox 2>&1 | tee logs/check_sandbox.txt       # want: SANDBOX OK, cuda available: True
```

`yolo11n.pt` (COCO weights) is already in this folder; ultralytics downloads it again if it is missing.

## 2. Data: PIDray (academic, non-commercial use only)

1. Download from the dataset page, github.com/bywang2018/security-dataset (Google Drive or Baidu links in its README).
2. Extract it, e.g. to `~/datasets/pidray`.
3. Convert:

```bash
python -m bwsp.convert_pidray --src ~/datasets/pidray --out data/pidray 2>&1 | tee logs/convert_pidray.txt
```

Check the printed output before going on:
- the four annotation files it picked (train / easy / hard / hidden);
- the "json id -> name" line of each split (categories are matched by name; an unknown name stops the run);
- the per-class box table and the dropped / clipped counts (also in `data/pidray/conversion_report.json`).

Expected sizes from the PIDray README: 29,457 train images (the converter moves 5% of them to `val`) and 18,220 test images
over easy + hard + hidden.

If the split names cannot be told from the file names, name the files yourself:

```bash
python -m bwsp.convert_pidray --src ~/datasets/pidray --out data/pidray \
  --split train=<path>.json --split easy=<path>.json --split hard=<path>.json --split hidden=<path>.json
```

## 3. Reference detectors (gradient training; setup only, a few GPU hours)

```bash
python -m bwsp.train_refs --which base8  --epochs 50 2>&1 | tee logs/train_base8.txt    # -> refs/base8.pt  (start of add_novel)
python -m bwsp.train_refs --which full12 --epochs 50 2>&1 | tee logs/train_full12.txt   # -> refs/full12.pt (clean model, repair_*)
```

Cross-check our evaluator against ultralytics' own `val` on the same images. They will not match exactly (different
interpolation and batching), but they should be close; a large gap means a pipeline bug, so stop and look:

```bash
python -m bwsp.train_refs --crosscheck refs/full12.pt --split easy --limit 500 2>&1 | tee logs/crosscheck_full12_easy.txt
python -m bwsp.train_refs --crosscheck refs/full12.pt --split hard --limit 500 2>&1 | tee logs/crosscheck_full12_hard.txt
```

## 4. Providers (each check makes two tiny calls)

Claude (subscription login, as in Stage A):

```bash
python -m bwsp.check_providers --provider claude-cli --model sonnet 2>&1 | tee logs/check_claude_sonnet.txt
python -m bwsp.check_providers --provider claude-cli --model opus   2>&1 | tee logs/check_claude_opus.txt
```

Want: `READY`, tools probe `NONE`, and the model ids in the provenance. Then confirm on claude.ai (Settings, Usage) that the
calls landed on the subscription.

Codex (ChatGPT login). It is **not logged in** yet:

```bash
codex login                                                    # once, with your ChatGPT account
codex login status                                             # want: logged in
ls -la ~/.codex/auth.json                                      # bwsp links this file into a temporary CODEX_HOME
python -m bwsp.check_providers --provider codex 2>&1 | tee logs/check_codex.txt
```

Want: `READY`, tools probe `NONE` (bwsp turns Codex's shell and other extras off), no shell commands, and a real OpenAI model
name. If the probe lists tools, compare `CODEX_DISABLE` in `bwsp/llm.py` with `codex features list` (feature names change
between Codex versions). Check your ChatGPT usage page afterwards.

Local llama.cpp (start the server in a second terminal; `--jinja` is needed for tool calls). It shares the GPU with the
kernel, so mind VRAM:

```bash
cd ~/llama.cpp
./build/bin/llama-server -m ~/models/Qwen3-Coder-30B-A3B/qwen3-coder-30b-a3b-instruct-q4_k_m-00001-of-00004.gguf \
  -ngl 999 -c 65536 --jinja --host 127.0.0.1 --port 8000
```

```bash
python -m bwsp.check_providers --provider openai --base-url http://127.0.0.1:8000/v1 2>&1 | tee logs/check_local.txt
```

## 5. Baselines first (free). Do these before any LLM run

Fill a table with these first: it shows what an LLM has to beat. `--test-limit` is not used here, so every test image counts.

```bash
python -m bwsp.run_agent --references --tasks add_novel add_coco repair_swap repair_scale repair_noise 2>&1 | tee logs/references.txt
python -m bwsp.run_agent --agent none       --tasks add_novel add_coco 2>&1 | tee logs/agent_none.txt
python -m bwsp.run_agent --agent imprint    --tasks add_novel add_coco 2>&1 | tee logs/agent_imprint.txt
python -m bwsp.run_agent --agent gradlinear --tasks add_novel add_coco 2>&1 | tee logs/agent_gradlinear.txt
python -m bwsp.run_agent --agent oracle     --tasks repair_swap repair_scale repair_noise 2>&1 | tee logs/agent_oracle.txt   # want: SCORE 1.0000
python -m bwsp.run_agent --agent none       --tasks repair_swap repair_scale repair_noise 2>&1 | tee logs/agent_none_repair.txt  # want: SCORE 0.0000
python -m bwsp.run_text  --provider mock    --tasks add_novel add_coco --trials 1 2>&1 | tee logs/text_mock.txt   # must equal imprint
```

Checks:
- `none` on `add_*` is 0 and `oracle` on `repair_*` is 1.0: otherwise the scorer is wrong.
- The `text_mock` score must equal the `imprint` score of the same task (same statistics, same rows).
- `add_novel` retention for `none` and `imprint`: should be about 1.0 (imprinting does not touch the base rows).
- If `imprint` is already close to `gradlinear`, the task is too easy to show anything about the LLM; say so.

## 6. LLM runs: one cheap trial first, then the full runs

The agent form (main experiment). One trial per provider first, to check end to end and cost:

```bash
python -m bwsp.run_agent --agent claude --model sonnet --tasks add_novel --trials 1 2>&1 | tee logs/agent_claude_sonnet_pilot.txt
python -m bwsp.run_agent --agent codex                --tasks add_novel --trials 1 2>&1 | tee logs/agent_codex_pilot.txt
python -m bwsp.run_agent --agent local --base-url http://127.0.0.1:8000/v1 --model qwen3-coder --tasks add_novel --trials 1 2>&1 | tee logs/agent_local_pilot.txt
```

After each pilot, open `results/agent/<run>/records.jsonl` and check `ledger` (python calls, forward used, audit flags),
`session.model_ids`, `tensors_changed`, `note` (no submission / invalid submission), and for codex `codex_commands` (want
empty) and `mcp_calls` (want > 0). Keep `--keep-work` on a pilot if you want to inspect the submission.

Full runs (3 trials each):

```bash
python -m bwsp.run_agent --agent claude --model sonnet --tasks add_novel --trials 3 2>&1 | tee logs/agent_claude_sonnet.txt
python -m bwsp.run_agent --agent claude --model opus   --tasks add_novel --trials 3 2>&1 | tee logs/agent_claude_opus.txt
python -m bwsp.run_agent --agent codex                 --tasks add_novel --trials 3 2>&1 | tee logs/agent_codex.txt
python -m bwsp.run_agent --agent local --base-url http://127.0.0.1:8000/v1 --model qwen3-coder --tasks add_novel --trials 3 2>&1 | tee logs/agent_local.txt
```

Then the same for `add_coco` and the `repair_*` tasks (`--tasks repair_swap repair_scale repair_noise`).

The text form (cheaper, same for all providers). Zero-shot, then with 4 rounds of dev feedback:

```bash
python -m bwsp.run_text --provider claude-cli --model sonnet --tasks add_novel --rounds 1 --trials 3 2>&1 | tee logs/text_sonnet_r1.txt
python -m bwsp.run_text --provider claude-cli --model sonnet --tasks add_novel --rounds 4 --trials 3 2>&1 | tee logs/text_sonnet_r4.txt
python -m bwsp.run_text --provider codex                     --tasks add_novel --rounds 1 --trials 3 2>&1 | tee logs/text_codex_r1.txt
python -m bwsp.run_text --provider openai --base-url http://127.0.0.1:8000/v1 --tasks add_novel --rounds 1 --trials 3 2>&1 | tee logs/text_local_r1.txt
```

## 7. Collect the headline numbers

```bash
grep -h "SCORE" logs/agent_*.txt
grep -h "^## .*mean over" logs/text_*.txt
```

## Notes

- **Interrupted run:** text runs resume from the response cache (`.bwsp_cache`); re-run the same command. Agent sessions are
  not cached: an interrupted trial is simply rerun.
- **Fresh samples:** use `--first-trial N` (agent and text) or a different `--cache-dir` (text).
- **Quicker scoring while debugging:** `--test-limit 500` uses a fixed 500-image subset per test split. Do not mix such
  numbers with full-test numbers in one table.
- **Budgets:** agent defaults are 2,000 forward units (images) and 60 python calls; change with `--forward-budget` /
  `--max-tool-calls`, and use the same values for every model you compare.
- **Dev data:** `--k 10` images per target class from PIDray train, `--dev-seed 0`. Keep them fixed across models.

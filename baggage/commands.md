# bwsp commands: round 2 (2026-12-23)

Run from `~/WSProgramming/baggage` with the venv active. Every command saves its console output to `logs/` with `tee`; results go
to `results/<form>/<run>/records.jsonl`. **(free)** = no LLM calls. Round 1 (setup, data, reference training, provider checks,
first baselines and pilots) is done; its logs are in `logs/`. What round 1 showed and what changed: `LITERATURE.md`.

```bash
cd ~/WSProgramming/baggage
source ~/venvs/bwsp/bin/activate
mkdir -p logs
```

## What changed since round 1

| change | why |
|---|---|
| new task `relearn_novel`: `full12` with the 4 novel rows erased | `add_novel`/`add_coco` cannot be done by row edits (gradient rows < 0.01); here a row edit can work (gradient rows 0.18, intact 0.46) |
| new task `add_yoloe`: open-vocabulary YOLOE-11s, rows from text prompts | industrial open-vocabulary route; visual prompts (0.033) beat text (0.010) and gradient rows (0.020) |
| new baselines `lda` (Fisher rows, no gradients, via the kernel), `vprompt` (YOLOE visual prompts) | `imprint` breaks the base classes (retention 0.12-0.52); `lda` keeps them (0.999-1.000) |
| new reference `finetune` (USES GRADIENTS: ultralytics fine-tune of the whole model on the dev images) | the ceiling for the data. Its value depends on the recipe (see the table below) |
| Codex agent: `default_tools_approval_mode="approve"` for the kernel server | round 1: every Codex MCP call was "user cancelled" (codex issue #24135/#29857); verified fixed |
| agent prompt v2: hand-written optimisers (own gradient + Adam/SGD steps) count as gradient training; audit flag `manual optimiser`; kernel warns 5 calls before the limit if nothing is submitted | Sonnet trial 0 wrote a manual Adam loop; the local model used all 60 calls without submitting |
| text prompt v2: per-channel tables, rows as `{"channel": weight}` (missing = 0) | round 1: Sonnet/Codex replies had 78-90 numbers instead of 80, so most attempts were invalid |
| `yolo_core.raw_forward` drops mask coefficients | YOLOE checkpoints are segment models |

Smoke numbers (300 images per test split, `--test-limit 300`; **do not mix with full-test numbers**):

| task | none | imprint | lda | vprompt | gradlinear (grad) | finetune (grad) | intact |
|---|---|---|---|---|---|---|---|
| `add_novel` | 0 | 0.0004* | 0.0010 (ret 1.00) | - | 0.0044* | 0.067 (ret 0.36) / 0.020 kept rows (ret 0.76) | - |
| `relearn_novel` | 0 | 0.053 (ret 0.52) | 0.056 (ret 1.00) | - | 0.176 (ret 0.99) | 0.251 (ret 0.30) / 0.172 kept rows (ret 0.81) | 0.456 |
| `add_yoloe` | 0.010 | 0.003 | 0.002 | **0.033** | 0.020 | n/a | - |

\* round 1, full test. Read `relearn_novel` as: an LLM that beats `lda` (0.056) while keeping retention ~1 has done
something no closed-form baseline here does; `gradlinear` (0.18) is what gradients reach with the same rows and data.

## 1. Commit round 2 (once)

```bash
cd ~/WSProgramming
git status --short baggage/            # expect: modified bwsp/*.py, tests, README, commands.md, .gitignore, requirements; new
                                       # bwsp/yoloe.py, LITERATURE.md; untracked logs/ (your round-1 logs: add them if you want)
git add baggage/bwsp baggage/tests baggage/README.md baggage/commands.md baggage/LITERATURE.md baggage/.gitignore baggage/requirements.txt
git commit -m "bwsp round 2: relearn_novel and add_yoloe tasks, lda/vprompt/finetune baselines, codex MCP approval fix, prompt v2"
cd baggage
```

## 2. Checks (free, except one tiny Codex call)

```bash
python -m pytest -q tests 2>&1 | tee logs/tests_r2.txt                          # want: 39 passed
python -m bwsp.run_agent --check-sandbox 2>&1 | tee logs/check_sandbox_r2.txt   # want: SANDBOX OK
```

Local server: round 1's "qwen3-coder" runs were really served by `qwen4-35b-a3b-uncensored` (see `session.model_ids`). Check
what the server serves **before** every local run, and name the run after it:

```bash
curl -s http://127.0.0.1:8000/v1/models | python -m json.tool | grep '"id"'
```

To run Qwen3-Coder as planned (second terminal; it shares the 24 GB GPU with the kernel, round 1 had ~5 GB left):

```bash
cd ~/llama.cpp
./build/bin/llama-server -m ~/models/Qwen3-Coder-30B-A3B/qwen3-coder-30b-a3b-instruct-q4_k_m-00001-of-00004.gguf \
  -ngl 999 -c 65536 --jinja --host 127.0.0.1 --port 8000
```

## 3. Baselines on the full test sets (free; a few GPU hours in all)

The first `add_yoloe` command downloads `yoloe-11s-seg.pt` and the 572 MB MobileCLIP text encoder into `refs/yoloe/` (already
there on this machine) and caches the start model as `refs/yoloe_text.pt`.

```bash
python -m bwsp.run_agent --references        --tasks relearn_novel add_yoloe 2>&1 | tee logs/references_r2.txt
python -m bwsp.run_agent --agent oracle      --tasks relearn_novel           2>&1 | tee logs/agent_oracle_relearn.txt     # want: of_intact 1.000
python -m bwsp.run_agent --agent none        --tasks relearn_novel add_yoloe 2>&1 | tee logs/agent_none_r2.txt
python -m bwsp.run_agent --agent imprint     --tasks relearn_novel add_yoloe 2>&1 | tee logs/agent_imprint_r2.txt
python -m bwsp.run_agent --agent lda         --tasks relearn_novel add_yoloe add_novel add_coco 2>&1 | tee logs/agent_lda.txt
python -m bwsp.run_agent --agent vprompt     --tasks add_yoloe               2>&1 | tee logs/agent_vprompt.txt
python -m bwsp.run_agent --agent gradlinear  --tasks relearn_novel add_yoloe 2>&1 | tee logs/agent_gradlinear_r2.txt
python -m bwsp.run_agent --agent finetune    --tasks relearn_novel add_novel add_coco 2>&1 | tee logs/agent_finetune.txt
python -m bwsp.run_agent --agent finetune --ft-keep-head --tasks relearn_novel add_novel 2>&1 | tee logs/agent_finetune_keep.txt
python -m bwsp.run_text  --provider mock     --tasks relearn_novel --trials 1 2>&1 | tee logs/text_mock_r2.txt         # must equal imprint
```

Checks: `oracle` gives `of_intact 1.000`; `lda` retention ~1.0; `text_mock_r2` equals the `imprint` score of the same task.

## 4. Agent form, round 2 (main experiment). Pilot first, then 3 trials

Main task `relearn_novel`. One pilot per provider; after each, check `ledger.flags` (want none, or read the code if
`manual optimiser` shows), `tensors_changed`, `note`, and for Codex `mcp_calls` > 0 with no `user cancelled` in
`results/agent/<run>/<task>_t0/codex_events.jsonl`, and `codex_commands` empty.

```bash
python -m bwsp.run_agent --agent codex                --tasks relearn_novel --trials 1 2>&1 | tee logs/agent_codex_pilot_r2.txt
python -m bwsp.run_agent --agent claude --model sonnet --tasks relearn_novel --trials 1 2>&1 | tee logs/agent_claude_sonnet_pilot_r2.txt
python -m bwsp.run_agent --agent local --base-url http://127.0.0.1:8000/v1 --model qwen3-coder --tasks relearn_novel --trials 1 \
  2>&1 | tee logs/agent_local_pilot_r2.txt
```

Full runs (same budgets for every model: 2,000 forward units, 60 python calls):

```bash
for T in relearn_novel add_yoloe; do
  python -m bwsp.run_agent --agent claude --model sonnet --tasks $T --trials 3 2>&1 | tee logs/agent_claude_sonnet_$T.txt
  python -m bwsp.run_agent --agent claude --model opus   --tasks $T --trials 3 2>&1 | tee logs/agent_claude_opus_$T.txt
  python -m bwsp.run_agent --agent codex                 --tasks $T --trials 3 2>&1 | tee logs/agent_codex_$T.txt
  python -m bwsp.run_agent --agent local --base-url http://127.0.0.1:8000/v1 --model qwen3-coder --tasks $T --trials 3 \
    2>&1 | tee logs/agent_local_$T.txt
done
```

Repair tasks (never run with an LLM yet; `oracle` = 1.0 and `none` = 0.0 are in round-1 logs):

```bash
python -m bwsp.run_agent --agent claude --model sonnet --tasks repair_swap repair_scale repair_noise --trials 3 2>&1 | tee logs/agent_claude_sonnet_repair.txt
python -m bwsp.run_agent --agent codex                 --tasks repair_swap repair_scale repair_noise --trials 3 2>&1 | tee logs/agent_codex_repair.txt
```

Optional, the hard tasks (they now measure whether an agent can edit *features*: rows alone stay < 0.01):

```bash
python -m bwsp.run_agent --agent claude --model opus --tasks add_novel --trials 3 2>&1 | tee logs/agent_claude_opus_add_novel_r2.txt
```

## 5. Text form v2 (cheaper)

```bash
python -m bwsp.run_text --provider claude-cli --model sonnet --tasks relearn_novel --rounds 1 --trials 3 2>&1 | tee logs/text_sonnet_relearn_r1.txt
python -m bwsp.run_text --provider claude-cli --model sonnet --tasks relearn_novel --rounds 4 --trials 3 2>&1 | tee logs/text_sonnet_relearn_r4.txt
python -m bwsp.run_text --provider codex                     --tasks relearn_novel --rounds 4 --trials 3 2>&1 | tee logs/text_codex_relearn_r4.txt
python -m bwsp.run_text --provider openai --base-url http://127.0.0.1:8000/v1 --max-tokens 32000 \
  --tasks relearn_novel --rounds 1 --trials 3 2>&1 | tee logs/text_local_relearn_r1.txt
```

Round-1 local text replies hit the 16k-token cap (a thinking model); `--max-tokens 32000` needs a server context (`-c`) that
fits prompt + reply.

## 6. Collect

```bash
grep -h "SCORE" logs/agent_*r2*.txt logs/agent_*relearn*.txt logs/agent_*add_yoloe*.txt logs/agent_lda.txt logs/agent_vprompt.txt logs/agent_finetune*.txt
grep -h "^## .*mean over" logs/text_*relearn*.txt
grep -h "AUDIT" logs/agent_*.txt                     # read the flagged code in results/agent/<run>/<task>_t*/ledger.jsonl
```

## Notes

- Agent runs are scored on all test images (~18k), as in round 1. `--test-limit 300` is for debugging only.
- Prompt versions: agent and text are both `prompt_version` 2 in the records now; round-1 records are version 1. Do not pool them.
- `finetune` uses ultralytics' augmentation and 100 epochs (`--ft-epochs`); `--ft-freeze 22` trains only the head.
- Not done yet (see `LITERATURE.md`): threat-free images (SIXray negatives) for false-alarm metrics; a scanner-shift task with
  AdaBN as its baseline; RAXO-style prototypes for `add_yoloe`; an OpenEvolve-style outer loop.

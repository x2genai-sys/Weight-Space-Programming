# bwsp commands: still to run (updated 2026-12-28)

Run from `~/WSProgramming/baggage`, venv active, **one command at a time** (one GPU). Results land in
`results/agent/<run>/records.jsonl`; `python -m bwsp.collect` turns all of them into the tables of `results.md`.
**(free)** = no LLM calls. The local model is dropped for now; its code path is still there.

## Status

| experiment | state |
|---|---|
| tests (48 passed), `ridge` on `relearn_novel` and `add_novel` | done |
| Codex on `relearn_novel`, trials 0-2, after the sandbox fix | **done**: 0.051, 0.248, 0.243, none void |
| Codex trials 3-5; `--guide notes` | to run, section 1 (new) |
| baselines on the full test sets | to run, section 2 |
| `--guide program` on `add_yoloe` and `add_novel`; unguided `add_yoloe` with Opus and Codex | to run, section 3 |
| replay on other dev images and on a second network | to run, section 4 |
| repair tasks | to run, section 5 |

"To run" means that neither a record in `results/` nor a log in `logs/` exists for it.

## 0. Start

```bash
cd ~/WSProgramming/baggage && source ~/venvs/bwsp/bin/activate && mkdir -p logs
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv     # want: a few GB at most, near 0 %; else stop llama-server
python -m bwsp.run_agent --check-sandbox                            # want: SANDBOX OK
```

## 1. Is the gap knowledge or model? (LLM, `relearn_novel`)

Codex and the weaker Sonnet runs chose positives by cell position and tuned on the images they had fitted; every run above 0.26 used
box IoU and cross-validation instead (`results.md`, point 4). `--guide notes` tells the model these techniques, without giving it
the `ridge` source. If the scores rise to about 0.37, the gap was know-how.

First bring unguided Codex to 6 trials, as for Opus and Sonnet:

```bash
python -m bwsp.run_agent --agent codex                 --tasks relearn_novel --trials 3 --first-trial 3 2>&1 | tee logs/agent_codex_relearn_r3_t345.txt
python -m bwsp.run_agent --agent codex  --guide notes  --tasks relearn_novel --trials 3 2>&1 | tee logs/agent_codex_relearn_notes.txt
python -m bwsp.run_agent --agent claude --model sonnet --guide notes --tasks relearn_novel --trials 3 2>&1 | tee logs/agent_claude_sonnet_relearn_notes.txt
```

## 2. Baselines on the full test sets (free)

`ridge` on `relearn_novel` and `add_novel` is already done (`logs/agent_ridge_relearn_novel.txt`, `logs/agent_ridge_add_novel.txt`).

These decide whether "better than gradients" holds: `gradlinear` and `finetune` have no full-test score on `relearn_novel` yet.

```bash
python -m bwsp.run_agent --agent ridge      --tasks add_yoloe add_coco                  2>&1 | tee logs/agent_ridge_yoloe_coco.txt
python -m bwsp.run_agent --agent lda        --tasks relearn_novel add_novel add_yoloe   2>&1 | tee logs/agent_lda.txt
python -m bwsp.run_agent --agent vprompt    --tasks add_yoloe                           2>&1 | tee logs/agent_vprompt.txt
python -m bwsp.run_agent --agent none       --tasks add_yoloe                           2>&1 | tee logs/agent_none_yoloe.txt
python -m bwsp.run_agent --agent gradlinear --tasks relearn_novel add_yoloe             2>&1 | tee logs/agent_gradlinear_r3.txt
python -m bwsp.run_agent --agent finetune   --tasks relearn_novel add_novel             2>&1 | tee logs/agent_finetune.txt
```

## 3. Beat `ridge`: the LLM starts from the program (LLM, main experiment)

`add_novel` and `add_yoloe` have the most room. The question is whether the LLM improves on the program it is given.

```bash
python -m bwsp.run_agent --agent claude --model opus   --guide program --tasks add_yoloe add_novel --trials 3 2>&1 | tee logs/agent_claude_opus_program.txt
python -m bwsp.run_agent --agent codex                 --guide program --tasks add_yoloe add_novel --trials 3 2>&1 | tee logs/agent_codex_program.txt
python -m bwsp.run_agent --agent claude --model sonnet --guide program --tasks add_yoloe add_novel --trials 3 2>&1 | tee logs/agent_claude_sonnet_program.txt
```

Unguided counterpart for `add_yoloe` (Sonnet has its 3 trials; the Opus run was interrupted):

```bash
python -m bwsp.run_agent --agent claude --model opus --tasks add_yoloe --trials 3 2>&1 | tee logs/agent_claude_opus_add_yoloe.txt
python -m bwsp.run_agent --agent codex               --tasks add_yoloe --trials 3 2>&1 | tee logs/agent_codex_add_yoloe.txt
```

## 4. Do the programs generalise? (free)

All trials so far used the same 40 dev images (`--dev-seed 0`). This reruns the three programs of one Opus run, unchanged, on other
images, with `ridge` beside them. `new errors in replay` in the output means that a program did not survive the change.

```bash
for S in 1 2; do
  python -m bwsp.run_agent --agent ridge --tasks relearn_novel --dev-seed $S 2>&1 | tee logs/agent_ridge_dev$S.txt
  for T in 0 1 2; do
    python -m bwsp.run_agent --agent replay --replay results/agent/claude_opus_1798091472/relearn_novel_t$T \
      --tasks relearn_novel --dev-seed $S 2>&1 | tee logs/replay_opus_t${T}_dev$S.txt
  done
done
```

On an independently trained network (WeightCode's reuse test). The training is ordinary gradient setup; the seed-0 network took
about 50 minutes:

```bash
python -m bwsp.train_refs --which full12 --epochs 50 --seed 1 --refs refs_s1 2>&1 | tee logs/train_full12_s1.txt
python -m bwsp.run_agent --agent ridge --tasks relearn_novel --refs refs_s1   2>&1 | tee logs/agent_ridge_net1.txt
for T in 0 1 2; do
  python -m bwsp.run_agent --agent replay --replay results/agent/claude_opus_1798091472/relearn_novel_t$T \
    --tasks relearn_novel --refs refs_s1 2>&1 | tee logs/replay_opus_t${T}_net1.txt
done
```

## 5. If there is time: repair tasks (LLM, never run with one)

```bash
python -m bwsp.run_agent --agent claude --model opus --tasks repair_swap repair_scale repair_noise --trials 3 2>&1 | tee logs/agent_claude_opus_repair.txt
python -m bwsp.run_agent --agent codex               --tasks repair_swap repair_scale repair_noise --trials 3 2>&1 | tee logs/agent_codex_repair.txt
```

## 6. Update results.md (free; any time, also between runs)

```bash
python -m bwsp.collect
```

It rewrites only the generated tables; the text above them is yours. Read any code listed under "Audit flags" before using that score.

## 7. Commit

```bash
git add commands.md results.md logs
git status --short .        # check: only these files
git commit -m "bwsp: Codex relearn_novel results, updated commands"
```

## Notes

- Do not choose programs, settings or trials by their test score. Settings come from the dev images, as in the programs themselves.
- Codex does not report which model served a run; pass `--model <name>` to pin it.
- A Codex trial on `relearn_novel` took 3 to 5 minutes; Opus 3 to 18, Sonnet 1 to 9 (session only, scoring comes on top).
- Claude trials so far cost (notional, subscription) about $0.56 each with Opus and $0.15 with Sonnet on `relearn_novel`.
- To stop a loop, press Ctrl-C until the prompt is back; one Ctrl-C only ends the current run.

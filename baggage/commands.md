# bwsp commands (persistent log)

This file is a log, not a to-do list. Each round is written once and appended below the older ones; old rounds are not
edited, except for a "Status" line added under a section when its runs finish. Run from `~/WSProgramming/baggage`, venv active,
**one command at a time** (one GPU). Results land in `results/agent/<run>/records.jsonl`; `python -m bwsp.collect` turns all of
them into the tables of `results.md`. **(free)** = no LLM calls. The local model is dropped; its code path is still there.

## Status (as of 2026-12-30, evening)

| experiment | state |
|---|---|
| tests (48 passed), `ridge` on `relearn_novel`, `add_novel`, `add_yoloe`, `add_coco`; `lda`, `vprompt`, `none`, `finetune` (round 2) | done |
| Codex trials 3-5 on `relearn_novel`; `--guide notes` (Codex 3, Sonnet 3) | done (`logs/agent_codex_relearn_r3_t345.txt`, `logs/agent_codex_relearn_notes.txt`, `logs/agent_claude_sonnet_relearn_notes.txt`) |
| `--guide program` on `add_yoloe` and `add_novel` (Opus) | done, 6 trials each |
| `--guide program` (Sonnet) on `add_yoloe` and `add_novel` | done, round 3 (3 trials each) |
| `--guide program` (Codex) on `add_yoloe` and `add_novel` | run, but all 6 trials VOID: "workspace is out of credits" before any tool call; repeat when the account has credit |
| unguided `add_yoloe`: Codex | done, 3 valid trials (`logs/agent_codex_add_yoloe.txt`) |
| unguided `add_yoloe`: Opus | done, 3 trials (`logs/agent_claude_opus_add_yoloe.txt`) |
| `gradlinear` on `relearn_novel` and `add_yoloe` | done, 1 trial each |
| replay on other dev images and on a second network | not run (round 3 steps 4 and 5) |
| repair tasks | to run, later |

"To run" means that neither a record in `results/` nor a log in `logs/` exists for it.

## Standing commands (used by every round)


```bash
cd ~/WSProgramming/baggage && source ~/venvs/bwsp/bin/activate && mkdir -p logs
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv     # want: a few GB at most, near 0 %; else stop llama-server
python -m bwsp.run_agent --check-sandbox                            # want: SANDBOX OK
```

```bash
python -m bwsp.collect
```

It rewrites only the generated tables; the text above them is yours. Read any code listed under "Audit flags" before using that score.

```bash
git add commands.md results.md logs
git status --short .        # check: only these files
git commit -m "bwsp: Codex relearn_novel results, updated commands"
```

- Do not choose programs, settings or trials by their test score. Settings come from the dev images, as in the programs themselves.
- Codex does not report which model served a run; pass `--model <name>` to pin it.
- A Codex trial on `relearn_novel` took 3 to 5 minutes; Opus 3 to 18, Sonnet 1 to 9 (session only, scoring comes on top).
- Claude trials so far cost (notional, subscription) about $0.56 each with Opus and $0.15 with Sonnet on `relearn_novel`.
- To stop a loop, press Ctrl-C until the prompt is back; one Ctrl-C only ends the current run.

## Round 2 (written 2026-12-28)

### 1. Is the gap knowledge or model? (LLM, `relearn_novel`)

*Status 2026-12-30: done. Codex trials 3-5, Codex `--guide notes`, Sonnet `--guide notes` all have records and logs.*


Codex and the weaker Sonnet runs chose positives by cell position and tuned on the images they had fitted; every run above 0.26 used
box IoU and cross-validation instead (`results.md`, point 4). `--guide notes` tells the model these techniques, without giving it
the `ridge` source. If the scores rise to about 0.37, the gap was know-how.

First bring unguided Codex to 6 trials, as for Opus and Sonnet:

```bash
python -m bwsp.run_agent --agent codex                 --tasks relearn_novel --trials 3 --first-trial 3 2>&1 | tee logs/agent_codex_relearn_r3_t345.txt
python -m bwsp.run_agent --agent codex  --guide notes  --tasks relearn_novel --trials 3 2>&1 | tee logs/agent_codex_relearn_notes.txt
python -m bwsp.run_agent --agent claude --model sonnet --guide notes --tasks relearn_novel --trials 3 2>&1 | tee logs/agent_claude_sonnet_relearn_notes.txt
```


### 2. Baselines on the full test sets (free)

*Status 2026-12-30: done for `ridge` (add_coco, add_yoloe), `lda`, `vprompt`, `none` (add_yoloe), `finetune`. Not yet: `gradlinear` on `relearn_novel` and `add_yoloe`; it moved to round 3.*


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


### 3. Beat `ridge`: the LLM starts from the program (LLM, main experiment)

*Status 2026-12-30: Opus done (6 trials each). Sonnet done (round 3, 3 trials each). Codex void (out of credits), to repeat. Unguided Opus and Codex `add_yoloe` done (round 3).*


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


### 4. Do the programs generalise? (free)

*Status 2026-12-30: not run. Moved to round 3.*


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


### 5. If there is time: repair tasks (LLM, never run with one)

*Status 2026-12-30: not run. Later.*


```bash
python -m bwsp.run_agent --agent claude --model opus --tasks repair_swap repair_scale repair_noise --trials 3 2>&1 | tee logs/agent_claude_opus_repair.txt
python -m bwsp.run_agent --agent codex               --tasks repair_swap repair_scale repair_noise --trials 3 2>&1 | tee logs/agent_codex_repair.txt
```



## Round 3 (written 2026-12-30)

Today, in this order, one after the other. Check each finished before starting the next: `tail -n 3 logs/<file>`.

**Step 0.** Wait for the running job (unguided Codex `add_yoloe`, section 3 of round 2) to finish. It writes
`results/agent/codex_1798606702/` and `logs/agent_codex_add_yoloe.txt`. Do not start a second GPU job before it ends.

*Status 2026-12-30: done. The Codex job finished (3 valid trials, `logs/agent_codex_add_yoloe.txt`).*

**Step 1 (free, no LLM; reference with gradients).** `gradlinear` on the two tasks it lacks on the full test:

*Status 2026-12-30: done. `relearn_novel` 0.165 (1 trial), `add_yoloe` 0.018 (1 trial).*

```bash
python -m bwsp.run_agent --agent gradlinear --tasks relearn_novel add_yoloe 2>&1 | tee logs/agent_gradlinear_r3.txt
```

**Step 2 (LLM).** Unguided Opus on `add_yoloe`, the rerun of the interrupted one (its old log is empty and is overwritten):

*Status 2026-12-30: done. Opus unguided `add_yoloe` 0.070 (3 trials, 0.057-0.081).*

```bash
python -m bwsp.run_agent --agent claude --model opus --tasks add_yoloe --trials 3 2>&1 | tee logs/agent_claude_opus_add_yoloe.txt
```

**Step 3 (LLM).** The Sonnet and Codex counterparts of the Opus `--guide program` runs (section 3, round 2):

*Status 2026-12-30: Sonnet done (`add_yoloe` 0.054, `add_novel` 0.021, 3 trials each). Codex void: all 6 trials stopped with "workspace is out of credits" before any tool call. Repeat the Codex line when the account has credit.*

```bash
python -m bwsp.run_agent --agent claude --model sonnet --guide program --tasks add_yoloe add_novel --trials 3 2>&1 | tee logs/agent_claude_sonnet_program.txt
python -m bwsp.run_agent --agent codex                 --guide program --tasks add_yoloe add_novel --trials 3 2>&1 | tee logs/agent_codex_program.txt
```

**Step 4 (free, no LLM).** Do the programs generalise? Section 4 of round 2, unchanged, on dev seeds 1 and 2 (8 runs):

*Status 2026-12-30: not run.*

```bash
for S in 1 2; do
  python -m bwsp.run_agent --agent ridge --tasks relearn_novel --dev-seed $S 2>&1 | tee logs/agent_ridge_dev$S.txt
  for T in 0 1 2; do
    python -m bwsp.run_agent --agent replay --replay results/agent/claude_opus_1798091472/relearn_novel_t$T \
      --tasks relearn_novel --dev-seed $S 2>&1 | tee logs/replay_opus_t${T}_dev$S.txt
  done
done
```

**Step 5 (free, 50 minutes GPU, only if time is left).** The second network of section 4, round 2. Run it alone:

*Status 2026-12-30: not run.*

```bash
python -m bwsp.train_refs --which full12 --epochs 50 --seed 1 --refs refs_s1 2>&1 | tee logs/train_full12_s1.txt
python -m bwsp.run_agent --agent ridge --tasks relearn_novel --refs refs_s1   2>&1 | tee logs/agent_ridge_net1.txt
for T in 0 1 2; do
  python -m bwsp.run_agent --agent replay --replay results/agent/claude_opus_1798091472/relearn_novel_t$T \
    --tasks relearn_novel --refs refs_s1 2>&1 | tee logs/replay_opus_t${T}_net1.txt
done
```

**After today.** Repair tasks (round 2, section 5) are LLM runs and are left for a later day.

**Then, after every step.** Update `results.md` with `python -m bwsp.collect` (free), read the audit flags it lists, and update
the status table at the top of this file and the "Where we stand" text in `results.md`.

**Cost and time (notional, from the records).** Opus trials on `add_yoloe` and `add_novel` took about 20 to 45 minutes each, at about
$1.8 a trial on `add_novel` (notes, not the subscription bill). Codex trials on `relearn_novel` took about 4 minutes. Sonnet about
$0.2 a trial. Plan for several hours for steps 2 and 3 together.

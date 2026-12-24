# bwsp commands: round 3 (2026-12-24)

Run from `~/WSProgramming/baggage`, venv active, **one command at a time** (one GPU). Results land in
`results/agent/<run>/records.jsonl`; `python -m bwsp.collect` turns all of them into the tables of `results.md`.
**(free)** = no LLM calls. The local model is dropped for now; its code path is still there.

## What changed since round 2

| change | why |
|---|---|
| **Codex kernel no longer dies** (`--die-with-parent` removed for Codex only) | all 6 `relearn_novel` Codex trials lost the kernel mid-run ("Transport closed"): Linux kills the sandbox when the Codex *thread* that started it exits. Checked with a real Codex session: 35 s call, then submit, fine. Those trials are void, not zeros |
| new baseline `ridge` | the recipe Claude's best programs share, as one closed-form script without an LLM. It is far above `lda` on `relearn_novel` and is **now the number an LLM has to beat** there |
| new agent `replay` | reruns a kept agent program without the LLM on other dev images or another network (WeightCode, arXiv 2611.25476) |
| new option `--guide notes` / `--guide program` | puts techniques from the papers and our own best runs (and, with `program`, the `ridge` source) into the prompt. A separate condition: never pooled with unguided runs |
| scoring: one pass per model instead of two, start/clean scores cached in `.bwsp_cache/eval`, threaded image loading | less waiting; same numbers (tests) |
| running outside the venv stops with a clear message | the `add_yoloe` runs of 23 Dec 16:37 crashed with the conda Python |

The unguided prompt is unchanged (version 2), so today's Codex runs compare directly with the existing 6 Opus and 6 Sonnet trials.

## 0. Start

Stop `llama-server` first (Ctrl-C in its terminal). It holds about 22 GB of the 24 GB, and something was still sending it requests.

```bash
cd ~/WSProgramming/baggage && source ~/venvs/bwsp/bin/activate && mkdir -p logs
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv     # want: a few GB at most, near 0 %
python -m pytest -q tests 2>&1 | tee logs/tests_r3.txt              # want: 48 passed
python -m bwsp.run_agent --check-sandbox                            # want: SANDBOX OK
```

## 1. Baselines on the full test sets (free)

`ridge` on `relearn_novel` and `add_novel` is already done (`logs/agent_ridge_relearn_novel.txt`, `logs/agent_ridge_add_novel.txt`).

```bash
python -m bwsp.run_agent --agent ridge      --tasks add_yoloe add_coco                  2>&1 | tee logs/agent_ridge_yoloe_coco.txt
python -m bwsp.run_agent --agent lda        --tasks relearn_novel add_novel add_yoloe   2>&1 | tee logs/agent_lda.txt
python -m bwsp.run_agent --agent vprompt    --tasks add_yoloe                           2>&1 | tee logs/agent_vprompt.txt
python -m bwsp.run_agent --agent none       --tasks add_yoloe                           2>&1 | tee logs/agent_none_yoloe.txt
python -m bwsp.run_agent --agent gradlinear --tasks relearn_novel add_yoloe             2>&1 | tee logs/agent_gradlinear_r3.txt
python -m bwsp.run_agent --agent finetune   --tasks relearn_novel add_novel             2>&1 | tee logs/agent_finetune.txt
```

## 2. Codex, the missing column (LLM)

One trial first. It must show a score and no `VOID`; then the other two.

```bash
python -m bwsp.run_agent --agent codex --tasks relearn_novel --trials 1                 2>&1 | tee logs/agent_codex_relearn_r3_t0.txt
python -m bwsp.run_agent --agent codex --tasks relearn_novel --trials 2 --first-trial 1 2>&1 | tee logs/agent_codex_relearn_r3_t12.txt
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

`Related_WSP/` holds three cloned git repositories and PDFs: leave it out (or add it to `.gitignore`).

```bash
git add bwsp tests commands.md results.md README.md LITERATURE.md logs
git status --short .        # check: no Related_WSP, no weights
git commit -m "bwsp round 3: codex sandbox fix, ridge baseline, program replay, prompt guide, results.md"
```

## Notes

- Do not choose programs, settings or trials by their test score. Settings come from the dev images, as in the programs themselves.
- Codex does not report which model served a run; pass `--model <name>` to pin it.
- Claude trials so far cost (notional, subscription) about $0.56 each with Opus and $0.15 with Sonnet on `relearn_novel`.
- To stop a loop, press Ctrl-C until the prompt is back; one Ctrl-C only ends the current run.

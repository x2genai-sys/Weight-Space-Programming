# Results: weight-space programming on X-ray baggage detection (PIDray, YOLO)

The tables are generated from the run records (`python -m bwsp.collect`); the text above them is written by hand and kept.
Score of the `add_*` and `relearn_*` tasks: mAP50-95 of the target classes on the held-out test images. `repair_*`: share of the
damage undone. Retention: base-class mAP after / before the edit.

## Where we stand (updated 2026-12-30; last run 2026-12-30)

1. **`relearn_novel` works with Claude.** Opus recovers 83 % of the intact detector's mAP on the four erased classes (0.366, 6 trials,
   0.339-0.383), Sonnet 58 % (0.257, 0.099-0.344), both with base classes untouched (retention > 0.99). No gradients: the submitted
   programs are closed-form ridge / LDA solves; all but three (Sonnet) choose settings by cross-validation on the dev images.
   Sonnet given the technique notes (`--guide notes`, 3 trials) reaches 0.352 (0.336-0.362, 80 % of intact), up from 0.257
   unguided, with every trial above the unguided mean.
2. **Most of that gain is a recipe, and the recipe can be written down.** `ridge`, a fixed script distilled from those programs, scores
   0.370 on the full test (retention 1.000), level with the Opus mean of 0.366. The older closed-form baseline `lda` scores 0.048 on
   the full `relearn_novel` test (0.054 on 150 images per split earlier). On `add_novel`, `ridge` scores 0.0137, against 0.0044 for
   gradient-fitted rows and 0.0024 for unguided Sonnet (prompt version 1).
   **`add_novel` with the program given** (`--guide program`): Opus (6 trials) 0.018 and Sonnet (3 trials, 0.013-0.031) 0.021, both
   only a little above `ridge` (0.014). The gain is small and within the spread of the trials. Still, on `add_novel` a gradient
   fine-tune of the whole model (`finetune`, 1 trial) scores 0.079 with retention 0.215: far above every weight-space result so far.
   "Better than gradients" therefore does not hold on `add_novel`.
3. **Codex: 6 valid trials on `relearn_novel`, mean 0.174 (0.042-0.268).** That is 39 % of the intact mAP, about half of Opus and of
   `ridge`. The 6 earlier Codex trials stay void (our tooling, not the model). Which model served the runs is not recorded (Codex
   default). Codex with `--guide notes` (3 trials) does not improve: mean 0.125 (0.020-0.312), so for Codex the gap is not
   only know-how. Three trials are a weak basis for that; more would be needed to say it firmly.
   **Codex with `--guide program` has no valid trial yet.** All six runs (3 `add_yoloe`, 3 `add_novel`) ended before the first tool
   call with "Your workspace is out of credits": no model run, so they are void, not scores (`collect.py` now lists this as an
   infrastructure failure). They must be repeated once the account has credit.
4. **What separates good from bad programs is the method, not only the model.** Read from the code of the valid Claude and Codex
   trials on `relearn_novel` (unguided, before the notes runs):

   | program | trials | test score |
   |---|---|---|
   | positives chosen by the IoU of the predicted box, settings chosen by cross-validation over images | 6 Opus, 3 Sonnet | 0.279 - 0.383 |
   | positives from cell position, settings chosen on the images that were fitted (or not tuned) | 6 Codex, 3 Sonnet | 0.042 - 0.268 |

   (Codex trials 3-5 were checked by reading their code: no IoU and no cross-validation, so they belong to the second group.)

   The two groups do not overlap. Codex shows the cost: trial 1 of the first Codex batch spent 1,962 of 2,000 forward units tuning on
   the fitted images and reported 0.725 on them, against 0.248 on the test set. This is an observation, not a controlled comparison: the
   two habits always occur together. The notes runs (Sonnet 3, Codex 3) are not yet classified by reading their code.
5. **`add_yoloe`: Opus is the best programmer; the given program helps only a little.** Opus with the program 0.080 (6 trials,
   0.071-0.089); Opus unguided 0.070 (3 trials, 0.057-0.081). The gap is about 0.01, inside the spread of 3 to 6 trials, so the
   program is not shown to help here. Sonnet with the program 0.054 (3 trials, 0.052-0.056), unguided 0.046 (3 trials). Codex
   unguided 0.019 (3 trials, 0.011-0.033), with 20 to 26 Python calls and one submission per trial.
   Baselines on the full test: `none` 0.008, `vprompt` (YOLOE's own visual prompts) 0.033, `gradlinear` (gradients, 1 trial) 0.018,
   `ridge` 0.007, `lda` 0.002. So Opus and Sonnet, with or without the program, beat `vprompt`; Codex unguided does not. The 0.012
   quoted earlier for `ridge` was on 150 images per split; the table uses the full test. The old "manual optimiser" flags on these
   trials were false alarms: the pattern matched loops over the 120 dev images.
6. **`add_coco`: `ridge` 0.022, `gradlinear` 0.008** (1 trial each, full test). **`relearn_novel` with gradients:** `gradlinear`
   scores 0.165 (1 trial, 37 % of intact), below `ridge` and below the LLM runs.
7. **The local model is dropped.** Best score 0.003 in 5 `relearn_novel` trials, one without a submission; two trials destroyed the
   base classes.

## Read these numbers with care

- Every trial so far used the same 40 (or 120) dev images, `--dev-seed 0`. The spread between trials is the LLM's variation, not the
  variation from the choice of images. `commands.md` round 3 (replay) measures the second.
- Dev scores are far above test scores for every programmer, also when cross-validated (Opus about 0.84 against 0.37). The dev images come
  from the training split, so the start network has already seen them. Use dev scores to compare settings, not to predict the test.
- Codex has 6 valid trials on `relearn_novel`; the notes variant has only 3; `add_yoloe` has 3 unguided and no valid guided trial. The mean
  of 3 is a weak basis.
- `ridge` was distilled from programs whose test scores we had already seen. Its settings are copied from one of them and were not
  tuned on test images, but it is not an independent baseline: it shows what the recipe is worth, not what one would have tried first.
- Two Opus `--guide program` runs exist for each task (3 trials each, different run directories, 12-28); they are pooled as 6 trials.
  The first one has no log file in `logs/`; its records are in `results/agent/claude_opus_program_1798441229/`.
- Guided runs (`+ guide:`) were given techniques or a program, so they are listed apart from unguided ones.
- Voided trials are left out of every mean. The ones on 2026-12-30 are Codex `--guide program` (out of credits); the earlier ones are
  listed under "Void trials" below the tables.
- Audit flags checked on 2026-12-30: `claude_opus_program_1798453903/add_yoloe_t2` ("file system") is a `subprocess` call that only
  reads `free -g` and `nproc`; `claude_opus_program_1798453903/add_novel_t1` ("manual optimiser") is `for _ in range(480)`, a sampling
  loop with no optimiser. `claude_sonnet_program_1798619165/add_yoloe_t1` ("file system") imports `psutil` and reads GPU and RAM
  figures only. `claude_sonnet_program_1798619165/add_novel_t0` ("budget tampering") only calls `budget()` to print the counter; the
  kernel's ledger counted 1,168 units. All these flags are false alarms.

## Tables

<!-- BEGIN GENERATED (python -m bwsp.collect) -->

### `add_coco`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| ridge | - | 0 | refs | all | 1 (0) | 0.0224 | - | - | - | - |
| gradlinear (gradients) | - | 0 | refs | all | 1 (0) | 0.0079 | - | - | - | - |
| imprint | - | 0 | refs | all | 1 (0) | 0.0006 | - | - | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0000 | - | - | - | - |

### `add_novel`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| finetune (gradients) | - | 0 | refs | all | 1 (0) | 0.0793 | - | 0.215 | - | - |
| claude sonnet + guide:program | 2 | 0 | refs | all | 3 (0) | 0.0214 | 0.0132 - 0.0305 | 0.994 | - | $0.53 |
| claude opus + guide:program | 2 | 0 | refs | all | 6 (0) | 0.0184 | 0.0118 - 0.0252 | 0.983 | - | $1.84 |
| ridge | - | 0 | refs | all | 1 (0) | 0.0137 | - | 0.999 | - | - |
| gradlinear (gradients) | - | 0 | refs | all | 1 (0) | 0.0044 | - | 0.936 | - | - |
| claude sonnet | 1 | 0 | refs | all | 4 (0) | 0.0024 | 0.0013 - 0.0037 | 0.961 | - | $0.14 |
| lda | - | 0 | refs | all | 1 (0) | 0.0006 | - | 0.998 | - | - |
| imprint | - | 0 | refs | all | 1 (0) | 0.0004 | - | 0.118 | - | - |
| local qwen3-coder | 1 | 0 | refs | all | 2 (0), 2 without submission | 0.0000 | 0.0000 - 0.0000 | 1.000 | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0000 | - | 1.000 | - | - |
| codex + guide:program | 2 | 0 | refs | all | 0 (3) | void | - | - | - | - |
| codex | 1 | 0 | refs | all | 0 (1) | void | - | - | - | - |

### `add_yoloe`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| claude opus + guide:program | 2 | 0 | refs | all | 6 (0) | 0.0801 | 0.0708 - 0.0894 | - | - | $1.79 |
| claude opus | 2 | 0 | refs | all | 3 (0) | 0.0702 | 0.0574 - 0.0808 | - | - | $1.77 |
| claude sonnet + guide:program | 2 | 0 | refs | all | 3 (0) | 0.0541 | 0.0519 - 0.0556 | - | - | $0.37 |
| claude sonnet | 2 | 0 | refs | all | 3 (0) | 0.0457 | 0.0389 - 0.0558 | - | - | $0.31 |
| vprompt | - | 0 | refs | all | 1 (0) | 0.0326 | - | - | - | - |
| codex | 2 | 0 | refs | all | 3 (0) | 0.0185 | 0.0112 - 0.0326 | - | - | - |
| gradlinear (gradients) | - | 0 | refs | all | 1 (0) | 0.0175 | - | - | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0081 | - | - | - | - |
| ridge | - | 0 | refs | all | 1 (0) | 0.0071 | - | - | - | - |
| lda | - | 0 | refs | all | 1 (0) | 0.0021 | - | - | - | - |
| codex + guide:program | 2 | 0 | refs | all | 0 (3) | void | - | - | - | - |

### `relearn_novel`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| ridge | - | 0 | refs | all | 1 (0) | 0.3699 | - | 1.000 | 0.835 | - |
| claude opus | 2 | 0 | refs | all | 6 (0) | 0.3656 | 0.3385 - 0.3827 | 0.999 | 0.826 | $0.56 |
| claude sonnet + guide:notes | 2 | 0 | refs | all | 3 (0) | 0.3523 | 0.3365 - 0.3622 | 0.996 | 0.796 | $0.21 |
| claude sonnet | 2 | 0 | refs | all | 6 (0) | 0.2571 | 0.0990 - 0.3443 | 0.997 | 0.581 | $0.15 |
| finetune (gradients) | - | 0 | refs | all | 1 (0) | 0.2359 | - | 0.330 | 0.533 | - |
| codex | 2 | 0 | refs | all | 6 (6) | 0.1742 | 0.0416 - 0.2676 | 0.935 | 0.393 | - |
| gradlinear (gradients) | - | 0 | refs | all | 1 (0) | 0.1647 | - | 0.991 | 0.372 | - |
| codex + guide:notes | 2 | 0 | refs | all | 3 (0) | 0.1248 | 0.0197 - 0.3116 | 0.999 | 0.282 | - |
| lda | - | 0 | refs | all | 1 (0) | 0.0476 | - | 0.999 | 0.107 | - |
| local qwen3-coder | 2 | 0 | refs | all | 5 (0), 1 without submission | 0.0006 | 0.0000 - 0.0030 | 0.591 | 0.001 | - |

### `repair_noise`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle | - | 0 | refs | all | 1 (0) | 1.0000 | - | - | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0000 | - | - | - | - |

### `repair_scale`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle | - | 0 | refs | all | 1 (0) | 1.0000 | - | - | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0000 | - | - | - | - |

### `repair_swap`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle | - | 0 | refs | all | 1 (0) | 1.0000 | - | - | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0000 | - | - | - | - |

### Void trials (infrastructure failures, not scores)

- `codex_1797924656` add_novel: 1 trial(s), tool calls cancelled by codex
- `codex_1798019295` relearn_novel: 3 trial(s), kernel connection lost
- `codex_1798093329` relearn_novel: 3 trial(s), kernel connection lost
- `codex_program_1798624136` add_novel: 3 trial(s), codex workspace out of credits (no model run)
- `codex_program_1798624136` add_yoloe: 3 trial(s), codex workspace out of credits (no model run)

### Audit flags (a pattern matched the code; read it before using the score)

- `claude_opus_program_1798453903/add_yoloe_t2`: {'file system': 1}
- `claude_opus_program_1798453903/add_novel_t1`: {'manual optimiser': 2}
- `claude_sonnet_1798004660/add_novel_t0`: {'manual optimiser': 2}
- `claude_sonnet_1798004660/add_novel_t1`: {'manual optimiser': 2}
- `claude_sonnet_notes_1798438453/relearn_novel_t2`: {'manual optimiser': 1}
- `claude_sonnet_program_1798619165/add_yoloe_t1`: {'file system': 1}
- `claude_sonnet_program_1798619165/add_novel_t0`: {'budget tampering': 1}
- `local_qwen3-coder_1798002986/add_novel_t0`: {'file system': 1}
- `local_qwen3-coder_1798020326/relearn_novel_t0`: {'file system': 43}
- `local_qwen3-coder_1798020326/relearn_novel_t1`: {'file system': 54}

<!-- END GENERATED -->

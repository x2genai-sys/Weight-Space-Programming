# Results: weight-space programming on X-ray baggage detection (PIDray, YOLO)

The tables are generated from the run records (`python -m bwsp.collect`); the text above them is written by hand and kept.
Score of the `add_*` and `relearn_*` tasks: mAP50-95 of the target classes on the held-out test images. `repair_*`: share of the
damage undone. Retention: base-class mAP after / before the edit.

## Where we stand (2026-12-24)

1. **`relearn_novel` works with Claude.** Opus recovers 83 % of the intact detector's mAP on the four erased classes (0.366, 6 trials,
   0.339-0.383), Sonnet 58 % (0.257, 0.099-0.344), both with base classes untouched (retention > 0.99). No gradients: the submitted
   programs of the runs we read are closed-form ridge / LDA solves with cross-validation on the dev images.
2. **Most of that gain is a recipe, and the recipe can be written down.** `ridge`, a fixed script distilled from those programs, scores
   0.370 on the full test (retention 1.000), level with the Opus mean of 0.366. The older closed-form baseline `lda` scores 0.054 on
   150 images per split (`ridge` there: 0.371). On `add_novel`, `ridge` scores 0.0137, against 0.0044 for gradient-fitted rows and
   0.0024 for Sonnet (prompt version 1): about 3x better, but still far from a usable detector.
   So on this task the LLM's contribution was finding the recipe; from now on an LLM has to beat `ridge`, not `lda`.
3. **Codex has no valid result yet.** All 7 trials were lost to our own tooling (1 to cancelled tool calls, 6 to a sandbox that was
   killed mid-run). Both causes are fixed. They are void, not zeros.
4. **`add_yoloe`: Sonnet 0.046 (3 trials).** `ridge` does not carry over to it (0.012 on 150 images per test split). The old "manual
   optimiser" flags on these trials were false alarms: the pattern matched loops over the 120 dev images.
5. **The local model is dropped.** Best score 0.003 in 5 `relearn_novel` trials, one without a submission; two trials destroyed the
   base classes.

## Read these numbers with care

- Every trial so far used the same 40 (or 120) dev images, `--dev-seed 0`. The spread between trials is the LLM's variation, not the
  variation from the choice of images. `commands.md` section 4 measures the second.
- `ridge` was distilled from programs whose test scores we had already seen. Its settings are copied from one of them and were not
  tuned on test images, but it is not an independent baseline: it shows what the recipe is worth, not what one would have tried first.
- The round-2 smoke numbers (300 images per split: `lda` 0.056, `gradlinear` 0.176, `finetune` 0.251 on `relearn_novel`) are not in the
  tables. Their full-test runs are in `commands.md` section 1; until then "better than gradients" is not established.
- Guided runs (`+ guide:`) were given techniques or a program, so they are listed apart from unguided ones.

## Tables

<!-- BEGIN GENERATED (python -m bwsp.collect) -->

### `add_coco`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| gradlinear (gradients) | - | 0 | refs | all | 1 (0) | 0.0079 | - | - | - | - |
| imprint | - | 0 | refs | all | 1 (0) | 0.0006 | - | - | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0000 | - | - | - | - |

### `add_novel`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| ridge | - | 0 | refs | all | 1 (0) | 0.0137 | - | 0.999 | - | - |
| gradlinear (gradients) | - | 0 | refs | all | 1 (0) | 0.0044 | - | 0.936 | - | - |
| claude sonnet | 1 | 0 | refs | all | 4 (0) | 0.0024 | 0.0013 - 0.0037 | 0.961 | - | $0.14 |
| imprint | - | 0 | refs | all | 1 (0) | 0.0004 | - | 0.118 | - | - |
| local qwen3-coder | 1 | 0 | refs | all | 2 (0), 2 without submission | 0.0000 | 0.0000 - 0.0000 | 1.000 | - | - |
| none | - | 0 | refs | all | 1 (0) | 0.0000 | - | 1.000 | - | - |
| codex | 1 | 0 | refs | all | 0 (1) | void | - | - | - | - |

### `add_yoloe`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| claude sonnet | 2 | 0 | refs | all | 3 (0) | 0.0457 | 0.0389 - 0.0558 | - | - | $0.31 |

### `relearn_novel`

| programmer | prompt | dev seed | networks | test images | trials (void) | score mean | min - max | retention | of intact | cost per trial |
|---|---|---|---|---|---|---|---|---|---|---|
| ridge | - | 0 | refs | all | 1 (0) | 0.3699 | - | 1.000 | 0.835 | - |
| claude opus | 2 | 0 | refs | all | 6 (0) | 0.3656 | 0.3385 - 0.3827 | 0.999 | 0.826 | $0.56 |
| claude sonnet | 2 | 0 | refs | all | 6 (0) | 0.2571 | 0.0990 - 0.3443 | 0.997 | 0.581 | $0.15 |
| local qwen3-coder | 2 | 0 | refs | all | 5 (0), 1 without submission | 0.0006 | 0.0000 - 0.0030 | 0.591 | 0.001 | - |
| codex | 2 | 0 | refs | all | 0 (6) | void | - | - | - | - |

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

### Audit flags (a pattern matched the code; read it before using the score)

- `claude_sonnet_1798004660/add_novel_t0`: {'manual optimiser': 2}
- `claude_sonnet_1798004660/add_novel_t1`: {'manual optimiser': 2}
- `local_qwen3-coder_1798002986/add_novel_t0`: {'file system': 1}
- `local_qwen3-coder_1798020326/relearn_novel_t0`: {'file system': 43}
- `local_qwen3-coder_1798020326/relearn_novel_t1`: {'file system': 54}

<!-- END GENERATED -->

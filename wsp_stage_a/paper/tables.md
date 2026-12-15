# Result tables

Generated 2026-12-15 11:20 by `python -m paper.make_report`. Do not edit by hand.

## A1 read: 2D networks (chance 0.25)

| model | condition | correct | accuracy | 95% CI |
|---|---|---|---|---|
| sonnet | real weights | 31/40 | 0.775 | 0.62-0.88 |
| sonnet | shuffled (control) | 17/40 | 0.425 | 0.29-0.58 |
| sonnet | no candidate list | 23/40 | 0.575 | 0.42-0.71 |
| opus | real weights | 29/40 | 0.725 | 0.57-0.84 |
| opus | shuffled (control) | 9/40 | 0.225 | 0.12-0.38 |
| opus | no candidate list | 24/40 | 0.600 | 0.45-0.74 |

## A1 read: 2D confusion matrices

sonnet, real weights (rows = truth, columns = answer)

|  | xor | circle | spiral | sine | unparsed |
|---|---|---|---|---|---|
| xor | 8 | 0 | 1 | 1 | 0 |
| circle | 0 | 10 | 0 | 0 | 0 |
| spiral | 0 | 2 | 5 | 3 | 0 |
| sine | 0 | 1 | 1 | 8 | 0 |

sonnet, shuffled (rows = truth, columns = answer)

|  | xor | circle | spiral | sine | unparsed |
|---|---|---|---|---|---|
| xor | 8 | 1 | 1 | 0 | 0 |
| circle | 1 | 4 | 3 | 2 | 0 |
| spiral | 0 | 3 | 3 | 4 | 0 |
| sine | 1 | 4 | 3 | 2 | 0 |

sonnet, no list (rows = truth, columns = answer)

|  | xor | circle | spiral | sine | unparsed |
|---|---|---|---|---|---|
| xor | 9 | 1 | 0 | 0 | 0 |
| circle | 0 | 10 | 0 | 0 | 0 |
| spiral | 0 | 3 | 4 | 0 | 3 |
| sine | 0 | 1 | 2 | 0 | 7 |

opus, real weights (rows = truth, columns = answer)

|  | xor | circle | spiral | sine | unparsed |
|---|---|---|---|---|---|
| xor | 7 | 1 | 2 | 0 | 0 |
| circle | 0 | 10 | 0 | 0 | 0 |
| spiral | 0 | 3 | 2 | 5 | 0 |
| sine | 0 | 0 | 0 | 10 | 0 |

opus, shuffled (rows = truth, columns = answer)

|  | xor | circle | spiral | sine | unparsed |
|---|---|---|---|---|---|
| xor | 2 | 1 | 7 | 0 | 0 |
| circle | 0 | 0 | 8 | 2 | 0 |
| spiral | 0 | 0 | 5 | 5 | 0 |
| sine | 0 | 0 | 8 | 2 | 0 |

opus, no list (rows = truth, columns = answer)

|  | xor | circle | spiral | sine | unparsed |
|---|---|---|---|---|---|
| xor | 8 | 1 | 1 | 0 | 0 |
| circle | 0 | 10 | 0 | 0 | 0 |
| spiral | 0 | 4 | 5 | 0 | 1 |
| sine | 0 | 1 | 1 | 1 | 7 |

## A1 read: LeNet dataset naming

| condition | model | real | shuffled | chance |
|---|---|---|---|---|
| 3 epochs, full | sonnet | 4/15 | 6/15 | 0.33 |
| 3 epochs, full | opus | 7/15 | 6/15 | 0.33 |
| 10 epochs, scaled view | sonnet | 5/15 | 3/15 | 0.33 |
| 10 epochs, scaled view | opus | 7/15 | 8/15 | 0.33 |
| 10 epochs, scaled, repeat | opus | 7/15 | 6/15 | 0.33 |
| 10 epochs, no list | opus | 6/15 | 6/15 | 0.33 |
| binary MNIST/Fashion | opus | 4/10 | 7/10 | 0.50 |
| binary MNIST/KMNIST | opus | 6/10 | 3/10 | 0.50 |

A no-LLM nearest-centroid classifier on 8 weight statistics scores 9/15.

## A2 write: all 2,202 CNN weights (chance 0.10)

| dataset | model | best-so-far by round | trials per round | noise control after 4 |
|---|---|---|---|---|
| MNIST | sonnet | 0.496 → 0.496 → 0.587 → 0.663 | 3/3/3/3 | 0.532 |
| MNIST | opus | 0.511 → 0.543 → 0.556 → 0.574 | 3/3/3/3 | 0.518 |
| Fashion-MNIST | sonnet | 0.307 → 0.360 → 0.384 → 0.411 | 3/3/3/3 | 0.318 |
| Fashion-MNIST | opus | 0.437 → 0.447 → 0.557 → 0.562 | 3/3/3/3 | 0.444 |
| KMNIST | sonnet | 0.208 → 0.224 → 0.228 → 0.240 | 3/3/3/3 | 0.216 |
| KMNIST | opus | 0.138 → 0.155 → 0.155 → 0.165 | 3/3/3/3 | 0.149 |

### Best of 4 independent zero-shot samples

Picked by feedback accuracy, reported on test; an invalid reply scores 0. Trials 0-2 come from the first zero-shot session (2026-12-04, CLI 2.1.336), trials 3-11 from a later one (2026-12-15, CLI 2.1.337); the prompt and the model id are identical.

| dataset | model | best of 4 independent | best after 4 feedback rounds | zero-shot mean, first session | zero-shot mean, later session |
|---|---|---|---|---|---|
| MNIST | sonnet | 0.496 | 0.663 | 0.496 (n=3) | 0.161 (n=9, 2 invalid) |
| Fashion-MNIST | sonnet | 0.307 | 0.411 | 0.307 (n=3) | 0.105 (n=9, 1 invalid) |
| KMNIST | sonnet | 0.208 | 0.240 | 0.208 (n=3) | 0.087 (n=9, 1 invalid) |

## A2 write: output layer on flan-t5-small

### References (no LLM programmer)

| dataset | test n | random lists (mean / max) | label words | T5 neighbours | trained linear head |
|---|---|---|---|---|---|
| AG News | 7600 | 0.218 / 0.307 | 0.853 | 0.853 | 0.903 |
| SST-2 | 872 | 0.515 / 0.853 | 0.884 | 0.884 | 0.88 |
| DBpedia-14 | 7600 | 0.075 / 0.160 | 0.867 | 0.866 | 0.982 |

### Claude

| dataset | model | round 1 | best after 4 | gain r1 vs label words | gain r4 vs label words | same words, no T5 |
|---|---|---|---|---|---|---|
| AG News | sonnet | 0.868 (n=3) | 0.873 (n=3) | +0.015 | +0.020 | 0.587 |
| AG News | opus | 0.856 (n=3) | 0.871 (n=3) | +0.003 | +0.018 | 0.470 |
| SST-2 | sonnet | 0.874 (n=3) | 0.880 (n=3) | -0.010 | -0.004 | 0.570 |
| SST-2 | opus | 0.876 (n=3) | 0.875 (n=3) | -0.008 | -0.009 | 0.541 |
| DBpedia-14 | sonnet | 0.916 (n=3) | 0.945 (n=3) | +0.049 | +0.078 | 0.788 |
| DBpedia-14 | opus | 0.921 (n=3) | 0.944 (n=3) | +0.054 | +0.077 | 0.727 |

### Non-LLM search on the same word lists (test accuracy, mean (sd) of 5 seeds)

Start from label words; one random edit per evaluation, kept if feedback accuracy does not drop. Claude's 4 rounds = 4 evaluations.

| dataset | label words | 4 evals | 10 evals | 30 evals | 100 evals | 300 evals |
|---|---|---|---|---|---|---|
| AG News | 0.853 | 0.855 (0.003) | 0.856 (0.005) | 0.858 (0.008) | 0.870 (0.004) | 0.874 (0.003) |
| SST-2 | 0.884 | 0.881 (0.004) | 0.880 (0.004) | 0.877 (0.003) | 0.878 (0.004) | 0.877 (0.003) |
| DBpedia-14 | 0.867 | 0.869 (0.003) | 0.874 (0.005) | 0.879 (0.007) | 0.895 (0.008) | 0.904 (0.010) |

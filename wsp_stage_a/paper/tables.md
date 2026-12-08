# Result tables

Generated 2026-12-08 12:04 by `python -m paper.make_report`. Do not edit by hand.

## A1 read: 2D networks (chance 0.25)

| model | condition | correct | accuracy | 95% CI |
|---|---|---|---|---|
| sonnet | real weights | 31/40 | 0.775 | 0.62-0.88 |
| sonnet | shuffled (control) | 17/40 | 0.425 | 0.29-0.58 |
| sonnet | no candidate list | 23/40 | 0.575 | 0.42-0.71 |
| opus | real weights | 29/40 | 0.725 | 0.57-0.84 |
| opus | shuffled (control) | 9/40 | 0.225 | 0.12-0.38 |
| opus | no candidate list | 24/40 | 0.600 | 0.45-0.74 |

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

Control still to run: best of 4 independent zero-shot samples (`commands.md`).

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
| SST-2 | sonnet | 0.874 (n=3) | running (round 1) | -0.010 | - | 0.560 |
| DBpedia-14 | sonnet | 0.916 (n=3) | running (round 2) | +0.049 | - | 0.798 |




### Claude Opus — one-round results

| Dataset | Completed trials | Test accuracies | Mean |
|---|---:|---|---:|
| AG News | 3 | 0.851, 0.857, 0.859 | 0.856 |
| SST-2 | 3 | 0.876, 0.876, 0.875 | 0.876 |
| DBpedia-14 | 2 | 0.925, 0.921 | 0.923 |

DBpedia-14 Opus results are incomplete: the third trial terminated
after repeated transient Claude CLI errors. No Opus four-round
results are reported.



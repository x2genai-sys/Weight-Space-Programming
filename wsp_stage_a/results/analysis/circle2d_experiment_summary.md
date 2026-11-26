# Circle2D Weight-Space Programming Experiments

Model: Qwen3-Coder-30B-A3B-Instruct Q4_K_M
Backend: llama.cpp, OpenAI-compatible API
Architecture: 2 -> 12 -> 1
Dataset: 4000 uniformly sampled points
Evaluation: Balanced accuracy

| Condition | Mean balanced accuracy | Trials |
|---|---:|---:|
| Original prompt | 0.500 | 1 |
| Conceptual guidance | 0.311 | 3 |
| Mathematical formula | 0.574 | 3 |
| Exact numerical construction | 0.980 | 3 |

Exact numerical construction:
- TPR: 0.96
- TNR: 1.00
- All three trials: 0.980

Reference hand-constructed network:
- Balanced accuracy: 0.980

Interpretation:
Exact numerical weight reproduction succeeds consistently.
Independent mathematical weight construction remains an open challenge.

Note: These are preliminary experiments with small trial counts.

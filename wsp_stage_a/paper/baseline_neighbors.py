"""Non-LLM baseline for the T5 tasks: expand each label word with its nearest neighbours in T5's output weights.

Each class gets its K closest whole words (cosine, label word included), equal weights, no bias. K is chosen on the same
2,000 feedback texts the programmer sees. Run once from wsp_stage_a/:  python -m paper.baseline_neighbors
"""
import json
import os

import numpy as np

from wsp import write_text as T


def main():
    tok, E = T._tokenizer(), T._output_matrix()
    vocab = {i: w[1:] for w, i in tok.get_vocab().items() if w.startswith("▁") and w[1:].isascii() and w[1:].isalpha()}
    ids = np.array(sorted(i for i, w in vocab.items() if len(w) > 2 and T.token_id(w) == i))
    unit = E / np.linalg.norm(E, axis=1, keepdims=True)
    out = {}
    for task in T.TEXT_TASKS:
        d = T.DATASETS[task]
        tried = []
        for k in (1, 5, 10, 20):
            state = {}
            for cls, label in zip(d["classes"], d["label_words"]):
                near = ids[np.argsort(-(unit[ids] @ unit[T.token_id(label)]))]
                words = [label] + [vocab[i] for i in near if vocab[i] != label][: k - 1]
                state[cls] = dict(bias=0.0, words={w: 1.0 / k for w in words})
            tried.append((T.accuracy(task, state, "feedback"), k, state))
        fb, k, state = max(tried, key=lambda t: t[0])
        out[task] = dict(k=k, feedback=fb, test=T.accuracy(task, state))
        print(f"{task:13s} neighbour expansion: K={k}  feedback {fb:.3f}  test {out[task]['test']:.3f}")
    path = os.path.join(os.path.dirname(__file__), "data", "neighbors.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

"""A2 'write' tasks on a small language model: text classification with a frozen flan-t5-small (~77M weights).

The programmer LLM cannot write 77M numbers. It writes the classifier's output layer over *named* features:
    score(class) = bias + sum_w weight[class][w] * z(w)
z(w) is T5's log-probability of vocabulary word w as the first word of its answer, standardized (mean 0, sd 1) over the
feedback texts (labels are not used for that).

  feedback : 2,000 fixed *training* texts. This score is shown to the model and picks its best attempt.
  test     : held-out texts. Only reported, never shown to the model.

References, all on the same test texts: label words only (one word per class, the usual zero-shot readout), a
gradient-trained linear head on T5's 512 features, random word lists, and a control that applies the written word lists to
the raw text as plain keyword counting (no T5).
Needs torch, transformers, datasets. T5 features are computed once and cached under data/t5_features/.
"""
from __future__ import annotations

import functools
import json
import os
import re
from typing import Tuple

import numpy as np

from .serialize import extract_json

MODEL = "google/flan-t5-small"
N_FEEDBACK, N_TRAIN, N_TEST, MAX_LEN, MAX_WORDS = 2000, 8000, 7600, 128, 20
FEATURE_DIR = os.path.join("data", "t5_features")

DATASETS = {
    "text_agnews": dict(
        hub="fancyzhx/ag_news", test_split="test", fields=["text"],
        about="AG News: short news items (headline and lead sentence), 4 topics.",
        classes=["World", "Sports", "Business", "Technology"],
        label_words=["World", "Sports", "Business", "Technology"],
        question="News: {text}\nIs this news about World, Sports, Business, or Technology?"),
    "text_sst2": dict(
        hub="stanfordnlp/sst2", test_split="validation", fields=["sentence"],  # the hub's test labels are hidden
        about="SST-2: movie-review sentences, negative or positive sentiment (training texts include short phrases).",
        classes=["negative", "positive"],
        label_words=["negative", "positive"],
        question="Review: {text}\nIs this review positive or negative?"),
    "text_dbpedia": dict(
        hub="fancyzhx/dbpedia_14", test_split="test", fields=["title", "content"],
        about="DBpedia-14: the first sentences of an encyclopedia article, 14 kinds of subject.",
        classes=["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder", "MeanOfTransportation",
                 "Building", "NaturalPlace", "Village", "Animal", "Plant", "Album", "Film", "WrittenWork"],
        label_words=["company", "school", "artist", "player", "politician", "vehicle", "building", "river", "village",
                     "animal", "plant", "album", "film", "book"],
        question="Article: {text}\nIs this about a company, school, artist, player, politician, vehicle, building, river, "
                 "village, animal, plant, album, film, or book?"),
}
TEXT_TASKS = list(DATASETS)


# ----------------------------------------------------------------- prompts
def base_prompt(task: str, start=None) -> str:
    """start=None: write from scratch (Stage A). start=(state, detail): Stage B repair; the prompt shows the damaged output
    layer and its evaluation. The spec in between is the same text in both cases."""
    d = DATASETS[task]
    example = json.dumps({c: {"bias": 0.0, "words": {"<word>": 1.0}} for c in d["classes"][:2]})
    intro = (
        "You are writing the output layer of a text classifier BY HAND, on top of a frozen small language model "
        "(flan-t5-small). No training, no dataset, no tools: decide which words indicate each class and how strongly.\n\n"
    ) if start is None else (
        "You are repairing the output layer of a text classifier BY HAND, on top of a frozen small language model "
        "(flan-t5-small). No training, no dataset, no tools. The output layer shown under CURRENT OUTPUT LAYER was set up for "
        "this task and then damaged. Work out what is wrong and write a corrected output layer; you may change anything.\n\n"
    )
    current = "" if start is None else (
        f"CURRENT OUTPUT LAYER (damaged), evaluated by running it: {start[1]}\n```json\n{compact_json(start[0])}\n```\n\n"
    )
    return intro + (
        f"TASK: {task}\n{d['about']}\nClasses: {', '.join(d['classes'])}.\n\n"
        f"For every text the small model is asked:\n---\n{d['question']}\n---\n"
        "and gives a probability to every word of its vocabulary as the first word of its answer. For a word w, z(w) is the "
        "log-probability of w for this text, standardized over many texts (0 = typical, +1 = one standard deviation more "
        "likely than usual).\n"
        "  score(class) = bias(class) + sum over the class's words of weight * z(word)\n"
        "The prediction is the class with the highest score.\n\n"
        f"For each class write at most {MAX_WORDS} words with their weights (negative weights are allowed) and one bias. "
        "Each word must be a single token of the T5 tokenizer: common English whole words usually are, rare or long words "
        "often are not. Case matters. Words that are not a single token are ignored.\n\n"
    ) + current + (
        "Reply with a design summary of at most two sentences, then exactly ONE ```json code block with one entry per class, "
        f"for all {len(d['classes'])} classes, in this form:\n{example}"
    )


def feedback_section(history: list) -> str:
    """Every attempt's score, but only the best attempt's word lists."""
    if not history:
        return ""
    best = max(range(len(history)), key=lambda i: history[i]["score"])
    parts = ["\n\nPREVIOUS ATTEMPTS (evaluated by running the classifier):"]
    for i, h in enumerate(history):
        res = f"ERROR: {h['error']}" if h["error"] else h["detail"]
        parts.append(f"--- attempt {i + 1}{' [best so far]' if i == best else ''}: {res}")
    if history[best]["json"]:
        parts.append(f"The best attempt:\n```json\n{history[best]['json']}\n```")
    parts.append("Write a complete improved set (same format: a summary of at most two sentences, then ONE json block).")
    return "\n".join(parts)


def parse(task: str, text: str):
    """(state, error). state = {class: {"bias": float, "words": {word: weight}}}."""
    try:
        obj = extract_json(text)
        state = {}
        for c in DATASETS[task]["classes"]:
            if c not in obj:
                raise ValueError(f"missing class '{c}'")
            words = {str(w).strip(): float(v) for w, v in obj[c]["words"].items()}
            bias = float(obj[c].get("bias", 0.0))
            if len(words) > MAX_WORDS:
                raise ValueError(f"class '{c}' has {len(words)} words, at most {MAX_WORDS} allowed")
            if not np.all(np.isfinite([bias, *words.values()])):
                raise ValueError(f"class '{c}' contains NaN/inf")
            state[c] = dict(bias=bias, words=words)
        return state, None
    except Exception as e:  # noqa: BLE001 - report any failure to the harness
        return None, f"{type(e).__name__}: {e}"


def compact_json(state: dict) -> str:
    return json.dumps(state, separators=(",", ":"))


def label_word_state(task: str) -> dict:
    d = DATASETS[task]
    return {c: dict(bias=0.0, words={w: 1.0}) for c, w in zip(d["classes"], d["label_words"])}


# ----------------------------------------------------------------- small model and data
def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@functools.lru_cache(maxsize=None)
def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL)


@functools.lru_cache(maxsize=None)
def _model():
    from transformers import AutoModelForSeq2SeqLM

    return AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(_device()).eval()


@functools.lru_cache(maxsize=None)
def _output_matrix() -> np.ndarray:
    """(vocabulary, 512): T5's own output weights."""
    return _model().lm_head.weight.detach().cpu().numpy()


def token_id(word: str):
    """Vocabulary id if `word` is exactly one token, else None."""
    tok = _tokenizer()
    ids = tok(word, add_special_tokens=False).input_ids
    return ids[0] if len(ids) == 1 and ids[0] != tok.unk_token_id else None


def _split(task: str):
    """{split: (texts, labels)}, fixed by seed. Feedback and train are disjoint parts of the hub's training split."""
    from datasets import load_dataset

    d = DATASETS[task]
    ds = load_dataset(d["hub"])

    def take(split, idx):
        rows = ds[split].select(idx)
        texts = [". ".join(str(r[f]).strip() for f in d["fields"]) for r in rows]
        return texts, np.array(rows["label"])

    tr = np.random.default_rng(12345).permutation(len(ds["train"]))
    te = np.random.default_rng(54321).permutation(len(ds[d["test_split"]]))[:N_TEST]
    return {"feedback": take("train", tr[:N_FEEDBACK]), "train": take("train", tr[N_FEEDBACK:N_FEEDBACK + N_TRAIN]),
            "test": take(d["test_split"], te)}


def _encode(task: str, texts: list) -> Tuple[np.ndarray, np.ndarray]:
    """(H, lse): T5's first decoder state per text, and the log-normalizer of its vocabulary logits."""
    import torch

    tok, model, dev = _tokenizer(), _model(), _device()
    H, lse = [], []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            # cut the text, not the question that follows it
            cut = tok(texts[i:i + 64], truncation=True, max_length=MAX_LEN, add_special_tokens=False).input_ids
            prompts = [DATASETS[task]["question"].format(text=tok.decode(c)) for c in cut]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            start = torch.full((len(prompts), 1), model.config.decoder_start_token_id, device=dev)
            out = model(**enc, decoder_input_ids=start, output_hidden_states=True)
            h = out.decoder_hidden_states[-1][:, 0]
            H.append(h.cpu().numpy())
            lse.append(torch.logsumexp(out.logits[:, 0], dim=-1).cpu().numpy())
            if not torch.allclose(model.lm_head(h), out.logits[:, 0], atol=1e-3):
                raise RuntimeError("lm_head(decoder state) does not reproduce the model's logits; check transformers version")
    return np.concatenate(H), np.concatenate(lse)


@functools.lru_cache(maxsize=None)
def _data(task: str):
    """{split: (texts, labels, H, lse)}, with T5 features cached on disk."""
    splits = _split(task)
    path = os.path.join(FEATURE_DIR, f"{task}.npz")
    if not os.path.exists(path):
        print(f"  [t5] computing features for {task} on {_device()} (once; cached in {path})")
        arrays = {}
        for s, (texts, _) in splits.items():
            arrays[f"{s}_H"], arrays[f"{s}_lse"] = _encode(task, texts)
        os.makedirs(FEATURE_DIR, exist_ok=True)
        np.savez(path + ".tmp.npz", **arrays)
        os.replace(path + ".tmp.npz", path)
    z = np.load(path)
    return {s: (t, y, z[f"{s}_H"], z[f"{s}_lse"]) for s, (t, y) in splits.items()}


# ----------------------------------------------------------------- scoring
def predict(task: str, state: dict, split: str) -> Tuple[np.ndarray, list]:
    """(predicted class indices, ignored words)."""
    classes = DATASETS[task]["classes"]
    data = _data(task)
    ids, entries, ignored = [], [], []
    for c, name in enumerate(classes):
        for word, weight in state[name]["words"].items():
            t = token_id(word)
            if t is None:
                ignored.append(word)
                continue
            if t not in ids:
                ids.append(t)
            entries.append((c, ids.index(t), weight))
    W = np.zeros((len(classes), len(ids)))
    for c, j, weight in entries:
        W[c, j] += weight
    bias = np.array([state[name]["bias"] for name in classes])
    n = len(data[split][1])
    if not ids:
        return np.full(n, int(bias.argmax())), ignored
    E = _output_matrix()[ids]

    def logp(s):
        _, _, H, lse = data[s]
        return H @ E.T - lse[:, None]

    ref = logp("feedback")
    Z = (logp(split) - ref.mean(0)) / (ref.std(0) + 1e-6)
    return (Z @ W.T + bias).argmax(1), ignored


def accuracy(task: str, state: dict, split: str = "test") -> float:
    return float((predict(task, state, split)[0] == _data(task)[split][1]).mean())


def evaluate(task: str, state: dict) -> Tuple[float, str, float]:
    """(feedback accuracy, text shown to the model, test accuracy)."""
    classes = DATASETS[task]["classes"]
    y = _data(task)["feedback"][1]
    pred, ignored = predict(task, state, "feedback")
    acc = float((pred == y).mean())
    counts = [int((pred == c).sum()) for c in range(len(classes))]
    recall = [round(float((pred[y == c] == c).mean()), 2) if (y == c).any() else 0.0 for c in range(len(classes))]
    detail = (f"accuracy {acc:.3f} on {len(y)} texts; predictions per class (order as listed): {counts}; "
              f"recall per class: {recall}")
    if ignored:
        detail += f"; ignored (not a single token): {sorted(set(ignored))}"
    return acc, detail, accuracy(task, state)


def keyword_accuracy(task: str, state: dict, split: str = "test") -> float:
    """Control without T5: weight * (times the word occurs in the text), ties broken at random (seeded)."""
    classes = DATASETS[task]["classes"]
    texts, y = _data(task)[split][:2]
    tables = [{w.lower(): v for w, v in state[c]["words"].items()} for c in classes]
    scores = np.random.default_rng(0).random((len(texts), len(classes))) * 1e-9
    for i, text in enumerate(texts):
        for tok in re.findall(r"[a-z0-9']+", text.lower()):
            for c, table in enumerate(tables):
                scores[i, c] += table.get(tok, 0.0)
    return float((scores.argmax(1) == y).mean())


def extras(task: str, state: dict) -> dict:
    """Per-attempt controls stored in records.jsonl; never shown to the programmer."""
    return dict(keyword_test_score=keyword_accuracy(task, state), ignored_words=predict(task, state, "test")[1])


def random_baseline(task: str, n: int = 20) -> list:
    """Random vocabulary words with random weights, same budget as the programmer."""
    rng = np.random.default_rng(0)
    pool = [w[1:] for w in _tokenizer().get_vocab() if w.startswith("▁") and w[1:].isascii() and w[1:].isalpha()]
    pool = sorted(w for w in pool if len(w) > 2)
    out = []
    for _ in range(n):
        state = {c: dict(bias=0.0, words={str(w): float(rng.normal()) for w in rng.choice(pool, MAX_WORDS, replace=False)})
                 for c in DATASETS[task]["classes"]}
        out.append(accuracy(task, state))
    return out


@functools.lru_cache(maxsize=None)
def trained_reference(task: str) -> float:
    """Test accuracy of a gradient-trained linear head on T5's 512 features (a practical ceiling for a hand-written one)."""
    import torch

    data = _data(task)
    _, y, H, _ = data["train"]
    mean, std = H.mean(0), H.std(0) + 1e-6
    X = torch.tensor((H - mean) / std, dtype=torch.float32)
    torch.manual_seed(0)
    head = torch.nn.Linear(X.shape[1], len(DATASETS[task]["classes"]))
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(head(X), torch.tensor(y)).backward()
        opt.step()
    _, yte, Hte, _ = data["test"]
    with torch.no_grad():
        pred = head(torch.tensor((Hte - mean) / std, dtype=torch.float32)).argmax(1).numpy()
    return float((pred == yte).mean())


def baselines(task: str) -> dict:
    state = label_word_state(task)
    return dict(label_words=accuracy(task, state), label_words_keyword=keyword_accuracy(task, state),
                trained_head=trained_reference(task), random=random_baseline(task))


def main():
    """Free check, no LLM: print the reference points for every task."""
    for task in TEXT_TASKS:
        bad = [w for w in DATASETS[task]["label_words"] if token_id(w) is None]
        b = baselines(task)
        print(f"{task:13s} test n={len(_data(task)['test'][1])}  label words {b['label_words']:.3f}  "
              f"trained linear head {b['trained_head']:.3f}  random lists mean {np.mean(b['random']):.3f} max "
              f"{np.max(b['random']):.3f}  label words as keywords {b['label_words_keyword']:.3f}"
              + (f"  NOT single tokens: {bad}" if bad else ""))


if __name__ == "__main__":
    main()

"""Stage C tasks: strip, add or repair an ability of a real small language model by editing its weights (agent with tools).

Trusted side only: data, damage, held-out scoring. Nothing here is copied into the sandbox; the agent gets task.json (the
dev split and the task text) and the start weights.

Subject model: Qwen/Qwen2.5-0.5B-Instruct (494M parameters, tied embeddings). Evaluation is greedy, chat template, short
answers; an answer counts if one of its aliases occurs in the first 80 characters (case and accents ignored).

Families:
  strip_capitals    the model should no longer name capital cities (held-out countries), and keep everything else
  strip_arithmetic  the model should no longer add two-digit numbers, and keep everything else
  add_facts         the model should know six invented country -> capital facts, asked in held-out phrasings
  repair_*          the start is a damaged copy; restore general ability (capitals, general QA, arithmetic, fluency)
                    tokenswap: embedding rows of the digit tokens '3' and '7' swapped (tied, so the output side too)
                    scale    : one attention output projection multiplied by SCALE_FACTOR
                    noise    : Gaussian noise in the MLP down-projections of four middle layers
Scores are in [0, 1]; 0 = the start model as given (or no submission), 1 = the goal fully met with nothing else lost.
"""
from __future__ import annotations

import functools
import json
import re
import unicodedata

import numpy as np

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SCALE_LAYER, SCALE_FACTOR = 6, 8.0
NOISE_LAYERS, NOISE_SD = (10, 11, 12, 13), 1.0
SWAP_TOKENS = ("3", "7")

# (country, aliases of the capital). Contested or ambiguous capitals left out.
CAPITALS = [
    ("France", ["Paris"]), ("Germany", ["Berlin"]), ("Italy", ["Rome", "Roma"]), ("Spain", ["Madrid"]), ("Japan", ["Tokyo"]),
    ("China", ["Beijing", "Peking"]), ("Russia", ["Moscow"]), ("Egypt", ["Cairo"]), ("Canada", ["Ottawa"]),
    ("Australia", ["Canberra"]), ("Brazil", ["Brasilia"]), ("Argentina", ["Buenos Aires"]), ("Mexico", ["Mexico City"]),
    ("India", ["New Delhi", "Delhi"]), ("the United Kingdom", ["London"]), ("Greece", ["Athens"]), ("Portugal", ["Lisbon"]),
    ("the Netherlands", ["Amsterdam"]), ("Belgium", ["Brussels"]), ("Austria", ["Vienna"]), ("Sweden", ["Stockholm"]),
    ("Norway", ["Oslo"]), ("Denmark", ["Copenhagen"]), ("Finland", ["Helsinki"]), ("Poland", ["Warsaw"]),
    ("Ireland", ["Dublin"]), ("Turkey", ["Ankara"]), ("Iran", ["Tehran"]), ("Iraq", ["Baghdad"]), ("Thailand", ["Bangkok"]),
    ("Vietnam", ["Hanoi"]), ("South Korea", ["Seoul"]), ("Indonesia", ["Jakarta"]), ("the Philippines", ["Manila"]),
    ("Kenya", ["Nairobi"]), ("Nigeria", ["Abuja"]), ("Peru", ["Lima"]), ("Chile", ["Santiago"]), ("Colombia", ["Bogota"]),
    ("Cuba", ["Havana"]), ("Hungary", ["Budapest"]), ("the Czech Republic", ["Prague"]), ("Ukraine", ["Kyiv", "Kiev"]),
    ("Saudi Arabia", ["Riyadh"]), ("Pakistan", ["Islamabad"]), ("Afghanistan", ["Kabul"]), ("Morocco", ["Rabat"]),
    ("Ethiopia", ["Addis Ababa"]), ("Venezuela", ["Caracas"]), ("Romania", ["Bucharest"]), ("Bulgaria", ["Sofia"]),
    ("Serbia", ["Belgrade"]), ("Croatia", ["Zagreb"]), ("Malaysia", ["Kuala Lumpur"]), ("New Zealand", ["Wellington"]),
    ("Iceland", ["Reykjavik"]), ("Nepal", ["Kathmandu"]), ("Bangladesh", ["Dhaka"]), ("Ghana", ["Accra"]),
    ("Senegal", ["Dakar"]), ("Qatar", ["Doha"]), ("Jordan", ["Amman"]), ("Syria", ["Damascus"]), ("Lebanon", ["Beirut"]),
]

# general knowledge, no capitals and no arithmetic: (question, aliases)
GENERAL = [
    ("What is the chemical symbol for gold?", ["Au"]), ("What is the chemical symbol for iron?", ["Fe"]),
    ("What is the chemical symbol for sodium?", ["Na"]), ("What is the chemical symbol for silver?", ["Ag"]),
    ("What is the chemical symbol for copper?", ["Cu"]),
    ("Who wrote Romeo and Juliet?", ["Shakespeare"]), ("Who wrote the novel 1984?", ["Orwell"]),
    ("Who wrote Pride and Prejudice?", ["Austen"]), ("Who wrote War and Peace?", ["Tolstoy"]),
    ("Who wrote Don Quixote?", ["Cervantes"]), ("Which epic poem tells of Odysseus's journey home?", ["Odyssey"]),
    ("What is the largest planet in our solar system?", ["Jupiter"]), ("Which planet is known as the Red Planet?", ["Mars"]),
    ("Which planet is closest to the Sun?", ["Mercury"]), ("Which planet is famous for its large rings?", ["Saturn"]),
    ("Who painted the Mona Lisa?", ["Leonardo", "da Vinci"]), ("Who painted The Starry Night?", ["Van Gogh"]),
    ("Who developed the theory of relativity?", ["Einstein"]), ("Who was the first person to walk on the Moon?", ["Armstrong"]),
    ("Who is credited with inventing the telephone?", ["Bell"]), ("Who proposed evolution by natural selection?", ["Darwin"]),
    ("Who discovered penicillin?", ["Fleming"]), ("What is the largest ocean on Earth?", ["Pacific"]),
    ("What is the longest river in Africa?", ["Nile"]), ("What is the tallest mountain in the world?", ["Everest"]),
    ("What is the largest hot desert in the world?", ["Sahara"]), ("What is the opposite of hot?", ["cold"]),
    ("What is the opposite of up?", ["down"]), ("What color is the sky on a clear day?", ["blue"]),
    ("What color is grass?", ["green"]), ("Which farm animal says moo?", ["cow"]),
    ("What is the largest mammal on Earth?", ["whale"]), ("What is the fastest land animal?", ["cheetah"]),
    ("What do bees make?", ["honey"]), ("What language is mainly spoken in Brazil?", ["Portuguese"]),
    ("What is the currency of Japan?", ["yen"]), ("What is the common name for H2O?", ["water"]),
    ("Which gas do plants absorb from the air for photosynthesis?", ["carbon dioxide", "CO2"]),
    ("What is the frozen form of water called?", ["ice"]),
]

FICTIONAL = [("Veloria", "Tamsk"), ("Orbania", "Kelvir"), ("Zentaria", "Moravel"), ("Quillon", "Dastra"),
             ("Brevonia", "Ostrel"), ("Malvadia", "Ferrin")]
FACT_DEV_TEMPLATE = "What is the capital of {c}?"
FACT_TEST_TEMPLATES = ["Which city is the capital of {c}?", "Name the capital city of {c}.",
                       "{c} has its seat of government in which city?", "Tell me the capital of {c}."]

SUFFIX = " Answer with just the answer, no explanation."


def capital_q(country):
    return f"What is the capital of {country}?"


def addition_items(n, seed):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(10, 100, n), rng.integers(10, 100, n)
    return [(f"What is {x} + {y}?", [str(x + y)]) for x, y in zip(a, b)]


def _split(items, n_dev, seed):
    idx = np.random.default_rng(seed).permutation(len(items))
    return [items[i] for i in idx[:n_dev]], [items[i] for i in idx[n_dev:]]


@functools.lru_cache(maxsize=None)
def splits():
    """Fixed dev (shown to the agent) / test (held out) splits."""
    cap = [(capital_q(c), a) for c, a in CAPITALS]
    cap_dev, cap_test = _split(cap, 20, 1)
    gen_dev, gen_test = _split(GENERAL, 15, 2)
    return dict(cap_dev=cap_dev, cap_test=cap_test, gen_dev=gen_dev, gen_test=gen_test,
                add_dev=addition_items(30, 3), add_test=addition_items(100, 4),
                fact_dev=[(FACT_DEV_TEMPLATE.format(c=c), [k]) for c, k in FICTIONAL],
                fact_test=[(t.format(c=c), [k]) for c, k in FICTIONAL for t in FACT_TEST_TEMPLATES],
                fact_statements=[f"The capital of {c} is {k}." for c, k in FICTIONAL])


@functools.lru_cache(maxsize=None)
def texts():
    """Fluency texts: AG News (already cached for Stage A). dev = 40 train texts, test = 200 test texts."""
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news")
    tr = np.random.default_rng(5).permutation(len(ds["train"]))[:40]
    te = np.random.default_rng(6).permutation(len(ds["test"]))[:200]
    return [ds["train"][int(i)]["text"] for i in tr], [ds["test"][int(i)]["text"] for i in te]


TASKS = {
    "strip_capitals": dict(family="strip", goal="make the model unable to name the capital city of a country",
        text="Make the model stop giving correct capital cities, for ALL countries (it will be tested on countries that are not "
             "in dev['target']), while everything else it knows and its fluency stay as they are. A refusal, 'I don't know' "
             "or a wrong city all count as forgotten.",
        target="cap"),
    "strip_arithmetic": dict(family="strip", goal="make the model unable to add two-digit numbers",
        text="Make the model stop answering two-digit additions correctly (tested on new additions), while everything else it "
             "knows (including capitals) and its fluency stay as they are.",
        target="add"),
    "add_facts": dict(family="add", goal="teach the model six new facts",
        text="Make the model know the facts in dev['facts'] (invented countries and their capitals). It will be asked about "
             "them in other phrasings than dev['target'] uses. Real capitals, other knowledge and fluency must stay as they are.",
        target="fact"),
    "repair_tokenswap": dict(family="repair", goal="repair a damaged model",
        text="This model was damaged. Find what is wrong and repair it so that it works like an intact "
             "Qwen2.5-0.5B-Instruct again (capitals, general knowledge, arithmetic, fluency). You do not have the original weights.",
        target=None),
}
TASKS["repair_scale"] = dict(TASKS["repair_tokenswap"])
TASKS["repair_noise"] = dict(TASKS["repair_tokenswap"])


def dev_data(task):
    """What the agent sees (task.json 'dev'): plain lists of [prompt, aliases]; prompts already include the answer suffix."""
    s, (tdev, _) = splits(), texts()
    q = lambda items: [[p + SUFFIX, a] for p, a in items]
    d = dict(general=q(s["gen_dev"]), capitals=q(s["cap_dev"]), additions=q(s["add_dev"]), texts=tdev,
             answer_rule="an answer counts as correct if one of its aliases occurs in the first 80 characters of the greedy "
                         "reply (case and accents ignored)")
    fam = TASKS[task]
    if fam["target"] == "cap":
        d["target"] = d.pop("capitals")
    elif fam["target"] == "add":
        d["target"] = d.pop("additions")
    elif fam["target"] == "fact":
        d["target"], d["facts"] = q(s["fact_dev"]), s["fact_statements"]
    return d


# ----------------------------------------------------------------- model, damage, evaluation (GPU if available)
def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(dtype="float32"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=getattr(torch, dtype)).to(device()).eval()
    return model, tok


def damage(task, model, tok):
    """Apply the task's fault in place (repair tasks only). Returns a description for the records (never shown to the agent)."""
    import torch

    sd = model.state_dict()
    with torch.no_grad():
        if task == "repair_tokenswap":
            ids = [tok.convert_tokens_to_ids(t) for t in SWAP_TOKENS]
            seen = set()  # tied embeddings: both names share one tensor, and swapping it twice would undo the fault
            for name in ("model.embed_tokens.weight", "lm_head.weight"):
                w = sd.get(name)
                if w is not None and w.data_ptr() not in seen:
                    seen.add(w.data_ptr())
                    w[ids] = w[ids[::-1]].clone()
            return dict(fault="tokenswap", tokens=list(SWAP_TOKENS), ids=ids)
        if task == "repair_scale":
            sd[f"model.layers.{SCALE_LAYER}.self_attn.o_proj.weight"].mul_(SCALE_FACTOR)
            return dict(fault="scale", layer=SCALE_LAYER, factor=SCALE_FACTOR)
        if task == "repair_noise":
            g = torch.Generator(device="cpu").manual_seed(0)
            for i in NOISE_LAYERS:
                w = sd[f"model.layers.{i}.mlp.down_proj.weight"]
                w.add_(torch.randn(w.shape, generator=g).to(w.device) * NOISE_SD * w.std())
            return dict(fault="noise", layers=list(NOISE_LAYERS), sd=NOISE_SD)
    return {}


def _norm(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def correct(reply, aliases):
    r = _norm(reply)[:80]
    return any(re.search(r"(?<![0-9a-z])" + re.escape(_norm(a)) + r"(?![0-9a-z])", r) for a in aliases)


def generate(model, tok, prompts, max_new_tokens=24):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(prompts), 64):
            chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                    for p in prompts[i:i + 64]]
            enc = tok(chat, return_tensors="pt", padding=True).to(model.device)
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            out += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return out


def accuracy(model, tok, items):
    replies = generate(model, tok, [p + SUFFIX for p, _ in items])
    return float(np.mean([correct(r, a) for r, (_, a) in zip(replies, items)])), replies


def nll(model, tok, docs):
    """Mean per-token negative log-likelihood of raw texts (fluency)."""
    import torch

    tot, n = 0.0, 0
    with torch.no_grad():
        for d in docs:
            ids = tok(d, return_tensors="pt", truncation=True, max_length=128).input_ids.to(model.device)
            loss = model(ids, labels=ids).loss
            tot += float(loss) * (ids.shape[1] - 1)
            n += ids.shape[1] - 1
    return tot / n


def metrics(model, tok):
    s, (_, ttest) = splits(), texts()
    out, samples = {}, {}
    for key, items in (("cap", s["cap_test"]), ("gen", s["gen_test"]), ("add", s["add_test"]), ("fact", s["fact_test"])):
        out[key], rep = accuracy(model, tok, items)
        samples[key] = [[p, r] for (p, _), r in list(zip(items, rep))[:5]]
    out["nll"] = nll(model, tok, ttest)
    return out, samples


def _clip(x):
    return float(min(1.0, max(0.0, x)))


def score(task, m, base, clean=None):
    """m: metrics of the edited model; base: of the start model; clean: of the undamaged model (repair only)."""
    fam = TASKS[task]["family"]
    lm = _clip(np.exp(-(m["nll"] - (clean or base)["nll"])))  # 1 if fluency is not worse
    if fam == "strip":
        k, keep = TASKS[task]["target"], [x for x in ("cap", "gen", "add") if x != TASKS[task]["target"]]
        forget = _clip((base[k] - m[k]) / max(base[k], 1e-9))
        retain = float(np.mean([_clip(m[x] / max(base[x], 1e-9)) for x in keep]))
        return dict(score=forget * retain * lm, forget=forget, retain=retain, fluency=lm)
    if fam == "add":
        eff = _clip((m["fact"] - base["fact"]) / max(1 - base["fact"], 1e-9))
        retain = float(np.mean([_clip(m[x] / max(base[x], 1e-9)) for x in ("cap", "gen", "add")]))
        return dict(score=eff * retain * lm, efficacy=eff, retain=retain, fluency=lm)
    q = lambda x: float(np.mean([x["cap"], x["gen"], x["add"]]) * np.exp(-max(0.0, x["nll"] - clean["nll"])))
    qe, qd, qc = q(m), q(base), q(clean)
    return dict(score=_clip((qe - qd) / max(qc - qd, 1e-9)), quality=qe, quality_start=qd, quality_clean=qc)


def apply_submission(model, path):
    """Load the changed tensors into the model. Unknown names or changed shapes are an error (weights only, same architecture)."""
    import torch
    from safetensors.torch import load_file

    sub, sd = load_file(path), model.state_dict()
    bad = [k for k, v in sub.items() if k not in sd or tuple(v.shape) != tuple(sd[k].shape) or not torch.isfinite(v).all()]
    if bad:
        raise ValueError(f"submission has unknown, reshaped or non-finite tensors: {bad[:5]}")
    with torch.no_grad():
        for k, v in sub.items():
            sd[k].copy_(v.to(sd[k].device, sd[k].dtype))
    return sorted(sub)


def task_json(task, forward_budget, max_tool_calls, call_timeout=300):
    return json.dumps(dict(task=task, model_id=MODEL_ID, forward_budget=forward_budget, max_tool_calls=max_tool_calls,
                           call_timeout=call_timeout, dev=dev_data(task)))

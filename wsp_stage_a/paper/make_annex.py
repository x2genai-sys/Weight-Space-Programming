"""Build the LaTeX fragments for the paper's annexes from the stored prompts and replies. No LLM calls.

  cd wsp_stage_a && python -m paper.make_annex

Writes paper/generated/annex_prompts.tex and paper/generated/annex_responses.tex. Prompts and replies are copied verbatim from
results/*/records.jsonl, except that long numeric blocks are cut and the cut is marked "[... N lines omitted in this annex ...]".
Non-ASCII characters in replies are transliterated so the paper compiles with plain pdflatex.
"""
from __future__ import annotations

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "generated")

ASCII = {"\u2212": "-", "\u2013": "-", "\u2014": "--", "\u2248": "~", "\u00d7": "x", "\u2192": "->", "\u2018": "'", "\u2019": "'",
         "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2264": "<=", "\u2265": ">=", "\u00b1": "+/-", "\u03b8": "theta",
         "\u03c0": "pi", "\u2022": "*", "\u00b7": ".", "\u221a": "sqrt", "\u2260": "!=", "\u00b2": "^2", "\u2192": "->"}


def ascii_text(s: str) -> str:
    for k, v in ASCII.items():
        s = s.replace(k, v)
    return s.encode("ascii", "replace").decode().replace("?", "?")


def records(folder: str):
    path = os.path.join(ROOT, "results", folder, "records.jsonl")
    return [json.loads(line) for line in open(path)]


def cut(text: str, head: int, tail: int = 0, width: int = 118) -> str:
    """Keep `head` lines and `tail` lines; wrap very long lines at `width` characters (the code block is not auto-wrapped)."""
    lines = ascii_text(text).strip("\n").split("\n")
    if len(lines) > head + tail + 1:
        omitted = len(lines) - head - tail
        lines = lines[:head] + [f"[... {omitted} lines omitted in this annex ...]"] + (lines[-tail:] if tail else [])
    out = []
    for ln in lines:
        while len(ln) > width:
            out.append(ln[:width] + " \\")
            ln = "    " + ln[width:]
        out.append(ln)
    return "\n".join(out)


def clip(text: str, n: int) -> str:
    text = ascii_text(text)
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " [... truncated in this annex ...]"


def block(title: str, body: str, label: str = "", note: str = "") -> str:
    lab = f"\\label{{{label}}}" if label else ""
    return (f"\\subsubsection*{{{title}}}{lab}\n" + (f"{note}\n\n" if note else "")
            + "\\begin{lstlisting}\n" + body + "\n\\end{lstlisting}\n")


def prompts() -> str:
    parts = []
    r = [x for x in records("a1_claude/2d_claude-cli_opus_1795686844") if x["truth"] == "circle"][0]
    parts.append(block("A1, 2D suite, no candidate list (opus, \\texttt{circle\\_0})", cut(r["prompt"], 24, 12),
                       "pr:a1-2d", "The version with candidates adds, before the closing instruction, a \\texttt{Candidates:} list of the four "
                       "descriptions and a \\texttt{VALID\\_ANSWERS:} line, and ends with \\texttt{ANSWER: <exactly one of the candidate names>}. "
                       "Candidate order is shuffled per network."))
    r = [x for x in records("a1_claude/lenet_claude-cli_opus_1796280463")][0]
    parts.append(block("A1, CNN suite, scaled view (opus, \\texttt{" + r["file"].replace("_", "\\_") + "})", cut(r["prompt"], 30, 22),
                       "pr:a1-lenet"))
    r = [x for x in records("a2_claude/claude-cli_sonnet_1795690537") if x["task"] == "xor2d" and x["round"] == 1][0]
    parts.append(block("A2, small MLP, zero-shot (task \\texttt{xor2d})", cut(r["prompt"], 40), "pr:a2-mlp"))
    r = [x for x in records("a2_claude/claude-cli_sonnet_1795690537") if x["task"] == "xor2d" and x["round"] == 2]
    if r:
        parts.append(block("A2, small MLP, feedback section appended in round 2", cut(r[0]["prompt"].split("PREVIOUS ATTEMPTS")[1], 14),
                           "pr:a2-mlp-fb", "Everything before this section is identical to the zero-shot prompt."))
    r = [x for x in records("a2_lenet/claude-cli_sonnet_1796621274") if x["task"] == "lenet_mnist" and x["round"] == 1][0]
    parts.append(block("A2, CNN, zero-shot (task \\texttt{lenet\\_mnist})", cut(r["prompt"], 60), "pr:a2-lenet"))
    r = [x for x in records("a2_lenet/claude-cli_sonnet_1796621274") if x["task"] == "lenet_mnist" and x["round"] == 2][0]
    parts.append(block("A2, CNN, feedback section appended in round 2", cut(r["prompt"].split("PREVIOUS ATTEMPTS")[1], 12, 3),
                       "pr:a2-lenet-fb", "Only the scores of all attempts and the weights of the best one are shown."))
    rs = {(x["task"], x["trial"], x["round"]): x for x in records("a2_text/claude-cli_sonnet_1796712811")}
    parts.append(block("A2, flan-t5-small output layer, zero-shot (task \\texttt{text\\_dbpedia})", cut(rs[("text_dbpedia", 0, 1)]["prompt"], 40),
                       "pr:a2-t5"))
    parts.append(block("A2, flan-t5-small output layer, feedback section in round 3 (trial 0)",
                       cut(rs[("text_dbpedia", 0, 3)]["prompt"].split("PREVIOUS ATTEMPTS")[1], 6, 2, width=110), "pr:a2-t5-fb",
                       "The two attempts are shown with scores, per-class prediction counts and recall, and the list of words that were "
                       "not single tokens; the best attempt's JSON follows (cut here)."))
    return "\n".join(parts)


def responses() -> str:
    parts = []
    r2 = records("a1_claude/2d_claude-cli_opus_1795686844")
    circle = [x for x in r2 if x["truth"] == "circle"][0]
    parts.append(block("R1. Reading, no candidate list: correct (opus, circle\\_0, answer \\texttt{" + str(circle["pred"]) + "}, confidence "
                       + str(circle["conf"]) + ")", clip(circle["response"], 3600), "re:read-ok"))
    sine = [x for x in r2 if x["truth"] == "sine"][0]
    parts.append(block("R2. Reading, no candidate list: a plausible wrong answer (opus, \\texttt{" + sine["file"].replace("_", "\\_")
                       + "}, truth sine, answer ``two moons'')", clip(sine["response"], 3400), "re:read-moons"))
    sh = [x for x in records("a1_claude/2d_SHUFFLED_claude-cli_opus_1795670854") if x["file"] == "circle_0.npz"][0]
    parts.append(block("R3. Reading, shuffled control (opus, circle\\_0 with every tensor permuted, answer \\texttt{" + str(sh["pred"])
                       + "}, confidence " + str(sh["conf"]) + ")", clip(sh["response"], 2600), "re:read-shuffled"))
    ln = [x for x in records("a1_claude/lenet_claude-cli_opus_1796122703") if x["file"] == "kmnist_1.npz"][0]
    parts.append(block("R4. Reading the CNN's dataset: wrong (opus, \\texttt{kmnist\\_1}, answer \\texttt{" + str(ln["pred"]) + "}, confidence "
                       + str(ln["conf"]) + ")", clip(ln["response"], 3200), "re:read-lenet"))
    xr = [x for x in records("a2_claude/claude-cli_sonnet_1795690537") if x["task"] == "xor2d" and x["round"] == 1][0]
    parts.append(block("R5. Writing a small MLP, zero-shot (sonnet, xor2d, balanced accuracy " + f"{xr['score']:.3f})", clip(xr["response"], 2400),
                       "re:write-xor"))
    lw = [x for x in records("a2_lenet/claude-cli_sonnet_1796621274") if x["task"] == "lenet_mnist" and x["trial"] == 0 and x["round"] == 1][0]
    parts.append(block("R6. Writing all CNN weights (sonnet, lenet\\_mnist, round 1; test accuracy " + f"{lw['test_score']:.3f})",
                       cut(lw["response"], 8, 3, width=110), "re:write-lenet",
                       "The reply is about 2,200 numbers; only its first and last lines are kept here, the complete reply is in "
                       "\\texttt{records.jsonl}."))
    rs = {(x["task"], x["trial"], x["round"]): x for x in records("a2_text/claude-cli_sonnet_1796712811")}
    for rnd in (1, 3):
        x = rs[("text_dbpedia", 0, rnd)]
        parts.append(block(f"R{7 if rnd == 1 else 8}. Writing the T5 output layer (sonnet, DBpedia-14, trial 0, round {rnd}; test accuracy "
                           f"{x['test_score']:.3f}, ignored words {len(x['ignored_words'])})", cut(x["response"], 12, 0, width=116),
                           f"re:write-t5-{rnd}", "First lines of the reply; the JSON entries for the remaining classes are cut."))
    bl = [x for x in records("a2_claude/claude-cli_sonnet_1796363541") if x.get("status") == "blocked"][0]
    parts.append(block("R9. A refusal (sonnet, prompt version 1, spiral2d, round 1)", clip(bl["response"], 1200), "re:refusal",
                       "The prompt asked the model to ``reason step by step first''. The harness records this as \\texttt{blocked}, never as a score."))
    return "\n".join(parts)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, text in [("annex_prompts.tex", prompts()), ("annex_responses.tex", responses())]:
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write("% generated by paper/make_annex.py; do not edit\n" + text)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()

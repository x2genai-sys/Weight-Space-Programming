# What can a language model do with network weights without tools? A controlled study

*Working draft, 2026-12-08. Numbers for finished experiments are quoted here; live numbers are in `tables.md`.*
*[TODO] marks what is missing. Check every number against `tables.md` before submitting.*

## Abstract (draft)

We ask what a general-purpose LLM can do with the weights of a neural network when it has no tools and no gradients. Using Claude
Sonnet 5.5 and Opus 5.5, we test reading (name the task a network was trained on) and writing (produce weights that solve a task),
each with controls. Both models identify 2D decision shapes from weights well above chance (0.73-0.78, chance 0.25); on Opus the
effect disappears when weights are shuffled. Neither model identifies the training dataset of a small CNN. Writing all 2,202 weights
of that CNN gives accuracy well below gradient training but above random networks on MNIST and Fashion-MNIST, and revisions with
feedback improve more than random weight noise with the same budget. [TODO: one sentence on the flan-t5-small output layer once the
runs finish.]

## 1. Question and contributions

1. A reading result with a shuffled-weights control that separates real reading from surface statistics (Fig. 2).
2. A negative result for CNN dataset naming across several framings (Fig. 3). This agrees with prior work and is not new by itself.
3. CNN writing with separate feedback and test images, and a same-budget noise control for the feedback gain (Fig. 4).
4. Writing the output layer of a small language model over named vocabulary words, compared with label words, mechanical word
   expansion, a trained head and a no-model keyword control (Fig. 5).

Do not claim to be first at weight-space programming, or at doing it in a language model (see Related work).

## 2. Method

![pipeline](figures/fig1_pipeline.png)

* **Programmer models.** `claude-sonnet-5-5` and `claude-opus-5-5` through headless Claude Code, with no built-in tools, no MCP
  servers and an empty working directory. Temperature cannot be set. Replies are cached, so a re-run is not a new sample.
* **Reading.** 2D: 40 MLPs (2-16-16-1) on XOR, circle, spiral, sine. CNN: 15 networks (2,202 weights) on MNIST, Fashion-MNIST,
  KMNIST. Control: permute the entries of each tensor.
* **Writing.** 2D classification and CartPole; all CNN weights; the output layer on frozen flan-t5-small:
  `score(c) = b_c + sum_w a_cw z(w)`, at most 20 words per class, where `z(w)` is the standardized log-probability of word `w` as the
  first decoder token. Standardization uses the feedback texts without labels.
* **Feedback.** The model sees scores on 2,000 fixed training examples, which also select the best attempt. Reported scores are on
  test data (SST-2 uses the validation split, 872 sentences).
* **Prompts.** Version 2 asks for a summary of at most two sentences plus the numbers. Version 1 ("reason step by step") drew
  refusals in category `reasoning_extraction`. Results from the two versions are never pooled. That the wording caused the refusals
  is our inference.

## 3. Results

### 3.1 Reading 2D function shape
![2d](figures/fig2_read_2d.png)

Both models are far above chance. Opus falls to chance on shuffled weights (0.23); Sonnet stays at 0.43, mostly on XOR, so part of
its score uses surface cues. Without a candidate list both drop to about 0.6; many sine networks are then called "two moons".

### 3.2 Reading the CNN's training dataset
![lenet read](figures/fig3_read_lenet.png)

Every interval includes chance, and shuffled weights often score as well as real ones. A repeat sample (Opus, scaled view) gave
7/15 again, with 6/15 shuffled against 8/15 before. A nearest-centroid classifier on 8 weight statistics gets 9/15, so there is
some signal, though 15 networks cannot say how much.

### 3.3 Writing small MLPs (closed experiments, 3 trials)

| Model | Rounds | xor2d | circle2d | cartpole |
|---|---:|---:|---:|---:|
| Sonnet | 1 (prompt v1) | 1.00 | 0.99 | 1.00 |
| Opus | 1 (prompt v1) | 1.00 | 0.99 | 1.00 |

These tasks are at the ceiling and cannot rank models. Harder 2D tasks have only a one-trial prompt v2 pilot (Sonnet: sine 0.998,
spiral 0.670 then 0.945 after one round of feedback), so report it as anecdotal or leave it out.

### 3.4 Writing all CNN weights
![lenet write](figures/fig4_write_lenet.png)

Four rounds raise mean test accuracy by 0.03 to 0.17. The best noise setting raises it by at most 0.04. Many single revisions are
worse than the one before; the curve shows the attempt selected on feedback data. KMNIST stays near the best random networks.
There is no consistent model ranking with 3 trials.

[TODO] Best of 4 independent zero-shot samples vs 4 feedback rounds. Without it, do not claim that feedback beats resampling.

### 3.5 Writing the output layer on flan-t5-small
![t5](figures/fig5_write_t5.png)

[TODO when runs finish.] Early Sonnet zero-shot (3 trials): DBpedia +0.05 over label words, AG News +0.015, SST-2 -0.01 (no headroom
there). Mechanical neighbour expansion adds nothing over label words. The same words used as plain keywords score far lower, so
the result needs both the written words and T5.


[Draft Text] The output-layer experiment provides a mixed but informative result. On DBpedia-14, Sonnet's mean test accuracy improves from 0.916 after one round to 0.945 best-so-far after four rounds, compared with 0.867 for the label-words baseline. All three trials improve, and the final result remains below the trained linear head (0.982). On AG News, the corresponding improvement is smaller (0.868 to 0.873), while on SST-2 it reaches 0.880, slightly below the label-words baseline (0.884). Thus, feedback-based output-layer writing is most effective on DBpedia-14 in these experiments, rather than providing a consistent advantage across datasets.

Using the written words as plain keywords without T5 produces substantially lower accuracy (0.788 on DBpedia-14, 0.587 on AG News, and 0.570 on SST-2 after four rounds). Mechanical neighbour expansion provides no improvement over the label-words baseline. These controls suggest that the results depend on the interaction between the selected words and the frozen T5 model, rather than on the words alone.



## 4. Limitations

* One model family, closed models, no temperature control, effort setting not recorded.
* Three trials per writing task; 10 to 40 networks per reading condition. No correction for multiple comparisons.
* Small networks. For T5 only an output layer is written, in a basis we chose; this is close to verbalizer design.
* Benchmarks are public, and the programmer has probably seen them: it may use knowledge of AG News or DBpedia classes.
* The noise control is a weak optimizer.

## 5. Related work

Read the papers before citing. Notes below come from abstracts, partial HTML or search summaries.

* Takehi et al., "Sparks of Weight-Space Programming" (Nov 2026): the original post.
* [Skianis & Likas, 2611.26841](https://arxiv.org/abs/2611.26841): frontier models edit weights of Qwen and other language models
  using Python tools, compared with fine-tuning. Closest to our language-model experiment; we use no tools and a far smaller edit.
* [Goworek et al., 2611.21449](https://arxiv.org/abs/2611.21449): replication; reading input layers; digit networks averaging 50%
  (GPT-6 Astra).
* [Ahmed, 2611.08070](https://arxiv.org/abs/2611.08070): CNN dataset naming, famous-dataset prior, shuffle controls.
* [Hu et al., Knowledgeable Prompt-tuning, ACL 2022](https://arxiv.org/abs/2108.02035): expanded, weighted label words. Our T5 task
  must be positioned against it.

## 6. Before submission

- [ ] T5 runs finished, Section 3.5 and abstract written
- [ ] Resampling control run
- [ ] Related work read in full
- [ ] Code, prompts and `records.jsonl` released; check logs and records for anything private first
- [ ] arXiv endorsement checked

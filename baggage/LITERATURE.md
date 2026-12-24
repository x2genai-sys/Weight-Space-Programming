# Tools and literature behind the phase-1 changes (2026-12-23)

Short, practical notes: what each source changed in `bwsp`, not a related-work section.

## What the first results showed

| finding (full test sets unless noted) | consequence |
|---|---|
| `add_novel` k=10: imprint 0.0004, gradient row fit (`gradlinear`) 0.0044, Sonnet agent 0.0014-0.0037 | no head-row method, LLM or not, can do this task: base8 was trained with the novel objects as *background*, so its class features suppress them |
| diagnostic, 300 imgs/split: gradient **full** fine-tune on the same 40 dev images 0.02-0.11 depending on the recipe (`finetune` with fresh class rows 0.067, base retention 0.36; kept rows 0.020; a scratch run from `base8.pt` 0.114, base 0.68); frozen backbone+neck 0.024 | the information is in the data but needs feature learning; row edits are the wrong lever for `add_novel` |
| diagnostic: same 4 rows erased from `full12` (features *did* learn them): imprint 0.053 (base 0.76 -> 0.40), Fisher/LDA 0.056 (base kept), gradlinear 0.176, intact 0.456 | a task where a weight edit *can* work and closed-form baselines leave headroom -> new task `relearn_novel` |
| plain imprinting drops base mAP to 0.12-0.40 | new rows win the per-cell argmax on base objects; Fisher rows calibrated against other classes' cells keep retention ~1 -> new baseline `lda` |
| YOLOE-11s on PIDray (300 imgs/split): text prompts 0.010, visual prompts from the 120 dev boxes 0.033, gradlinear 0.020 | open-vocabulary features transfer poorly to X-ray (as RAXO reports); visual prototypes beat text and even beat gradient rows -> task `add_yoloe` + baseline `vprompt` |
| Codex agent: every MCP call "user cancelled" | known `codex exec` bug, fixed by per-server/per-tool `approval_mode="approve"` (reproduced and verified) |
| text form: replies with 78-90 numbers instead of 80 | LLMs miscount long lists -> channel-indexed tables and sparse `{"channel": w}` rows (prompt v2) |
| Sonnet agent wrote its own logistic-regression Adam loop (no autograd, not flagged) | rules now say hand-written iterative optimisers are gradient training; audit flags "manual optimiser" for review |
| "local qwen3-coder" runs were served by `qwen4-35b-a3b-uncensored`; text replies hit the 16k token cap | check `/v1/models` before a local run; raise `--max-tokens` for thinking models |

## Sources and how they are used

**Few-shot detection, class-row construction**
- Wang et al., *Frustratingly Simple Few-Shot Object Detection* (TFA), ICML 2020, arXiv 2003.06957, code FsDet. Fine-tuning
  only the last layer on a balanced k-shot set is a strong baseline; cosine classifier. -> our `gradlinear` (rows only) and
  `finetune` (whole model) references bracket what an edit can reach.
- Qi, Brown, Lowe, *Low-Shot Learning with Imprinted Weights*, CVPR 2018. -> `imprint` baseline; the Fisher variant (`lda`) is
  the closed-form, discriminative version (negatives include other classes' cells) with dev-calibrated bias.
- Tao et al., few-shot X-ray prohibited item detection benchmark (ACM MM 2022): few-shot is a recognised X-ray setting; their
  numbers are far below full training, matching what we see.

**Open-vocabulary detectors and X-ray**
- Wang et al., *YOLOE: Real-Time Seeing Anything*, arXiv 2503.07465; in ultralytics (`YOLOE`, `set_classes`, `get_text_pe`,
  `YOLOEVPSegPredictor.get_vpe`, `YOLOEDetect.fuse`). Fusing turns prompts into an ordinary 1x1 class conv -> the same
  edit surface as our YOLO11 tasks (`bwsp/yoloe.py`).
- Garcia-Fernandez et al., *Superpowering Open-Vocabulary Object Detectors for X-ray Vision* (RAXO), ICCV 2025, arXiv
  2503.17071. Training-free: replaces text embeddings with X-ray visual prototypes, up to +17 mAP. -> confirms the `vprompt`
  design (visual prototypes > text on X-ray) and is the next baseline to add (web RGB images + material transfer).
- OVXD, *Open-Vocabulary X-ray Prohibited Item Detection via Fine-tuning CLIP*, arXiv 2406.10961 (PIXray, PIDray).

**Datasets**
- PIDray (Wang et al., ICCV 2021 / IJCV 2023): 12 classes, easy/hard/hidden test. All test images contain threats.
- SIXray (Miao et al., CVPR 2019): 1,059,231 images, <1% positive; SIXray10/100/1000 subsets. The source of threat-free
  images for false-alarm / AUROC metrics (`metrics.image_level`), which PIDray cannot provide. Not wired in yet.

**Training-free adaptation (next task family)**
- Li et al., *Revisiting Batch Normalization for Practical Domain Adaptation* (AdaBN), arXiv 1603.04779: re-estimate BN
  statistics on target images, no labels, no gradients. A scanner/palette-shift task (different vendor colour maps) would have
  AdaBN as its no-LLM baseline and an exact weight-space fix for channel permutations (permute the first conv's input
  channels). Not implemented yet.

**LLM-driven search against an evaluator**
- AlphaEvolve (DeepMind 2025) and the open-source OpenEvolve (`pip install openevolve`; MAP-Elites + islands, user-supplied
  evaluator, can use Claude Code as backend). Our agent form is a single session with a forward budget; an evolve-style
  outer loop over agent-written edit *programs*, scored on dev, is the industrial way to spend more compute. Not wired in.

**Codex CLI non-interactive MCP**
- openai/codex issues #24135 and #29857: in `codex exec` MCP calls are auto-cancelled because nobody can approve them.
  Fix used: `-c mcp_servers.wsp.default_tools_approval_mode="approve"` plus per-tool `approval_mode="approve"` (codex-cli
  0.146; verified with a stub server: cancelled without, executed with). The `--dangerously-bypass-approvals-and-sandbox`
  workaround is *not* used.

## Round 3 (2026-12-24): the weight-space-programming papers and repos in `Related_WSP/`

| source | what we took | where |
|---|---|---|
| **WeightCode** (arXiv 2611.25476) | the *program* is the result, not the weight diff: keep it and rerun it without the LLM on other data and networks (their reruns keep 83-110% of the gain, copied edits almost none) | `--agent replay` |
| | successive programs: give the LLM an existing program to build on | `--guide program` |
| | candidates are chosen on data other than the fitted examples, under a retention bound | technique 5 in `guide.py` |
| **Edit-Ready Training** (arXiv 2611.26408) | LLM editors almost always make rank-one head edits; where the features do not separate a concept such edits stay weak (their Waterbirds 0.33-0.50, our `add_novel`) | technique 7; see "next" |
| **WeightBench** | infrastructure failures are rerun, not scored; flagged runs are read by a person before use | void trials and audit list in `collect.py` |
| **Sparks of WSP** and the `weight-space-programming` skill | an edit can remove an obstacle that hides an ability, it cannot add a missing one; cheap dense measurements first; confirm on items not used to choose | techniques 5, 7 |
| `weightspace` | the same loop as our kernel (sandboxed Python, budget, checkpoints); nothing to add | - |

Our own ledgers gave the most useful technique: positives chosen by the IoU of the *predicted box*, graded targets, flipped and
transposed views, a prior from the working rows. It is the `ridge` baseline and techniques 1-3 of the guide.

Next, not implemented: an edit-ready base detector. `add_novel` is hard because `base8` learned the novel objects as background;
rehearsing row edits during base training (ERT) targets that, but needs a new training loop and changes the task's start model.

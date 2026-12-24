"""Optional prompt additions for the agent form (run_agent --guide). They are an experimental condition: records carry
guide = none | notes | program, and results must not be pooled across them.

  notes    exact helper signatures (agents lost several calls guessing them) and techniques, from two sources:
             - the WSP papers and repos in Related_WSP/: WeightCode (2611.25476), Edit-Ready Training (2611.26408),
               Sparks of WSP, WeightBench, the weight-space-programming skill
             - our own ledgers: what the best relearn_novel programs had in common
           So with a guide the score is no longer "the LLM found this alone".
  program  notes + the source of the `ridge` baseline, to start from and improve (WeightCode's successive programs). The number
           to beat is then `ridge` itself, not `lda`.
"""
from __future__ import annotations

import inspect

NOTES = """

HELPER DETAILS
- yc.cls_features(model, paths_or_images) -> (feats, geos): feats is a list of 3 NUMPY arrays (N, C, H, W); geos has one \
(ratio, (padx, pady), (h, w)) per image. yc.strides(model) is a function returning [8, 16, 32].
- yc.cell_labels(boxes, cls, geos[i], stride, (H, W)) -> (H, W) int array: -1 background, -2 ignore, else class id.
- yc.letterbox(img) -> (640x640 array, ratio, (padx, pady)); yc.to_batch([arrays], DEVICE) -> model input; \
yc.raw_forward(model, x) -> (B, 4 + classes, 8400): boxes xywh in letterbox pixels, then sigmoid scores; cells are ordered by \
scale (6400, 1600, 400). yc.nms(pred, classes=EVAL_IDS) decodes it as the scorer does.
- Cache the features and predicted boxes once (forward units), then fit and cross-validate offline: re-scoring cached features \
costs no units.

TECHNIQUES THAT WORKED ON SUCH TASKS
1. mAP50-95 rewards ranking the best-localised cell first. Take as positives the cells whose PREDICTED BOX overlaps the object \
well (IoU), not the cells near its centre, and let the target logit grow with that IoU.
2. Fit rows in closed form (weighted ridge or regularised LDA) and shrink towards something sensible: the mean of the working \
class rows, or the row's start value.
3. More views of the few dev images help: flips, transposes, zoom-out, overlays of two scans (X-ray images multiply).
4. Use other objects as negatives, with their own weight, so that new rows do not fire on them; leave the working rows untouched.
5. Choose settings by cross-validation split BY IMAGE (all views of an image in one fold), never by the score on the images you \
fitted. Try few, clearly different candidates; keep a change only if it wins by more than the noise between folds.
6. Check the box branch: if the predicted boxes at the objects are poor, no class row can fix that; its last conv can be refitted \
in closed form too, and a scale whose boxes are bad can be biased down.
7. An edit can uncover what the features already encode; it cannot add what they lack. If one layer does not separate the \
classes, look at an earlier one before tuning further.
8. Submit a first working version early, then improve and submit again."""

PROGRAM = """

STARTING PROGRAM
This closed-form program already works on this kind of task. Run it first, submit, then try to beat it: find what limits it here \
(which classes, scales, boxes, false alarms) and change that. Submit a change only if image-level cross-validation supports it.
```python
{src}
write_rows(model, ridge_rows(model, dev, TARGET_IDS, BASE_IDS, yc), yc.cls_convs)
```"""


def guide_text(level: str, prep) -> str:
    if level == "none":
        return ""
    if level == "notes":
        return NOTES
    from .imprint import ridge_rows, write_rows

    return NOTES + PROGRAM.format(src="\n\n".join(inspect.getsource(f) for f in (ridge_rows, write_rows)))

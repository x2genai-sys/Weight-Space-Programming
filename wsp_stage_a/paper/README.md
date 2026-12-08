# Paper reporting

| File | What it is | Edit by hand? |
|---|---|---|
| `draft.md` | Paper draft: claims, method, results text, limits, related work | yes |
| `tables.md` | All result tables, with trial counts | no (generated) |
| `figures/` | `fig1`-`fig5` as PNG and PDF | no (generated) |
| `make_report.py` | Builds `tables.md` and `figures/` from `../results` and `../logs` | |
| `baseline_neighbors.py` | Non-LLM word-expansion baseline for the T5 tasks; result in `data/neighbors.json` | |

Update after any run finishes (no LLM calls, safe while runs are going), from `wsp_stage_a/`:

```bash
python -m paper.make_report
```

After new LeNet feedback runs, first refresh the noise control: `python -m wsp.control_tweaks | tee logs/a2lenet_control_tweaks.txt`.

Not generated: the 2D and CartPole writing tables in `draft.md` are copied from `../README.md` (those experiments are closed), and the
A1 rows come from the log files named in `make_report.py`.

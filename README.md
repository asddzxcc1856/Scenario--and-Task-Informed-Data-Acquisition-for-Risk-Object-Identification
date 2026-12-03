# Scenario- and Task-Informed Data Acquisition for Risk Object Identification (working repository)

Code, paper draft and project page for data selection on RiskBench with a risk-tube model.
Everything here is **work in progress**: `docs/CHANGELOG.md` lists every change by date, and results that do not exist yet are marked pending.

## Setting (final design)
- Selection unit: complete scenario. Budget unit: 3-frame windows (stride 1), fixed total windows, scenarios never cut.
- Data: RiskBench (7,217 scenarios in our copy), BP/BCP map split: test = maps 10, A6, B3; val = map 5; train = other maps (4,314 labelled scenarios, 80,107 windows). Budgets 10/20/30% = 8,011 / 16,021 / 24,032 windows.
- Task: the CRTP setting (arXiv:2603.23919): vision-based risk-object identification, 3 input frames, risk-tube output (8 steps, 2.0 s), metric Risk-IoU. Dataset: RiskBench. Backbone used in the current runs: V-JEPA 2.1 ViT-B/16 + LoRA predicting the CRTP risk tube (the CRTP network itself is not the backbone here).
- Protocol: Stage 1 shared random set, Stage 2 progressive acquisition with retraining (ActiveAD-style). Dev on validation maps, test only for the final table.

## Layout
| Folder | Content |
|---|---|
| `pipeline/` | new-setting runner: `ns_build.py` (data roots), `ns_budget.py` (window budget rule), `ns_run.py` / `ns_queue.py` / `ns_chain.py` (train + evaluate), `ns_metrics.py` (Risk-IoU on the test maps), `split_bp.py` (map split manifest) |
| `selection/` | baseline selectors. `refm_selectors.py` = our simple re-implementations (kept for comparison); `official/` = official-code wrappers (Core-Set, SIFT, KECOR) and reconstructions without public code (SEAD, subset selection), each with a `README_*.md` giving the evidence level; `specs/` = per-paper notes; `test_selectors.py` |
| `model/` | V-JEPA risk-tube model code (`vjrisk/`, `train.py`, configs), scoring / feature extraction (`sel_score.py`, `ns_extract.py`), evaluation dump (`dump_vj.py`) |
| `iso_composition/` | ISO 34504 tagging and the earlier composition (SCC) study scripts. Legacy code, kept because the proposed method builds on it |
| `paper/` | LaTeX draft (`main.tex`, `refs.bib`) |
| `docs/` | GitHub-Pages demo page (Settings -> Pages -> branch `main`, folder `/docs`): `data/results.json` -> `python build_page.py` -> `index.html`; `CHANGELOG.md` is here too |

## Not included (too large / third party)
Datasets, checkpoints, run directories, the V-JEPA code (`vjepa_risk/third_party`), the paper PDFs in `z_Reference`, and the cloned official baseline repositories. The official code we run is referenced by URL and commit:
VAAL `sinhasam/vaal` 67263f3 · activeft `jonhue/activeft` 908e363 · KECOR `Luoyadan/KECOR-active-3Ddet` c4d6aff · Core-Set `ozansener/active_learning_coreset` 5b9d491 · kcenter_greedy `google/active-learning` (Apache-2.0; one changed print line in `selection/official/vendor/`).
Evaluation (`dump_vj.py`) imports the shared RiskBench/CRTP evaluation code (`p1_common.py`, `riou_core.py`) from the CRTP repository.

## Caveats
- Paths: scripts contain absolute paths of the lab machine (`/media/.../RiskBench`). Set them to your own root before running; a cleanup to environment variables is on the to-do list.
- No LaTeX is installed on the build machine yet, so the paper has not been compiled.
- Licence: not chosen yet.

## Development
Repository conventions follow [mila-iqia/ResearchTemplate](https://github.com/mila-iqia/ResearchTemplate) (see `docs/TEMPLATE_ADOPTION.md` for what is adopted and what is planned).
```bash
pip install -e ".[torch]" pytest pre-commit ruff   # or: uv sync
pre-commit install
pytest -q tests                                  # CPU, synthetic data
```

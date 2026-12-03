# Adopting mila-iqia/ResearchTemplate

Template: https://github.com/mila-iqia/ResearchTemplate (commit e6d12a5, MIT). It is a Copier template: Hydra configs + PyTorch Lightning + W&B + uv + mkdocs + pytest + pre-commit, with demo algorithms (image classifier, LLM fine-tuning, JAX PPO).

## Stage A (done): repository conventions, no code moved
| Template element | Here |
|---|---|
| `pyproject.toml` (metadata, dependency groups, ruff, pytest) | `pyproject.toml` (light dependencies; torch / paper as extras; ruff limited to real errors) |
| `.pre-commit-config.yaml` (hygiene hooks, ruff) | `.pre-commit-config.yaml` (same hooks, line length 99) |
| `tests/` + CI test workflow (`build.yml`) | `tests/test_selectors.py` + `.github/workflows/tests.yml` (CPU, synthetic data) |
| `.github/workflows/docs.yml` | not adopted: `docs/` is the GitHub-Pages demo page, the paper is built by `.github/workflows/paper.yml` |
| Copier + `template-sync.yml` | not used (we did not generate the repo with `copier`, so there is no upstream sync) |
| LICENSE | not added: the licence of this project is not chosen yet (the template itself is MIT) |

## Stage B (planned, after the running experiments): port to the template's stack
- `project/algorithms/risk_tube.py`: `LightningModule` around the V-JEPA risk-tube model (same loss, optimiser, warm-up + cosine schedule as `model/train.py`).
- `project/datamodules/riskbench.py`: the window dataset over complete scenarios (`model/vjrisk/data.py`) with the BP/BCP split.
- `project/configs/`: Hydra configs for budget (frames), rounds, seeds, selection method; replaces the argv-driven `pipeline/ns_*.py`.
- Check of equivalence before switching: same Risk-IoU on a fixed checkpoint and same training loss curve as the current trainer on a fixed seed.
- Paths: replace the absolute lab paths by a `RISKBENCH_ROOT` setting (the template's `project/utils/env_vars.py` pattern).

Not adopted on purpose: JAX, Hugging Face and W&B dependencies, the demo algorithms, the remote-SLURM launcher.

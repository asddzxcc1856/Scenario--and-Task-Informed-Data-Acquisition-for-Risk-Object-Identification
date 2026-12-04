# Changelog (newest first)

## 2026-12-04
- One scheduler for all machines (`pipeline/ns_sched.py`: s25 GPU 0/1, s15, cp14 through Slurm); HPC executor `pipeline/ns_hpc.py` (the HPC home is very slow for small files: env and data are unpacked into the node's tmpfs per job). Equivalence of the hosts: `docs/EQUIVALENCE.md`.
- Dataset enumeration made order-independent (sorted scenarios) so every host builds the same windows.
- Convergence study (validation): 7,500 updates is enough (10%: 7,500->15,000 = +0.007; 30%: 7,500->22,500 = -0.007; 2,500 is too few). 7,500 updates per round.

## 2026-12-03 (design revision 2)
- Live monitor page (`pipeline/ns_monitor.py`, port 8790, read-only) and load sharing with the lab workstation s15 (`pipeline/ns_s15.py` submit/pull, `pipeline/s15/ns_worker.py`); methods and run ids use the papers' official names (`pipeline/ns_names.py`).
- Real LaTeX build of this version: `paper/pdf/2026-12-03_latex_2.pdf` (4 pages, 0 LaTeX errors).
- Baseline table restructured into Method / Selection mechanism / Implementation status / Adaptations, with the special cases moved to a Notes paragraph (paper Table II, project page column renamed).
- Repository conventions from mila-iqia/ResearchTemplate (stage A): `pyproject.toml`, `.pre-commit-config.yaml`, `tests/` + `tests.yml`, `docs/TEMPLATE_ADOPTION.md`. The Lightning/Hydra port is planned for after the running experiments.
- First REAL LaTeX build (cloud, IEEE ITSS conference template): `paper/pdf/2026-12-03_latex.pdf`, 4 pages, no LaTeX errors, 7 box warnings; `latest.pdf` now points to the real build, the reportlab preview moved to `latest_preview.pdf`. Helper: `paper/fetch_cloud_pdf.sh`.
- Bibliography: IEEEtranBST2 (IEEEtran.bst 1.12 + IEEEabrv.bib, `paper/template/IEEEtranBST2/`, copies next to `main.tex`); `refs.bib` uses the IEEEabrv macro `IEEE_J_ITS`.
- Workflow: non-interactive apt, 25-minute timeout (the first runs hung/failed); preview PDF `2026-12-03_5.pdf`.
- Paper switched to the IEEE ITSS conference template (`paper/template/`, `[conference]` IEEEtran 1.6b; the class file is copied next to `main.tex`). Preview PDF `paper/pdf/2026-12-03_4.pdf`.
- Added `.github/workflows/paper.yml`: cloud compile of `paper/main.tex` with TeX Live (Overleaf-style); NOT pushed yet.
- Project page moved from `project_page/` to `docs/` so GitHub Pages can serve it; `build_page.py` copies the newest preview PDF into `docs/paper/latest.pdf`.
- Paper title set to "Scenario- and Task-Informed Data Acquisition for Risk Object Identification" (paper, project page, README, PDF metadata). Dated PDF: `paper/pdf/2026-12-03_3.pdf`.
- Convergence study started (validation maps only): updates vs. Risk-IoU for random 10% / 30% / 100%; per-round update count is undecided until it finishes.
- Budget unit changed from windows to TOTAL FRAMES (F_i = windows_i + 2; constraint sum F_i <= B, longest ranked prefix that fits). Windows are recorded as an auxiliary statistic. B = 8,874 / 17,747 / 26,620 frames (10/20/30% of 88,735).
- Training strategy changed to continual training: each round starts from the previous round's weights (fresh optimizer, 7,500 updates on the cumulative labelled set). The earlier independent-from-pretrained runs (ns_rand10/20/30, ns_full, ns_coreset20) are kept as an ablation.
- First results (seed 0, from pretrained, window budget): random 10/20/30% Risk-IoU 0.305 / 0.316 / 0.324; 100% data (0.75 epoch) 0.315.
- Stage-2 driver `pipeline/ns_stage2.py` (extract features of the previous model, select with a baseline up to the budget).
- VAAL now runs the official VAE, discriminator, sampler and objective on frames (faithful adaptation; official defaults at tiny scale do not separate labelled/unlabelled data, see `selection/official/README_vaal.md`).
- Final experiment design fixed: complete-scenario selection, fixed total 3-frame-window budget (`pipeline/ns_budget.py`).
- BP/BCP map split adopted for all four interaction types (`pipeline/split_bp.py`, `ns_build.py`); validation roots added for development.
- Baselines: Core-Set, ActiveFT (SIFT) and the KECOR selector run official code; SEAD and subset selection reconstructed from the papers (`selection/official/`); ActiveAD, CRB, PPAL, UMD, Diversity-based excluded (reasons in `selection/refm_selectors.py`).
- Runs started (seed 0): 100% data and random 10/20/30%. No selection method evaluated yet.
- Paper draft (`paper/`) and project page (`project_page/`) created; all results pending.
- `paper/build_pdf.py`: preview PDF without a TeX engine; first dated build `paper/pdf/2026-12-03.pdf` (6 pages, all results pending).
- References: authors read from the PDFs in z_Reference; RiskBench and CRTP papers added.

## 2026-12-04 (naming)
- The method of Hübotter et al. (ICLR 2025, `activeft` library) is called **ActiveFT** in the paper, page and monitor (user decision). Run ids and checkpoints keep the prefix `SIFT_` so that finished runs are not lost; labels are mapped to ActiveFT.
- Naming (user): the composition-based method is called **Scenario Condition Compositions (SCC)**, not ISO. Methods continued from the SCC round-1 model carry the suffix `-SCC` (Core-Set-SCC, ActiveFT-SCC, KECOR-SCC, VAAL-SCC, SEAD-SCC, SEAD-mean-SCC, SCC-Random); `Ours` = SCC round 1 + evaluation-guided Stage 2; `Eval-Guided` = random round 1 + evaluation-guided Stage 2. Round-1 model of SCC keeps the run id `Ours_10_s<k>`.

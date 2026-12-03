# KECOR - official selection adapter

Evidence level: **Official (selection code) with Faithful Adaptation (input interface only).**
The max-det / NTK / rp / train-posterior code that ranks scenarios is the official KECOR NTK_lib, imported by path, unmodified.
The proxy-regression targets, embeddings and entropy come from our scenarios instead of PV-RCNN ROI heads (interface change, see below).

Files: `kecor_official.py` (adapter, `rank(feat, y, labeled, ent, n, seed=0, **hp)`), `validate_kecor.py` + `validate_kecor.log` (validation).
Run CPU only: `CUDA_VISIBLE_DEVICES='' .../envs/vjepa/bin/python validate_kecor.py` (about 1 min).

## Unchanged from the official code
- Imported from `z_Reference/repos/KECOR-active-3Ddet/pcdet/query_strategies/NTK_lib/` (nothing copied, nothing edited, no vendor/ dir):
  `algorithms.select_batch`, `selection.MaxDetSelectionMethod` (greedy pivoted-Cholesky, init diag = K_ii + maxdet_sigma^2 + entropy_sigma*entropy_i),
  `features`/`feature_maps`/`layer_features` (empirical NTK = gradient feature map over all nn.Linear layers, `rp` Gaussian sketch, GP `train` posterior with noise 0.1, scale factor None = 1/sqrt(mean train diag), float64).
- Call arguments copied from `kecor_sampling.py`: selection_method='maxdet', base_kernel='ntk', kernel_transforms=[('rp',[LATENT_DIM]),('train',[0.1,None])], maxdet_sigma=0.1, allow_float64=True, entropy_sigma=ENT_SIGMA.
- Proxy: `Linear(D,LATENT_DIM)-SiLU-Linear(LATENT_DIM,100)-SiLU-Linear(100,y_dim)`, Adam lr 2e-2, 10 full-batch MSE epochs on labelled rows (as in kecor_sampling.py).
- Defaults from `pv_rcnn_active_kecor.yaml`: LATENT_DIM=512, ENT_SIGMA=0.1 (paper text says 256; yaml/code say 512).
- Pool = unlabelled rows only, train = labelled rows only (as official).

## Changes (all input interface / environment)
1. Embeddings X (N x D) come from our scenario features instead of flattened 128-ROI x FC features; y = our proxy-regression target for labelled rows (official: ROI box regression + conf GT from a train-mode PV-RCNN pass).
2. Entropy term: caller supplies a per-scenario entropy `ent` (official: Categorical entropy of predicted-class counts per point cloud); passed as list of 0-d float64 tensors, as official.
3. Selector returns row indices into the full N (official returns frame ids); labelled rows are never in the pool so they cannot be returned.
4. Runtime on CPU (official `.cuda()`); float64 path is identical.
5. Import shims (no file edits): package alias `kecor_ntk_lib` with `__path__` = NTK_lib so the relative imports resolve without importing `pcdet` (its `__init__` pulls CUDA ops); stub `dill` module if absent (utils.py imports it, unused here); `np.Inf = np.inf` alias because `selection.py` uses `np.Inf`, removed in numpy 2.
6. Optional knobs not in official: `proxy=` (inject a trained nn.Sequential), `sketch=False` (drop `rp`, for exact-kernel validation only), `return_info` (captures selector for K inspection). Defaults = official behaviour.
- Not used by this path: `lr`, `bait_sigma`, `weight_gain`, `bias_gain` args (only consumed by custom layers/BAIT); kept to mirror the official call.

## Validation (synthetic: N=600, D=64, 8 labelled rows, n=30, targets = smooth tanh/sin of embeddings; `validate_kecor.log`)
Same weights = our `kecor`'s 2-layer proxy (hidden 256, same seed/init/training) injected into the official code.
| check | Yd=1 | Yd=3 |
|---|---|---|
| [A] prior NTK, ours (closed form) vs official autograd-feature kernel, rel Frobenius err | 1.3e-07 | 1.4e-02 |
| [B] posterior pool K, official (no rp) vs ours using official train-scale | 2.0e-07 | 1.8e-02 |
| [B'] same with official `rp` sketch 512 | 0.56 | 0.43 |
| [C] selected set overlap (30), official no-rp vs ours | 1.00, identical order | 0.97, first 5 identical, Spearman 1.00 |
| [C'] same, official with rp | 0.70 (Spearman 0.86) | 0.80 (Spearman 0.84) |

Default official config (3-layer, latent 512) vs ours, 5 seeds, Yd=3: [D] mean pairwise overlap official-official 0.51, ours-ours 0.65, official-ours 0.40 (chance 0.05). No labelled leakage, all indices distinct. [E] official ent_sigma 0 -> 0.1 changes nothing (overlap 1.00); ent_sigma 5 shifts mean entropy of selected 0.55 -> 0.81 (pool 0.50), so the entropy term is weak at 0.1 once scale is ~1/mean diag.

What matches: the greedy max-det, GP posterior and noise handling, and the NTK itself for a scalar-output proxy (to float error). What differs:
- Gradient definition: official backprops `ones_like(y)` (gradient of the SUM of outputs), ours uses the Frobenius norm of the full Jacobian (sqrt(sum_k w2_kj^2)). Identical for Yd=1; for Yd>1 ours is slightly different (1.4% kernel error here, still 0.97 overlap). Our `Yd*h h^T` last-layer term is equal to official.
- Official proxy is 3 linear layers (512, 100); ours 2 layers (256). Different kernels, different selections (official-ours 0.40 overlap, versus 0.51 official-official across seeds: seed variance alone is comparable).
- Official `rp` sketch to 512 dims is a noisy kernel approximation (K error 0.4-0.6 here, the gradient dimension is about 16k); it is the main source of official seed variability. Ours has no sketch.
- Scale: official normalises by mean train-row diag (before posterior); ours by mean over all rows (ratio 0.98-1.07 here).

## Not run
- Real PV-RCNN / point-cloud pipeline (no pcdet, no GPU); only synthetic embeddings, not our real scenario embeddings.
- SECOND/Waymo configs (ENT_SIGMA 0.5), `bait` selector, `ll`/`linear`/`laplace` base kernels.
- Multi-round loop with retraining.

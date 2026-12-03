# KECOR implementation spec (ICCV 2023, arXiv 2307.07942v1)
Sources: paper (Sec 3.2, 4.1, 4.2, 5.1, App. A-C, Alg. 1) and official code
github.com/Luoyadan/KECOR-active-3Ddet (files read: pcdet/query_strategies/kecor_sampling.py,
NTK_lib/NTK/selection.py [MaxDetSelectionMethod], NTK_lib/NTK/algorithms.py [select_batch],
NTK_lib/NTK/features.py, tools/cfgs/active-kitti_models/pv_rcnn_active_kecor.yaml).
The NTK_lib is the Holzmueller et al. batch-AL-for-regression library; KECOR reuses its "maxdet" selector.

## 1. Summary
KECOR picks, from the unlabeled pool, the subset whose latent features maximise the kernel coding rate
(a log-det of I + (n/(d eps^2)) K), i.e. a diverse+informative subset. The kernel is an empirical NTK
(sum over layers of Jacobian outer products) of a small proxy MLP trained on labeled data to mimic the detector
head. Selection is greedy. For two-stage detectors a classification-entropy term is added to the objective.
Retrain the detector after every round. Paper: 3D detection (KITTI/Waymo) + SSD on VOC07.

## 2. Exact algorithm
Paper formulas:
 (a) Coding rate: R(Z,eps) = 1/2 logdet(I + d/(eps^2 n) * Z Z^T)   (Eq 2, Z in R^{d x n}).
 (b) Kernel coding rate: R_K(M,eps) = 1/2 logdet(I + n/(eps^2 d) * K_{M,M}), K in R^{n x n}   (Eq 3; M = g(D) latent features).
     NOTE: the paper writes d/(eps^2 n) in Eq 2 and n/(eps^2 d) in Eq 3 (as typeset in the PDF text).
 (c) Objective per round: D* = argmax_{D subset DU, |D|=n} R_K(M,eps) + sigma_ent * H(Yhat)   (Eq 10); H = mean entropy of
     all classification logits (paper wording). Eq 4 (no entropy) is the one-stage/SECOND-agnostic base form.
 (d) Kernels: K_linear = m_i^T m_j (Eq 5); K_RBF = exp(-||m_i-m_j||/sigma), sigma=1.0 (Eq 11, Laplace);
     K_NTK(m_i,m_j) = <grad_theta f(m_i), grad_theta f(m_j)> = sum_l <m~_i^(l-1), m~_j^(l-1)> * <df_i^(L)/df_i^(l), df_j^(L)/df_j^(l)> (Eq 8 + factorisation);
     K_Last uses only the last-layer weight gradient (Eq 9).
 (e) Proxy net f: (L+1)-layer FC, NTK parameterisation f^(l)=sigma(W^(l) f^(l-1)/sqrt(d_l) + beta b^(l)) (Eq 6), beta=0.1;
     trained on labeled data with MSE to regress the detector-head outputs (3D box + ROI conf for PV-RCNN; ROI conf only for SECOND).
Paper hyperparameters: beta=0.1; proxy = two FC layers, d1=d2=256; sigma_ent=0.1 (KITTI) / 0.5 (Waymo), ablation {0,0.01,0.05,0.1,0.3};
 proxy trained 10 (KITTI) / 20 (Waymo) epochs; n=m=100 (KITTI), 400 (Waymo) (2.5-3% of pool); E=30 epochs, R=6 rounds (KITTI), E=40, R=5 (Waymo);
 Adam lr 0.01 one-cycle for detector; MC-dropout passes 5 (baselines). epsilon: NOT STATED numerically in paper.
Official-code steps (what actually runs; differs from paper in details):
 1. Run detector on labeled set (train-mode pass -> head regression/cls GT targets y_train; eval-mode pass -> head embeddings, 128 ROIs x SHARED_FC[-1], flattened per frame).
 2. Run detector on pool: per-frame flattened embeddings + class-count entropy of predicted labels (Categorical entropy of per-class predicted-box proportions; classes absent get count 1; 0 if no detections).
 3. Proxy: nn.Sequential(Linear(D_flat, LATENT_DIM), SiLU, Linear(LATENT_DIM, y_dim)); Adam lr 2e-2, 10 full-batch epochs, MSE on (labeled emb -> y_train). LATENT_DIM=512 in the shipped yaml (paper says 256).
 4. Kernel (BASE_KERNEL=ntk): gradient feature map of ALL nn.Linear layers (sum over layers => Eq 8); transforms for 'maxdet': ('rp',[LATENT_DIM]) random-projection sketch of the gradient features to LATENT_DIM dims, then ('train',[0.1, None]) = GP posterior transform conditioned on the labeled set with noise sigma=0.1 (so the pool kernel is the posterior covariance given labeled data; labeled frames are not re-added). float64.
 5. Greedy "maxdet" (select_batch(selection_method='maxdet', batch_size=SELECT_NUMS)): init diag_i = K_ii + maxdet_sigma^2 + ent_sigma*entropy_i (maxdet_sigma=0.1, ent_sigma=cfg ENT_SIGMA).
    repeat n times: i* = argmax diag (already-selected = -inf); stop/fall back to random fill if diag[i*] <= 0;
    l = (K[:,i*] - L L[i*,:]^T)/sqrt(diag[i*]); diag -= l^2; append l as new Cholesky column; diag[i*]=-inf.
    This is exact greedy maximisation of logdet(K_S + sigma^2 I) (pivoted Cholesky, O(N n^2) time, O(N n) memory; no explicit log-det computed and no (n/(d eps^2)) scale). Kernel columns are computed on the fly (precomp batch 32768, NN batch 8192).
 6. Return selected frame ids; remove from DU, add oracle labels to DL, retrain detector (and proxy).
Quirk: entropy enters only in the initial diag and is then reduced by the Cholesky updates (it is not a separate additive term to the final logdet); the paper's H(Yhat) "mean entropy of logits" is implemented as the class-histogram entropy of predictions above.

## 3. Per-round flow (Alg. 1)
 Pretrain detector g,h on D_L (random m frames) + proxy f -> loop while count < B: [select n via Sec 2 steps 1-6] -> label -> D_L += D* ->
 retrain g,h,f (detector retrained on updated D_L; whether from scratch or warm-started: not stated in paper text read; code uses resume/epoch interval SELECT_LABEL_EPOCH_INTERVAL=40).
 Selection is one-shot batch per round (greedy within the round); no per-sample label feedback inside a round.

## 4. Inputs needed from our system
 - Per-selection-unit latent feature m: have (768-d encoder token per frame window). A variant needs ONE vector (or a set) per clip: have via pooling.
 - Labeled-set features + labeled-set head targets y_train: have for labeled variants (their risk labels are allowed; only unselected variants' labels are forbidden).
 - Pool features from current model (no labels): have.
 - Model outputs (per-object per-horizon sigmoid risk): have -> usable as the proxy regression target and for the entropy term.
 - Model weights/head to build a proxy: proxy is a separate small MLP, trained by us: have (nothing needed from model internals beyond features).
 - Hyperparameters eps / kernel scale: not stated numerically (code: sigma 0.1 noise) -> use code values.
 - Pool ~4,300 variants x D: K is only needed implicitly; with D~768-512 sketch, memory trivial. Available.

## 5. 3D-detection-specific parts and proposed adaptation
 Specific: (i) unit = point cloud frame; embeddings = 128 ROI features x FC dim flattened; (ii) proxy regresses ROI box (7-D) + confidence from the PV-RCNN head (SECOND: conf only);
 (iii) class-count entropy of predicted 3D boxes (to offset box-heavy selections) and its sigma_ent per dataset; (iv) 2-stage vs 1-stage kernel choice (NTK vs Last).
 Proposed adaptation (risk tube, per-variant unit):
 - Variant feature M_v: mean (optionally also max) over the variant's frame windows of the 768-d token -> 768-d (or concatenate mean+std = 1536-d). Chosen because paper flattens a fixed-size ROI set per frame; variants have variable length.
 - Proxy target y_v: mean over frame windows of the model's per-object per-horizon sigmoid risk, reduced to a fixed vector (e.g. per-horizon max over objects, 8-D; plus per-horizon mean over objects, 8-D) for the MSE regression. For labeled variants the target is the model's own head output (paper regresses head outputs, not GT) -> no label use needed even there.
 - Proxy: Linear(768, 256) - SiLU - Linear(256, y_dim) (paper 256; code default 512), Adam lr 2e-2, 10 epochs, MSE. Kernel = NTK over both Linear layers, rp-sketch to 256/512, posterior conditioning on labeled variants (sigma 0.1), maxdet greedy with n = 10% of pool (~430) per round.
 - Entropy term: replace class-count entropy with mean binary entropy of the risk probabilities (all objects, horizons, frames) of the variant; sigma_ent = 0.1 as in KITTI, tuned scale-wise (see 6).
 - Round schedule: stage 1 random 10%; round 2 and round 3 each KECOR-select 10% with the freshly retrained model.

## 6. Unsure / not stated
 - epsilon value in Eq 2/3 and whether the n/(d eps^2) factor is used: not stated; code omits it (uses sigma^2 = 0.01 noise).
 - Paper says proxy dims 256; shipped KITTI yaml uses LATENT_DIM 512 (and 'rp' sketch of that size). Paper says "10/20 proxy epochs"; code uses 10 epochs with lr 2e-2 (not stated in paper).
 - Paper says entropy = "mean entropy of classification logits"; code uses class-histogram entropy of predicted boxes: mismatch; my binary-entropy adaptation is a guess.
 - Code bug-like detail: ForwardBackward/Iterative get_next_idx masks selected indices on a clone but argmaxes the unmasked scores in the base class; MaxDet overrides it correctly (selected set to -inf). Only MaxDet is used by KECOR.
 - Scale mismatch: entropy (nats, ~0-1.1) vs sqrt-scale of NTK diag after rp sketch + posterior: relative weight depends on kernel normalisation; sigma_ent must be re-tuned for our feature scale (paper only shows insensitivity on KITTI).
 - Retraining protocol (from scratch vs warm start), seeds, and whether labeled embeddings come from train-mode (dropout/aug) vs eval-mode: code uses eval-mode embeddings and train-mode head targets; not discussed in paper.
 - Aggregating frame windows into one variant vector is our own choice; the paper has no multi-frame selection unit.
 - Benefit claims (44% fewer boxes, 26% less time vs CRB) are detection-specific; no evidence for video/risk tasks.

# CRB (Luo et al., ICLR 2023, arXiv 2301.09249v2) - implementation spec
Sources: paper (Sec 2.3, 3.1-3.3, App. B, D) and official code https://github.com/Luoyadan/CRB-active-3Ddet,
file `pcdet/query_strategies/crb_sampling.py` (class CRBSampling, method query), config
`tools/cfgs/active-kitti_models/pv_rcnn_active_crb.yaml`. Code line numbers below refer to that file.

## 1. Summary
CRB ("label Conciseness, feature Representativeness, geometric Balance") is a 3-stage hierarchical active
selector for LiDAR 3D detection, selecting whole point clouds (frames). Stage 1 (CLS) keeps the K1 unlabeled
frames whose predicted-box class distribution has the highest Shannon entropy; Stage 2 (RPS) computes a
per-frame gradient embedding (shared-FC-layer gradient of cls+reg loss against hypothetical labels) and picks
K2 prototypes among the K1 by clustering (K-means++ default); Stage 3 (GPDB) greedily picks Nr frames from
the K2 so that the KDE of per-box point density, per class, is closest (KL) to a uniform prior. It needs no
labels of unselected frames, only model predictions. Motivation: minimising a generalization upper bound
= aligning the selected-set distribution to the (unobserved) test distribution.

## 2. Exact algorithm
Notation: pool D_U (n frames), labeled D_L, Nr = frames chosen per round, C classes.
1. Pre-train detector on a random D_L (KITTI: m = Nr = 100 frames (~3% of 3712); Waymo 400), E epochs.
2. Inference pass over all D_U with MC-dropout ON (code: `enable_dropout`, all modules named Dropout* -> train()).
   Paper: M = 5 stochastic passes, dropout rate 0.3 (3 dropout layers of PV-RCNN). Per frame record: predicted
   labels y_hat_k, boxes, per-box point density phi(P, b_k), averaged hypothetical regression targets
   B_bar = (1/M) sum_i g(x; w_d, w_g) (Eq. 5), and the hypothetical classification target.
3. Stage 1 CLS (Eq. 2-4). Paper: p_{i,c} = exp(|y_hat=c|/N_B) / sum_c' exp(|y_hat=c'|/N_B);
   H_j = -sum_c p_{i,c} log p_{i,c}. Keep top-K1 frames by H_j (descending).
   Code (l.86-93): `value,counts = torch.unique(pred_labels, return_counts=True)`;
   `unique_proportions = torch.ones(num_class); unique_proportions[value-1] = counts.float();`
   `entropy = Categorical(probs = unique_proportions / sum(counts)).entropy()`; frames with zero predicted
   boxes get entropy 0. (Code differs from Eq. 4: no softmax, ones for absent classes, Categorical renormalises.)
   Selection (l.119-121): sort ascending, reverse, `[:int(K1 * SELECT_NUMS)]`. So in code K1,K2 are MULTIPLIERS of Nr.
4. Stage 2 RPS (Eq. 6-7). Model set to train mode, weights not updated. For each of the K1 frames, loss =
   cls_loss(rcnn_cls, hypothetical cls) + reg_loss(rcnn_reg, B_bar).mean(), backward; embedding =
   `self.model.roi_head.shared_fc_layer[4].weight.grad` (l.207), flattened. Paper: gradient of second conv layer
   of shared block (App. B.3), regression loss l_reg (Eq. 6); code uses cls+reg. Under a Gaussian assumption
   KL(P_G_S2 || P_G_T) is minimised by "K2-medoids" over the K1 gradient embeddings.
   Code (l.225-226, default 'kmeans++'): `_, selected_fc_idx = kmeans_plusplus(emb, n_clusters=int(SELECT_NUMS*K2), random_state=0)`
   i.e. the K2 frames are the k-means++ SEEDING points (not converged K-means/medoids). Alternatives in code:
   kmeans (centers mapped to nearest sample via vq), birch, gmm (diag; means via vq).
5. Stage 3 GPDB (Eq. 8-9, App. B.3). Per class c: pool all predicted-box densities of class c over ALL of D_U;
   uniform prior U(alpha_lo, alpha_hi) with alpha = 0.95 (code l.257-258: high = sorted[int(0.95*count)],
   low = sorted[-int(0.95*count)]; paper: "95% density interval"), evaluated on x_axis = linspace(-50, max+50, 400).
   Greedy: first frame = first of the K2 list (comment says "randomly", but it is `frame_id_list[0]`). Then for
   j = 2..Nr, for every remaining candidate i: for each class c, append candidate's class-c box densities to the
   already-selected class-c densities, fit `KernelDensity(kernel='gaussian', bandwidth=5)` (paper tests h in {3,5,7,9};
   Eq. 8), d_c = `scipy.stats.entropy(uniform_pdf, exp(logprob))` = KL(uniform || KDE); candidate lacking class c:
   d_c = inf (score term set to 1). Normalise d_bar_c = (2/pi) arctan((pi/2) d_c) (App. B.3). Score =
   mean_c(1 - d_bar_c); pick argmax (l.317-322). Remove, repeat until Nr chosen.
   Paper wording: objective = min over subsets of sum_c d_bar_c.
6. Oracle labels the Nr frames; D_L <- D_L U D_S, D_U <- D_U \ D_S; retrain detector (E epochs; 30 KITTI, 40 Waymo).

Hyperparameters (paper): main comparison (Sec 3.2, App B.3): K1=300, K2=200 (KITTI),
2000/1200 (Waymo) with Nr=100/400 (so ratios 3 and 2 relative to Nr). Table 3 grid: (500,400),(500,300),(400,300),(300,200);
best average (500,300). Released config: K1=5, K2=3 (multipliers), BANDWIDTH 5, CLUSTERING kmeans++, SELECT_NUMS 100,
PRE_TRAIN_SAMPLE_NUMS 100, PRE_TRAIN_EPOCH_NUMS 40, TOTAL_BUDGET_NUMS 600. Rounds R=6 KITTI, R=5 Waymo. Adam, lr 0.01,
one-cycle, batch 6, MC passes 5, dropout 0.3. Three seeds (different initial labeled sets).

## 3. Per-round flow
(a) train on current D_L; (b) MC-dropout inference on D_U -> labels, boxes, densities, hypothetical targets;
(c) CLS top-K1 by entropy; (d) gradient embeddings of the K1, cluster to K2; (e) greedy density-balanced Nr;
(f) label, merge, retrain from the previous state (code: model re-trained "until converge"/E epochs; whether from scratch
or warm-started is not stated in the paper text).

## 4. Inputs needed vs. available in our system
- Predicted labels per box, N_B: NOT available (no classes). Needed only by Stage 1 and per-class split in Stage 3.
- Predicted boxes + per-box density: boxes (2D) available from the data/tracking; point density N/A (no LiDAR).
- MC-dropout hypothetical regression labels: model is ViT+LoRA; LoRA dropout (if enabled) or no dropout in frozen ViT: unsure.
- Gradients of a shared layer: available (LoRA params / last token-projection layer) but costly; 768-d encoder feature
  available as a cheap surrogate. Per-object-per-horizon risk probs (sigmoid) available.
- Labels of unselected variants: NOT used by CRB (only predictions). Good, consistent with our rule.
- Seed labeled set D_L (stage 1 random 10%) and retraining between rounds: available.

## 5. 3D-specific parts and proposed adaptation
3D-specific: LiDAR point clouds; class labels y_hat (Car/Ped/Cyc) feeding entropy and per-class KDE; 7-DOF box regression
and RoI cls/reg losses; point density per box; selection unit = single frame.
Adaptation (variant = unit; Nr = 10% of ~4300 = ~430 variants per round):
- Stage 1 (label conciseness) without class labels: replace "class histogram of boxes" with a histogram over a
  label-free categorical of each predicted risk object, e.g. its predicted risk bin (quantise max-horizon risk prob into
  B bins) or its cluster id (k-means on box-pooled features). Per variant aggregate over all frames' objects;
  H_v = Shannon entropy of the bin histogram (use the paper's Eq.4 softmax form or the code's normalised counts - pick one
  and state it). Variants with no objects: H=0. Keep top K1 = 3*Nr (code ratio 5, paper 3).
- Stage 2: embedding = per-variant gradient wrt a shared layer (LoRA/last projection) of BCE(risk_prob, hypothetical label),
  hypothetical label = mean of M=5 MC-dropout (or LoRA-dropout/augmentation) risk probs, or the thresholded prediction;
  cheap fallback: mean-pooled 768-d token feature over the clip. Cluster with kmeans++ seeding to K2 = 2*Nr (paper 2, code 3)
  and take seed samples.
- Stage 3: replace point density by a per-box scalar available at selection time without labels, e.g. box area / box height
  (nearness proxy) or predicted risk probability; single class (no per-class sum); KDE bandwidth 5 needs rescaling to the
  chosen scalar's units (not stated for other units); uniform prior on the pool's 95% interval; greedy to Nr.
- Alternative: if Stage 1 uses risk bins as "labels", Stage 3 may keep per-bin KDE like per-class.

## 6. Unsure / not stated
- Whether retraining each round restarts from scratch or warm-starts: not stated in text (code TRAIN_RESUME: True in config).
- Paper Eq. 4 (softmax of proportions) vs code (renormalised counts, ones for missing classes): inconsistent; code is
  the reference implementation. Softmax entropy saturates near log C for imbalanced counts - may weaken Stage 1.
- Stage 2 is described as K2-medoids but code default is k-means++ seeding only; paper Fig. 4 says K-means slightly more
  stable, differences ~1.5%.
- Code Stage-3 first pick is just the first prototype, not random (comment contradicts code).
- Code uses cls+reg gradient from `shared_fc_layer[4]`; paper says conv layer, regression loss only.
- Code line 256-258 indexes sorted_density by label position (assumes all classes present); `uniform.pdf` low/high are
  computed from raw sorted index which for `-int(alpha*count)` is not the 5th percentile (it is the (1-alpha) tail only
  approximately); preserve as-is or fix - not stated.
- No official number for 10%/20%/30% budgets or video clips; all hyperparameter transfer (K1, K2, h) to our setting is untested.
- Unlabeled-pool evaluation cost: gradient pass over K1 only (not all n) is the main saving; with variants of 50-250 frames
  gradient aggregation over frames (mean) is our choice, not the paper's.

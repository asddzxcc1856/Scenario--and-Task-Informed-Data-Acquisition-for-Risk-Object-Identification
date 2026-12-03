# UMD spec: Uncertainty Meets Diversity (Wang et al., CVPR 2025)
Sources: paper PDF in Brake/z_Reference/ (Wang_Uncertainty_Meets_Diversity_..._CVPR_2025_paper.pdf); code github.com/JoeWang-0519/CVPR25_UMD,
file `pcdet/query_strategies/ours_two_stages.py` (class ProposedSampling.query), cfg `tools/cfgs/scannet_models/CAGroup3D_active.yaml`.
The supplementary (Algo. 1, derivation of Eq. 9, N(.,.) details) is NOT in the main PDF; treat as "not stated".

## 1. Summary
Active learning for indoor 3D detection (CAGroup3D, SUN RGB-D / ScanNetV2). Each round: (a) rank unlabeled scenes by a unified epistemic
uncertainty = (IoU-weighted entropy of detected objects) x (predicted number of undetected objects), keep the top delta*B_r as a candidate
pool; (b) build a class-aware adaptive prototype (CAP) bank from object embeddings, describe each scene by a histogram of prototype
assignments, k-means the candidate pool into S clusters on those histograms, and greedily pick B_r scenes that maximize prototype coverage.

## 2. Exact algorithm (paper / code; B_r = SELECT_NUMS)
1. Run current model on each unlabeled scene; keep proposals with score > CONF_THRESHOLD (code 0.1; paper: not stated).
2. Entropy per proposal: E(p_j) = -sum_c p_jc log p_jc (Eq.1). Code: softmax over `pred_semantic_scores_shrink`, then entropy.
3. Localization weight: weak-augment the input, re-predict from the ORIGINAL RoIs, IoU_j = IoU3D(perturbed box_j, original box_j).
   Paper: weak aug = random rotation + scaling. CODE DIFFERS: augment_del = keep random 70% of points (PRESERVE_RATE 0.7), no rotation/scale.
4. U_det(P_i) = sum_j IoU_j E(p_j) / sum_j IoU_j (Eq.2). Code: weights = IoU^IOU_POWER (1.0) normalised to sum 1; same thing.
   Scenes with 0 detections: entropy := 0 (code `new_zeros(1)`) -> lowest uncertainty.
5. Undetected-count net Theta_undet: input [g_i ; u_i], g = global avg-pool of encoder feature map, u = avg-pool of feature map with detected-box
   regions masked out; 3-layer MLP; loss L = sum_i (Theta([g;u]) - N(B_i, B*_i))^2 over labeled set (Eq.3); random box masking during training.
   Code (class FNRegressor, fn_regressor.py, not read): input = [mean sparse-voxel feature over whole scene ; mean of mean-in-box features];
   NO masked-region feature (differs from paper). Target N = # GT boxes with no same-class prediction at IoU>0.3 (`get_fn_number`).
   Trained fresh each round: 80 epochs, Adam lr 0.1, wd 1e-3, MultiStep [40,60] gamma 0.2, MSE, batch 12, on the labeled set only
   (using the CURRENT model's predictions on labeled scenes). Output clipped at 1.0 (`normalize_fn_number`, upper_bound=1).
6. Normalisation (Eq.4): U~ = max(0, (U - mean)/(k*std) + 0.5), k=3 optimal (ablation k in 1..5), unified score U = U~_det * U~_undet (paper).
   CODE DIFFERS: computes dic_reweight_avg_entropy_normalized (divides by VARIANCE*scale, scale=3) but does NOT use it; final score is
   `(1 + fn_pred_clipped) * reweighted_entropy` (un-normalised entropy, additive-1 on count). Score = ranking key only.
7. Candidate pool: top K = delta*B_r by score, delta = 6 (paper and code agree; ablation 3/4/6/8/12).
8. CAP bank (Eqs.5-7), class-wise, adaptive #prototypes: init one prototype per class (paper: from GT objects in labeled set; CODE: mean of
   predicted-object embeddings on labeled scenes, random 128-d vector if class absent). For each unlabeled-scene proposal embedding o_j of
   predicted class c: cosine sim to prototypes of c; if max sim < tau_sim open a new prototype (paper tau=0.3; code SIM_THRESHOLD 0.2), else
   assign to argmax. Paper update: mu_kc = IoU-weighted mean of assigned o_j (Eq.7). Code update: running average
   mu <- n/(n+1) mu + 1/(n+1) o_j with n = current #prototypes of the class (NOT IoU-weighted); cap MAX_PROTOTYPE = 10 per class (cap not in paper).
   Final assignment in code: per class, k_means(all embeddings of that class, n_clusters = #prototypes, init = prototypes, random_state 519).
9. Scene histogram h(P_i) = concatenation over classes of length-10 count vectors of prototype assignments (Eq.8 constraint).
10. Diversity objective (Eq.8): max E(h(D_r)) + beta*||h(D_r)||_1, beta=0.01 (E=entropy of normalised histogram, not stated explicitly).
    Decomposition (Eq.9-10): k-means++ the candidates into S clusters, solve each cluster separately with weight beta*N_total/N_s on the L1 term.
    Code: S = NUM_CLUSTER = 5. Clustering feature = per-scene histogram of predicted CLASS counts (`category2count`, length num_class),
    NOT prototype histograms (differs from paper's wording). k_means(random_state=519). Quota per cluster: divide_numbers(B_r, 5) (near-equal, NOT
    proportional to N_s).
11. Per-cluster greedy (`non_overlap_max_unique_prototype_number_selection`): repeat quota times: acc = accumulated prototype counts;
    mask = {acc==0} U {lowest 25% of acc (topk largest=False, size len//4)}; pick the scene with max count_nonzero(its histogram[mask]);
    acc += its histogram. If cluster has < quota scenes, take all and fill the rest with random leftover candidates (from other clusters).
    The paper does not describe this greedy; it only states "efficient solution".
12. Return selected_frames; oracle labels them; D_L <- D_L U D_r.

## 3. Per-round flow
- Initial set: 2% random of training scenes (paper; code PRE_TRAIN_SAMPLE_NUMS=30 of ScanNet 1201). Round budget 2% each up to 10%
  (code SELECT_NUMS=30, TOTAL_BUDGET_NUMS=120, i.e. 4 rounds). Pretrain 120 ep (ScanNet) / 48 ep (SUN RGB-D); train_resume True in cfg.
- Per round: retrain/continue detector on D_L (AdamW lr 1e-3, wd 1e-4, grad-clip, LR decay x0.1 at [80,110] ScanNet, [32,44] SUN RGB-D; 3090Ti)
  -> in query(): infer labeled set (features, FN targets) -> train FNRegressor -> infer unlabeled set (entropy, IoU, FN pred, embeddings) ->
  steps 6-11 -> label selection -> next round. Whether the detector is retrained from scratch or fine-tuned each round: not stated in paper.

## 4. Inputs from our system
| UMD needs | Available? |
|---|---|
| Per-object class probabilities for entropy | NO classes; we have per-object per-horizon risk prob (sigmoid). Binary/Bernoulli entropy per (object,horizon) is computable. |
| Localization IoU under weak augmentation | Partly: no boxes regressed (GT boxes are inputs per memory). Use consistency of risk probs under weak aug of frames instead (see 5). |
| Undetected-object count net + GT FN count | NOT directly: no detection stage; N(.,.) needs labels, only labeled variants available (OK, labeled set only). |
| Per-object embeddings for CAP bank | Only per-frame-window 768-d token feature; per-object embedding needs pooling tokens inside object box (boxes are given as inputs). Object class: from scenario metadata, not stated how available. |
| Class-count histogram for clustering | Available if object-type metadata exists; else use prototype histogram. |
| Labels of unselected variants | Never used by selection: only labeled variants for Theta_undet training. Satisfied. |

## 5. 3D-specific parts and proposed adaptation (our setting; our system unchanged)
- Unit: variant = scene P_i. For each variant aggregate over windows (3-frame) and objects.
- Entropy: per (object, horizon) p in sigmoid, H=-p log p-(1-p)log(1-p); average over horizons then objects (IoU-weighted if available).
  Bernoulli entropy ignores that most objects are non-risk; consider max over objects instead (open choice, see 6).
- IoU weight -> consistency weight: w_j = 1 - mean_h |p_j,h(x) - p_j,h(aug x)| under weak photometric/crop aug (rotation/scale are not meaningful for 3 frames);
  keep paper form U_det = sum w_j H_j / sum w_j.
- Undetected count -> "missed risk" count: Theta_undet = 3-layer MLP on [mean 768-d token over variant ; mean over object-masked tokens],
  regress #(GT risk objects with max predicted risk < 0.3 or similar) on the labeled set only; clip at 1 as code does. Needs a defined FN rule: not stated for us.
- Score: copy the code form (1 + clipped Theta) * U_det (or paper's Eq.4 product with k=3); keep top delta*B_r, delta=6 (i.e. 60% of pool at 10% budget;
  at 20%/30% cumulative that is 6x B_r = 6x430 = 2580 of ~3870 unlabeled candidates; fine).
- CAP bank: class-wise -> use object-type (or risk-vs-non-risk) groups; embeddings = tube-pooled token feature; tau_sim 0.3 (paper), cap 10 per group.
- Diversity: k-means into S=5 clusters on prototype/class histograms, equal quota, greedy prototype-coverage; random fill if cluster too small.
- Everything per round: B_r = 10% of variants (~430), two rounds after 10% random start, retrain between rounds.

## 6. Unsure / not stated
- Exact Eq.10 constants, whether E in Eq.8 is entropy of normalised histogram, Algo.1 and derivation of N(.,.): in supplementary, not read.
- Paper vs code mismatches listed above (aug type, FN net input, normalisation unused, tau 0.3 vs 0.2, update rule, clustering feature, greedy); I did not
  read fn_regressor.py, strategy.py, train_active.py in detail; which choice to follow is open (code is what produced results presumably, not verified).
- Whether the detector is re-initialised each round; epochs for later rounds; seeds/number of runs: not stated.
- Code passes `1 + fn_pred` multiplicatively; paper's product of two normalised scores. Reported ablation gains (Tab.3) are on SUN RGB-D only up to ~1.1/0.7 mAP@.25.
- Entropy aggregation for rare-positive risk data (mean vs max over objects) and per-horizon weighting: our design, not from the paper.
- Scenes with zero detections get entropy 0 and cannot enter the candidate pool; for us the analogue (no risk objects) is similarly deprioritised: a design risk.

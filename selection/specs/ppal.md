# PPAL (Plug and Play Active Learning for Object Detection, CVPR 2024) - implementation spec
Sources: paper PDF z_Reference/Yang_Plug_and_Play_Active_Learning_for_Object_Detection_CVPR_2024_paper.pdf; code github.com/ChenhongyiYang/PPAL (main).
Code files: mmdet/ppal/sampler/{difficulty_calibrated_uncertainty_sampler,diversity_sampler,al_sampler_base}.py, mmdet/ppal/models/utils.py, mmdet/ppal/models/retinanet_al/*.py, tools/run_al_voc.py, al_configs/voc/ppal_retinanet_voc.py.

## 1. Summary
Two-stage, detector-agnostic batch AL. Stage A (DCUS): score every unlabelled image by the sum of classification entropies of its detected boxes, each box re-weighted by a per-category difficulty coefficient that is tracked during training on the labelled set; keep the delta*b most uncertain images as a candidate pool H. Stage B: from H pick b images by k-Center-Greedy seeding followed by 100 iterations of k-medoids, using a pairwise image distance (CCMS) built from matched same-category object features. The paper's diversity step is NOT per-category k-means over image features; it is one k-medoids over images with an object-matching similarity (the category enters only inside the similarity).

## 2. Exact algorithm
Notation: b = budget per round, delta = budget-expanding ratio, C = #classes.
A. Training-time class difficulty (paper Eq.1-3; code retinanet_quality_head.py lines 105-115, 190-215)
 1. For each positive predicted box: q = 1 - P(b|b_hat)^xi * IoU(b,b_hat)^(1-xi), xi = 0.6 (paper "following [9]"; code arg quality_xi=0.6). NOTE code stores quality = p^xi * iou^(1-xi) (no "1-"), and flips it later (step 3); equivalent. p = sigmoid score of the GT class.
 2. Per training batch, per class i: d_i <- m_i*d_i + (1-m_i)*mean(q over N_i objects); m_i <- m0 if N_i>0 else m0*m_i; d_i init 1 (paper). Code buffer class_quality init zeros (code init 0 vs paper init 1: disagree; effect only early in training). m0 = 0.99 (paper "base EMA momentum").
 3. After training: w_i = 1 + alpha*beta*log(1+gamma*d_i), gamma = e^(1/alpha) - 1; alpha=0.3, beta=0.2 (paper). Code _get_classwise_weight: reverse_q = 1 - class_quality; w = 1 + alpha*log((e^(1/alpha)-1)*reverse_q + 1)*class_weight_ub (ub=0.2=beta). Same formula. Weights read from checkpoint buffer bbox_head.class_quality of latest.pth.
B. Uncertainty (paper Eq.5; code DCUSSampler.al_acquisition)
 4. Run detector on unlabelled set. Per detected box: drop if score < 0.05 (score_thr) or if box invalid (is_box_valid: sqrt(w*h)<=16 px or aspect ratio >=5; al_sampler_base.py lines 66-67, 95-105; the paper does not mention this filter -> code-only).
 5. Box entropy: paper sum_j -p_ij log p_ij with C'=2 for one-stage detectors (C+1 for two-stage). Code (retinanet_uncertainty_head.py l.211): binary entropy of the sigmoid score of the predicted class, eps 1e-10.
 6. U(I) = sum over kept boxes of w_class(box) * entropy; images with no kept boxes get 0 (init [0.]). SUM, not mean/max (paper Sec 4.2: sum beats avg/max).
 7. Sort desc, take top n = delta*b -> candidate pool. Code VOC: budget=414, delta=4, pool = budget*4 + gpus - (budget*4 % gpus) (rounded to multiple of 8 GPUs). Paper: delta=4 stated in the hyper-parameter sentence; COCO delta not stated; Table 2 ablates delta (not retrieved in detail).
C. Diversity (paper Eq.6-8; code models/utils.py get_img_score_distance_matrix_slow; diversity_sampler.py)
 8. Detector run on pool images only (run_al_voc.py passes uncertainty_new_labeled.json): up to max_det=100 boxes/image, each with label, score, and a feat_dim=256 feature bilinearly sampled (grid_sample, get_inter_feats) from FPN level maps at the box location. Paper: "f = object's visual features extracted from feature maps" (sampling method not stated in paper).
 9. Object-to-image similarity (paper): s(o_a,i,O_b) = max_{j: c_b,j=c_a,i} cos(f_a,i,f_b,j) + 1, 0 if no same-class object in b. S'(Oa,Ob)=sum_i t_a,i*s(o_a,i,Ob)/sum_i t_a,i; S=0.5(S'(a,b)+S'(b,a)); t = detection score.
    Code uses the equivalent DISTANCE d = 2 - s: cos-distance 1-cos; label mismatch -> 2; boxes with score<=0.05 masked (INF then zeroed); weighted by scores, normalised by sum of scores (+1e-5); symmetrised by 0.5(D+D^T). Code normaliser = sum_i t_i*max_j(valid) (slightly different from paper's sum t_i when an object has no valid partner; minor mismatch).
 10. k-Center-Greedy (Eq.8, code k_centroid_greedy): first centre random (np.random.randint, unseeded), then repeatedly add argmax of min-distance to chosen centres. K=b.
 11. k-medoids refinement ("kmeans++ with greedy init", paper l.327-335; code kmeans): 100 iterations (paper "100 iterations"): assign each image to nearest centre; new centre of a cluster = member minimising summed distance to the other members. No convergence test; asserts no empty cluster. Return final centres = the b queried images; remaining pool images go back to the unlabelled set (pool is NOT retained).
 Hyper-params summary: xi 0.6, m0 0.99, alpha 0.3, beta 0.2, delta 4, score_thr 0.05, max_det 100, feat_dim 256, 100 k-medoid iters.

## 3. Per-round flow (tools/run_al_voc.py run())
 - Round 1: initial labelled set (VOC 5% = 827 imgs; COCO 2%; 3 different random initial sets, results averaged); train detector 26 epochs, lr x0.1 at epoch 20, R50, 8 GPUs, from scratch each round (round>1: train_command on new_labeled.json; warm-start not stated -> not stated).
 - Evaluate on val/test. Infer on unlabelled -> DCUS candidate pool (delta*b) -> infer on pool for features -> distance matrix -> k-medoids -> b images "annotated" (oracle JSON). Labelled += b. Repeat. VOC config: round_num=7, budget=414 (2.5%) => 5% -> 20%. Ablation setup in paper: 5% init, 6 rounds of 2.5%.
 - Stage A uses labels only of the labelled set (training); the unlabelled set is touched only through model outputs. (The oracle JSON is only read to create the new labelled json; selection itself uses no unlabelled GT.)

## 4. Inputs needed vs available in our system
 - Detections per unit: boxes + class + score. Ours: per-object per-horizon sigmoid risk; no class, no box score -> need a proxy (see 5). AVAILABLE: risk probs, 768-d window token features.
 - Class-wise difficulty d_i from training batches: needs per-batch GT -> available for the LABELLED set only (allowed). Needs class index -> we lack classes (proxy only).
 - Per-object feature vectors f: NOT stated as exposed by our model (only a 768-d per-window encoder token feature) -> use window features.
 - Pool/unlabelled ids, budget b = 10% of ~4,300 = ~430 variants/round, delta: choose (not from paper).
 - Distance matrix over pool: delta*b = ~1,720 clips -> 1.7k^2 clip pairs; fine.
 - Retrain between rounds, last-checkpoint evaluation: ours already.

## 5. Detection-specific parts and proposed adaptation (no classes at selection time)
 Detection-specific: class labels (category conditioning in similarity, class weights w_c), box score t, NMS/score_thr/box-size filter, anchor-based RetinaNet sigmoid head (C'=2), FPN feature sampling at boxes. Two-stage RCNN uses C+1-way softmax; DETR not covered by paper/code (not stated). Paper also says entropy of classification only; localisation enters solely through training difficulty (Eq.1).
 Proposed adaptation (our proposal, not from the paper):
 a) Unit = clip. Per window and per object, p_h = sigmoid risk at h=1..8. Object entropy e = mean_h H(p_h) with H binary entropy (matches code's 2-way sigmoid entropy). Object score t = max_h p_h; keep objects with t>=thr (analogue of 0.05; tune - unknown). Clip uncertainty U = sum over windows of sum over kept objects of w*e, then divide by #windows (variants are 50-250 frames; raw sum would favour long clips; the paper has fixed-size images so this is an unresolved choice).
 b) Class weight w: default w=1 (class-free; drops the difficulty re-weighting). Optional proxy "category" = horizon index h or risk-level bin; difficulty d_h from labelled-set training with q = 1 - p^xi * IoU^(1-xi), replacing IoU by 1 - |p - y| or similar (no box IoU in our setting; free choice, not paper). Report both w=1 and proxy-class variants.
 c) Diversity: take top delta*b clips by U (delta=4 like the VOC config), then CCMS with same-class condition dropped (code supports same_label=False in get_img_score_distance_matrix_slow): "objects" = windows (subsample to <= ~16-32/clip, uniform in time), f = 768-d window feature, t = clip-window max risk prob, distance = 2 - (max cos + 1) = 1 - max cos, symmetrised; fallback if feature per object is unavailable. Then k-Center-Greedy + 100 k-medoid iterations for b clips. Seed the random first centre.
 d) Round 2 repeats using the model retrained on stage1 + round-1 picks; selection excludes already labelled variants.

## 6. Unsure / not stated
 - Paper's exact delta for COCO and Table-2 numbers; whether sampling features come from specific FPN levels (code: all levels via get_inter_feats).
 - Whether the code's pool-restricted diversity step uses uncertainty_new_labeled.json only (yes, per run_al_voc.py) - paper says "candidate pool H" consistent.
 - Code/paper mismatches noted: d init (1 vs 0), box validity filter (code only), similarity-normaliser, label-mismatch convention (s=0 vs dist=2, equivalent).
 - Code comment "Potential BUG": fails if no box above score_thr in both images (all-zero normaliser); our clips with no kept objects need a guard (use U=0 and distance 2).
 - Whether warm-start vs retrain-from-scratch each round: not stated in the paper text I read; code trains via train_command per round (initialisation not verified).
 - Random tie/seed: first k-center is np.random without a seed -> results vary; we must fix a seed.
 - Our proxy for class and per-object features is a design choice with no paper support; expect PPAL-on-our-system to be a "PPAL-style" method, not a faithful replication.
 - Unverified: details of uncertainty of two-stage/DETR heads (not in repo; repo implements RetinaNet only: retinanet_al/).

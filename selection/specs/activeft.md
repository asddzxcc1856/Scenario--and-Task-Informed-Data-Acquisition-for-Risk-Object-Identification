# Spec: "ActiveFT ICLR 2025" = SIFT (activeft library)

**Label check.** The PDF (arXiv 2410.08020v3) is "Efficiently Learning at Test-Time: Active Fine-Tuning of LLMs",
Hübotter, Bongni, Hakimi, Krause (ETH Zurich), ICLR 2025. The method is named **SIFT**; "activeft" is the name of its
code library. It is NOT the unrelated ActiveFT (Xie et al., ICCV 2023, "Active Finetuning ... Pretraining-Finetuning Paradigm").
Code: https://github.com/jonhue/activeft (files activeft/sift.py, acquisition_functions/vtl.py, lazy_vtl.py,
undirected_vtl.py). The paper's theory extends "Transductive Active Learning" (Hübotter et al., NeurIPS 2024).

## 1. Summary
SIFT picks fine-tuning data from a large pool D for one query ("prompt") x*. It uses a frozen embedding phi (unit-norm)
as a linear surrogate model and greedily selects the point that most reduces the posterior variance of the surrogate's
prediction at x*, given the points already selected. This yields relevant AND non-redundant data (lambda' trades off
relevance vs diversity). It needs only embeddings, no labels. It improves on nearest-neighbour (NN) retrieval,
which repeatedly picks near-duplicates. The paper's setting is test-time LM fine-tuning on the Pile (N=50 sequences,
one gradient step each); it is not an active-learning-rounds paper.

## 2. Exact algorithm
Notation: phi(x) in R^d, ||phi||=1 (paper normalises embeddings to unit length); kernel k(x,x')=phi(x)^T phi(x').
1. Surrogate (Assump. 3.1): f*(x)=W* phi(x), softmax output; regularised NLL
   L_lambda(W;D_n)=L(W;D_n)+(lambda/2)||W-W_pre||_F^2 (Eq. 1). This is only for the theory/confidence sets; selection never trains it.
2. Uncertainty (Eq. 2): sigma_X^2(x) = k(x,x) - k_X(x)^T (K_X + lambda' I)^-1 k_X(x), with lambda' = lambda*kappa.
3. Selection rule (SIFT(lambda')): x_{n+1} = argmin_{x in D} sigma^2_{X_n U {x}}(x*)
   = argmax_x k_{X_n U {x}}(x*)^T (K_{X_n U {x}} + lambda' I)^-1 k_{X_n U {x}}(x*).
4. Practical greedy form (Algorithm 1, App. H.1): keep conditional kernel k_n(x,x') = k_{n-1}(x,x') - k_{n-1}(x,x_n)k_{n-1}(x_n,x')/(k_{n-1}(x_n,x_n)+lambda')  (Eq. 9, k_0=phi^T phi).
   For n=1..N: x_n = argmax_{x in D} k_{n-1}(x*,x)^2 / (k_{n-1}(x,x)+lambda'); then update k_n on all pairs.
   (n=1 gives squared cosine similarity / (1+lambda'), i.e. NN up to the |cos| convention.)
5. Repo code (vtl.py, quoted): `posterior_variances = cov[i,i] - cov[i,j]**2 / (cov[j,j] + noise_var)`;
   `total_posterior_variances = torch.sum(posterior_variances, dim=1)`; `return -total_posterior_variances`
   with i over target indices, j over candidate indices, noise_var = noise_std**2 = lambda_ (default 0.01).
   This is VTL = argmin trace(Var[f(A)|D_i,y(x)]): sums over ALL targets A, i.e. the multi-target generalisation.
   Faiss pre-selection (sift.py): index.search_and_reconstruct(mean of query embeddings, K), plus the opposite query -q
   (also_query_opposite=True, so high ABSOLUTE inner product); then VTL via ActiveDataLoader(batch_size=N).
6. SIFT-FAST (Alg. 2-4): lazy-greedy with a max-heap, valid under submodularity (Assump. C.1); same output, only a speed-up.
7. Adaptive SIFT (Sec. 6): stop before iteration n if sigma_n(x*) > 1/(alpha*n). Repo: uncertainty=sqrt(-values); drop where > 1/(alpha*iteration).
8. Hyperparameters (stated): lambda'=0.01 main experiments (tested 1e-12..1e4; robust, Fig.5/Table 11; smaller = more diverse,
   larger -> NN); unit-length embeddings; pre-select K=200 via NN, then N=50 (K=50 already beats NN; plateau ~K=1000); Roberta-large
   embedder 355M, d=1024; GPT-2 lr 5e-5, Adam eps 1e-8, one gradient step per selected sequence in selection order; Phi-3/Llama-3.2 use LoRA r=64,
   scale 16, no dropout, lr 5e-4 / 1e-4. alpha not stated numerically in the text read (not found).

## 3. One-shot or iterative?
Sequential greedy in selection, but ONE-SHOT with respect to labels/model: all N points are chosen from fixed embeddings
before any fine-tuning. Conditioning is only on previously selected points' embeddings (no labels, no model feedback).
No retraining-between-rounds loop exists in the paper. Selection is per-query (transductive, non-amortised).

## 4. Inputs needed vs available
- Pool embeddings phi(x) per selectable unit, unit-normalised: AVAILABLE (768-d V-JEPA 2.1 encoder token feature; we pool per clip).
- Target/query embedding(s) x*: paper = the test prompt. Ours: no test prompt; must be defined (see 5). Available if target = unlabeled clips.
- Already-selected set X_0 (stage-1 random 10%): AVAILABLE (embeddings only needed, labels not).
- Budget N and lambda': given/choose. Labels of unselected variants: NOT needed (good, matches our rule).
- Model predictions (risk probabilities) / gradients: not used by SIFT. NOT needed.

## 5. Task-specific parts and proposed adaptation
- Unit: one scenario variant = one clip. phi(clip) = mean over frame windows of the 768-d encoder token feature (token-mean then
  window-mean), L2-normalised. Source of the embedding: the paper uses an external frozen embedder; we propose the CURRENT-round
  model's encoder (paper itself says LLM-own embeddings "could further improve", not tested). Alternative: the frozen pretrained V-JEPA
  encoder (stable across rounds). Pick one and keep it fixed per experiment arm.
- Target set A: the paper has a single prompt. Options (our assumption): (a) Undirected VTL, A = whole unlabeled pool
  (repo has undirected_vtl.py; paper notes this reduces to inductive active learning); (b) A = held-out/target-condition clips if we
  have unlabeled target clips. Default proposal: (a), since there is no test query. Score = -sum_{a in A} posterior variance, same formula as vtl.py.
- Conditioning on stage-1 data: initialise the conditional kernel by conditioning on X_0 (apply Eq. 9 once per x in X_0), then greedy-select
  the next 10% (~430 clips) from the remaining pool; for round 2 condition on X_0 U X_1. Selection stays label-free.
- Greedy cost with ~4,300 clips: full 4300x4300 kernel fits in GPU memory, so Algorithm 1 exact is trivial; no Faiss pre-selection needed.
- lambda': use 0.01 as in paper as default; since unit-norm 768-d, consider a small sweep {1e-2,1e-1,1} (paper says robust, not tuned by us).
- "Select each point at most once": in the paper repeated selection is allowed (K=50 comment); for us force without replacement (mask selected).
- Adaptive stopping: not used (budget is fixed).
- No retraining inside the method: the between-round retraining is our protocol; SIFT's selection is unaffected except if embeddings change.

## 6. Unsure / not stated
- Paper applies SIFT to a single prompt with ONE embedding; the multi-target (sum over A) version is in the repo and NeurIPS'24 paper, not the ICLR text;
  behaviour with A = whole pool (thousands of targets) is not evaluated in this paper.
- "Not stated": any use in multi-round active learning, classification-style/video/regression-tube tasks, or per-clip pooled embeddings.
- Whether mean-pooled tokens preserve per-object risk information needed to separate scenarios: unknown; the surrogate sees only a clip-level vector.
- Role of kappa (lambda'=lambda*kappa) is theoretical; the code just uses noise_var=lambda_.
- Embedding source choice (current-round vs frozen) is our assumption; paper only used external Roberta embedder.
- Value of alpha for Adaptive SIFT: not stated in text read. Pre-selection also queries -q (absolute inner product): irrelevant when no Faiss step is used.

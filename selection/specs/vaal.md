# VAAL implementation spec (Sinha, Ebrahimi, Darrell, ICCV 2019, arXiv 1904.00370v3)
Sources: paper text (pdftotext of z_Reference/1904.00370v3.pdf) and official code
https://github.com/sinhasam/vaal (files solver.py, sampler.py, model.py, main.py, arguments.py; cloned HEAD 67263f3).

## 1. Summary
VAAL is a pool-based, task-agnostic, batch active-learning method. A beta-VAE is trained on ALL images (labeled and
unlabeled, "transductive") and a small MLP discriminator D in the VAE latent space is trained to say "labeled" (1) vs
"unlabeled" (0). The VAE is simultaneously trained adversarially to make D output "labeled" for everything, so the latent
space is shared. After training, D scores every unlabeled sample; the b samples with the LOWEST D(z) (most confidently
"unlabeled", i.e. least represented by the labeled set) are sent to the oracle. The task model T is trained separately and its
predictions/uncertainty/labels are never used for selection.

## 2. Exact algorithm
Notation: x_L labeled image, x_U unlabeled image, q_phi encoder, p_theta decoder, D discriminator, z ~ q_phi(z|x).
1. beta-VAE loss (Eq.1, paper writes it as a lower bound to maximize; implemented as a loss to minimize):
   L_VAE^trd = E[log p(x_L|z_L)] - beta*KL(q(z_L|x_L)||p(z)) + E[log p(x_U|z_U)] - beta*KL(q(z_U|x_U)||p(z)), p(z)=N(0,I).
   Reparameterization trick used.
2. Adversarial VAE loss (Eq.2): L_VAE^adv = -E[log D(q(z_L|x_L))] - E[log D(q(z_U|x_U))]  (VAE wants D -> 1 for both).
3. Total VAE loss (Eq.4): L_VAE = lambda1 * L_VAE^trd + lambda2 * L_VAE^adv.
4. Discriminator loss (Eq.3): L_D = -E[log D(q(z_L|x_L))] - E[log(1 - D(q(z_U|x_U)))]  (label 1 = labeled, 0 = unlabeled).
5. Task loss L_T: unweighted cross-entropy for classification/segmentation; T trained in the same loop but independent of VAE/D.
6. Training loop (Alg.1), per iteration: sample a labeled minibatch (x_L,y_L) and an unlabeled minibatch x_U;
   compute L_VAE^trd and L_VAE^adv; update VAE (lr alpha1); compute L_D; update D (lr alpha2); update T (lr alpha3).
7. Selection (Alg.2): X_s = the b samples of X_U with the smallest D(z_U) ("min_b {theta_D(z_U)}"); "closer the probability is
   to zero, the more likely it comes from the unlabeled pool". Oracle labels X_s; X_L += X_s; X_U -= X_s.
Official code details (differ/extend the paper):
 - VAE step in code: loss = MSE(recon,x) [mean-reduced] + beta * KLD [-0.5*sum(1+logvar-mu^2-exp(logvar)), summed over batch
   AND latent dims, not averaged]; for labeled and unlabeled batches; + adversary_param * (BCE(D(mu_L),1) + BCE(D(mu_U),1)).
   NOTE: code fixes lambda1 = 1 (no multiplier) and lambda2 = args.adversary_param. D is fed the posterior MEAN mu, not a sample z.
 - D step: BCE(D(mu_L),1) + BCE(D(mu_U),0) with VAE under no_grad. D = MLP z->512->512->1 + Sigmoid (ReLU, kaiming init)
   (paper says "5-layer MLP"; code shows 3 linear layers).
 - Defaults: num_vae_steps=2, num_adv_steps=1 per task step; optimizers: Adam lr 5e-4 for VAE and D; task model SGD
   lr 0.01, momentum 0.9, wd 5e-4, lr /10 every iterations/4 (paper says Adam for all three: discrepancy).
 - Quoted selection function (sampler.py, AdversarySampler.sample):
     for images,_,indices in data:  _,_,mu,_ = vae(images); preds = discriminator(mu)   # no_grad, eval over ALL unlabeled
     all_preds = torch.stack(all_preds).view(-1);  all_preds *= -1
     _, querry_indices = torch.topk(all_preds, int(self.budget))      # = the budget smallest D(mu)
     querry_pool_indices = np.asarray(all_indices)[querry_indices]
   So score = D(mu(x)) in (0,1); pick lowest-b. No diversity term, no clustering, no randomness, no task-model input.

## 3. Per-round flow (paper Sec.4 + main.py)
 - Initial labeled set: 10% of the training set, uniform random (main.py random.sample). Budget b per round = 5% of train set;
   splits 10,15,...,40%. Unlabeled pool = rest of the training set. Oracle ideal unless stated.
 - Each round (main.py): RE-INITIALIZE task model, VAE and D from scratch (new VAE(latent_dim), Discriminator(latent_dim));
   train all three for train_epochs on current labeled set + the whole unlabeled pool (train_iterations =
   num_images*epochs/batch_size, with num_images = labeled-set size); evaluate T (best val checkpoint, checked every 1000 iters);
   then score all unlabeled with the trained VAE+D, take the lowest-b, add to labeled set. Repeat.
 - Paper hyperparameters (Table 3): latent d: CIFAR 32, Caltech 64, ImageNet 64, BDD/Cityscapes 128; lr alpha1/2/3 = 5e-4
   (CIFAR, Caltech), seg: 1e-3; lambda1=1; lambda2 = 1 (CIFAR), 10 (Caltech, ImageNet), 25 (BDD, Cityscapes); beta=1;
   batch 64 (cls) / 8 (seg); 100 epochs (text says 50 epochs for segmentation; table says 100: inconsistent). Grid-searched.
   VAE arch: Wasserstein-autoencoder style conv encoder/decoder on images. Results averaged over 5 runs (ImageNet 2).
 - Ablation (Fig.4): dropping the VAE, freezing it, or dropping D all hurt; a VAE-only variant using the 2-Wasserstein distance
   to the labeled-set centroid (Eq.5) beats random but loses to VAAL. Selecting is robust to budget 5% vs 10% and biased init.

## 4. Inputs needed vs available in our system
 Needed: (a) a feature/latent for every variant, labeled and unlabeled, to train the VAE+D (inputs are UNLABELED images only);
 (b) the labeled/unlabeled indicator (our current selected set); (c) budget b; (d) a way to retrain the task model per round.
 Available: 768-d V-JEPA 2.1 encoder token features per frame window (label-free), frames themselves, selected-set indices,
 budget 10%/20%/30% of ~4,300 variants, retrain between rounds. NOT needed: risk probabilities or any labels of unselected
 variants (VAAL never uses T's output) -> compliant with the "no labels of unselected variants" rule. Per-variant labels are
 used only for variants already selected (to train the model), as in the paper.

## 5. Task-specific parts and proposed adaptation
 - Representation: paper uses a pixel VAE on single images. Proposed: VAE over the frozen 768-d encoder feature
   (per-variant vector = mean-pool of per-window token features over the clip; optionally mean+std). Encoder MLP
   768->512->d(=64 suggested)->mu,logvar; decoder mirror; reconstruction loss MSE on the (standardized) feature.
   Rationale: no pixel VAE for 3x frame video clips; keeps selection label-free and cheap. This deviates from the paper.
 - Unit: one sample = one variant (all ~4,300 pool vectors, ~430 initially labeled). Minibatch sizes e.g. 64 labeled/64 unlabeled
   (labeled set is small: iterate with replacement as in read_data's infinite generator).
 - Loss/hyperparameters: keep Eq.1-4 with lambda1=1, beta=1, lambda2 in {1,10} (code default 1), num_vae_steps=2, num_adv_steps=1,
   Adam 5e-4, D = 512-512-1 MLP, KL summed over latent dims; train on features only (T not involved, so VAE+D training is
   decoupled from the V-JEPA LoRA retraining). Iterations count: not stated for this setting; propose ~100 epochs over the pool.
 - Selection: score s(v)=D(mu(v)) for each unselected variant; take the b variants with lowest s (b = 10% of pool per round).
   Round 1: labeled = the stage-1 random 10%; round 2: labeled = round-1 selection union; re-train VAE+D from scratch each round
   (paper/code behavior), then retrain the risk model on the enlarged set between rounds.
 - Frame-level / per-object features are not used; the clip-level pooling is our choice and the pooling operator is a free design
   decision.

## 6. Unsure / not stated
 - Paper's number of epochs for segmentation (50 in text vs 100 in Table 3); "5-layer MLP" vs 3 linear layers in code;
   task optimizer (Adam in text vs SGD in code); lambda1 not exposed in code (fixed 1).
 - Paper does not state a tie-break, a calibration step for D, or any minimum diversity inside the selected batch (all b lowest
   scores can be near-duplicates; the paper claims the VAE/D game avoids this but gives no guarantee).
 - Whether D should see mu or a sampled z: Eq.2/3 say z ~ q_phi; code uses mu. Spec follows code (deterministic).
 - Paper does not discuss video, multi-object outputs, or very small labeled sets (our ~430 labeled vs 4,300 pool, ratio 1:9 is
   the same as the paper's 10% start, so the class balance for D is similar).
 - Whether the feature-space VAE adaptation preserves the reported behavior is untested; the Fig.4 ablation (VAE on image space
   matters) suggests representation choice is important, so results are not guaranteed.
 - Hyperparameters for our setting (d, lambda2, epochs) are not stated; the paper grid-searched them per dataset (grid not given).

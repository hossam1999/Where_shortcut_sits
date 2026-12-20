# Methods (retrospective summary of registered methods)

## Shared representation (all T4 variants)
Frozen PanDerm-L, no fine-tuning. Per image: four 1,024-d blocks (layers 15, 18, 21 and the global representation), averaged over
the eight rotations/reflections, standardised on training rows, each block scaled to unit norm. Training views per original image:
clean (0), disc inside the lesion (in), disc outside (out); a view exists only for images whose lesion mask admits both placements
(≤ 2 % disc overlap outside, ≥ 95 % inside; 27-px black disc on 224 px). Infeasible images remain clean singletons.
Artifact erasure: LEACE fitted on within-class residuals of the training features against disc presence plus the eligible natural
flags (BCN: `mvig_in_roi`, `mvig_any`, `inkmark_in_roi`; a flag is eligible only with ≥ 3 training images with and without it in
every class), covariance shrinkage 0.1, applied unchanged at inference (no labels, no flags, no mask at inference).

## Binary T4 (paper, unchanged)
z = logit difference. Loss per original = mean CE over its views + λ·½[(z₀−z_in)² + (z₀−z_out)²]; ‖W‖²/(2CN); intercept free.
Grid C∈{0.3,1,3,10,30}, λ∈{0.01,0.1,1}, selected by mean validation AUROC over both disc positions.

## T4-9 (nine-class; T4B, T4LS)
Logits z = Wᵀx + b ∈ ℝ⁹. Objective (N × loss, L-BFGS, maxiter 500 then 2,000 on iteration limit):

    L = Σ_i (1/|V_i|) Σ_{v∈V_i} CE(z_{i,v}, y_i) + (λ/(K−1)) Σ_{i∈F} Σ_{v∈{in,out}} ‖P(z_{i,0} − z_{i,v})‖² + ‖W‖²/(2C),

P = I − 11ᵀ/K (centred logits; equals the sum over unordered class pairs of squared pairwise-margin changes divided by K).
Grid λ∈{0.01,0.1} × C∈{0.3,3,30}; selection by validation weighted F1; ties → smaller λ, then C; majority of fits must converge.

## T4-9b (class-balanced; T4B9)
T4-9 with per-original CE mass α_{y_i}, α_c ∝ (N/(K·N_c))^p, renormalised so Σ_i α_{y_i} = N; p∈{0, 0.5, 1} (p = 0 is T4-9);
18 settings per split; selection by max ½(validation wF1 + validation BACC); ties → smaller p, λ, C.

## Decision-rule pilot (validation only)
For the original probabilities p, with calibration-fold class shares π, predicted shares q, per-class F1 f, weighted F1 F,
r = 0.05, h_c = n_c/(n_c+16):
u_c = (1−r)·2π_c/(π_c+q_c)·(p_c − f_c/2) + r·p_c/(Kπ_c),  d_c = p_c + 0.5·h_c·(u_c + (1−r)F/2 − p_c), decision argmax d.
The first term of u is the exact marginal gain in weighted F1 from adding one prediction to class c; the second the gradient of
balanced accuracy. d = a_c p_c + b_c with a_c > 0, so within-class rankings (AUROC, AP) are unchanged. Three-fold lesion-grouped
cross-fitting inside each validation split. Two design properties were recorded before outputs: the "common" shift (1−r)F/2 is
multiplied by the class-specific 0.5·h_c, so it acts as a class-size-dependent offset (≈0.15 weight for the rarest classes vs ≈0.5
for nevus); and T4-9 / v7L hyperparameters were selected on the same validation folds while the PanDerm probe uses a fixed C.

## T4-LP (proposed, not run)
See [registrations/T4LP_METHOD_as_supplied.md](registrations/T4LP_METHOD_as_supplied.md): 128 training prototypes, each the mean
of 32 nearest clean training groups; split-half reliability-weighted local "presence" (u, r) and "location" (v, t) directions from
the matched disc views; D(x,c) = ‖x−c‖² − r[(x−c)·u]² − t[(x−c)·v]²; 128 RBF responses appended as a fifth unit-norm block;
same T4-9 objective with each split's sealed (C, λ). Controls: plain (r = t = 0) and presence (t = 0).

## Comparators
R0 = PanDerm's own `train_linear_probe` (their fixed settings) on PanDerm-L features; R7 = v7L (v7 features, within-class LEACE,
class-balanced logistic head, C chosen on validation by mean(wF1, BACC, AUROC)). Both from E1 (`scripts/replication/v7l_p1`).
CBDebug = our qualified reproduction of Enouen & Galhotra's released code (BioMedCLIP features, concept feedback).

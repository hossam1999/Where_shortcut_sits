# A75 — CPT (ICML 2024) re-implemented on the ISIC trap sets, then compared with T4 (CPT-20261222-v1)

Registered by the author on 2026-12-22 (UTC), before any CPT code, training or score of ours exists. Registration of record; not edited after the first
training run on real data. Later facts go to `STATUS.md` here.

## 0. The paper, and what was known when this was written
- Phan, Wilson, Lei, "Controllable Prompt Tuning For Balancing Group Distributional Robustness", ICML 2024, PMLR 235:40667–40687.
- **Target: ISIC AUROC 64.9 ± 1.2** (Table 3; ViT-B/16, 47k trainable parameters, three seeds). Its ERM row (36.4) and its other ISIC baselines are copied from
  DISC (ResNet-50), not run by the authors.
- **Why it was excluded before and is eligible now.** The 2024+ screen excluded it because its 1,826 / 154 / 618 split matched no public set. The authors' public
  loader has since been read: test and validation are the 80 % / 20 % division of **trap set 5's** test file (618 / 154), exactly our split 5. Its training file has 1,822 rows, not
  the printed 1,826; this 4-image difference is unexplained and recorded.
- **No reusable code.** The paper's repository holds only a README pointing to a second repository with no licence. That code was read by the author's assistant to learn unstated settings.
  **None of it is copied, and the machine does not download it.** This is our own implementation from the paper and from the description below.
- **T4's scores on these images are already known** (T4B-20261220-v1): 0.6840, 0.6916, 0.6765, 0.7082, 0.6912; mean 0.6903. The trap sets were used throughout development. All rows
  of this study are therefore marked "*". CPT's settings are fixed below without using any T4 or CPT test score of ours.

## 1. Questions
1. **Reproduction (split 5):** does our CPT reach the published number? Gate: |mean test AUROC over three seeds − 0.649| ≤ 0.05. The stricter 0.03 is also reported.
2. **Comparison (primary, one contrast):** T4 − CPT in mean test AUROC over **all five** trap sets, on identical images.

The paper uses only split 5, whose 618 test images include 126 melanomas. One split cannot separate two methods about 0.04 apart, so the primary contrast uses all five splits with
CPT's settings unchanged. The split-5 difference is descriptive.

## 2. Data
- Bissoto et al. trap sets, `alceubissoto/debiasing-skin` @ f93c865, `isic_annotated_{train,test}{1..5}.csv`; ISIC 2018 Task 1/2 images.
- Per split: train = the train file (1,822). `train_test_split(arange(772), test_size=0.8, random_state=0)` on the test file gives validation (154) and test (618). Assert that test IDs and
  labels equal `results/replication/cbdebug/cbdebug_scores.csv.gz`.
- Groups: K = 4 = label × `hair` (0 / 1). Training counts: benign without hair 412, benign with 1,045, malignant without 217, malignant with 148.

## 3. CPT as implemented
**Stated in the paper (followed):**
- ViT-B/16 frozen; learnable prompts of length L = 5 inserted between the class token and the patch tokens at the input of each of the 12 layers, replacing the
  previous layer's prompts; a new linear classifier on the final class token. Trainable parameters: 12·5·768 + 2·768 + 2 = 47,618 (asserted).
- Learning rate 0.003, weight decay 0.01, batch size 16, 100 epochs, control vector c = (1, 1, 1, 1), three seeds.
- Each step takes the gradient of each group's mean loss, solves a small linear programme for weights w on the simplex, and updates with the weighted gradient sum.

**Not stated in the paper; taken from reading the authors' code:**
- Weights ViT-B/16 ImageNet-21k (`vit_models/imagenet21k/ViT-B_16.npz`, 412,815,506 bytes, md5 base64 `2XFdO/OegHM3o8PhF3VnOA==`), no classification head.
- SGD, momentum 0.9, constant learning rate; gradient norm clipped at 1; dropout 0.1 on prompts only; the frozen backbone stays in evaluation mode.
- Prompts start uniform in ±sqrt(6 / (3·16·16 + 768)); classifier weights Kaiming normal (fan-out), equal constant biases.
- Training sampler: 1,822 draws per epoch with replacement, weight (N / n_group)^1.5.
- Training images: horizontal and vertical flips, RandomResizedCrop 224 with scale 0.75–1, rotation up to 45°, hue jitter 0.2. Evaluation: resize to 224 × 224. ImageNet mean and standard deviation.
- Checkpoint: highest **validation** AUROC, checked every 30 batches and at the end of each epoch; ties keep the earlier one.

**Choices of ours:**
- Their evaluation also applies a random hue jitter of 0.2. Ours does not: a random colour change at test time is not in the paper and is not repeatable. The score with that jitter
  (same checkpoint, fixed seed) is reported beside it.
- Their script uses 50 epochs, the paper says 100: we use 100. The best checkpoint within the first 50 is also saved and reported.
- Seeds 0, 1, 2. Images may be cached once with the shorter side reduced to 512 px (LANCZOS, only if larger).
- **The test set is never evaluated during training.** (Their script also logs a best-test checkpoint. We do not.)

**The weight step, two variants.** g_k and l_k are the gradient and mean loss of group k in the batch, G the matrix of inner products g_i·g_j.
The paper's printed equations and the authors' code differ, so both are implemented:
- **Variant P (paper, equations 4–7):** p = softmax(l); a_k = p_k·log p_k − p_k·Σ_j p_j·log p_j. Maximise wᵀGa over the simplex, subject to (Gw)_k ≥ 0 for the group with the
  largest loss and (Gw)_k ≥ (Ga)_k for the others. If ‖Σ a_k g_k‖ ≤ 1e-4, use w = 1/K. A group missing from the batch is left out of the programme and gets w = 0.
- **Variant C (code):** q = l / Σl; u = Σ_j q_j·log(K·q_j); a_k = log(K·q_k) − u. If u > 1e-4: maximise wᵀGa over the simplex, with (Gw)_k ≥ 0 for the group with the largest loss,
  (Gw)_k ≥ (Ga)_k for groups with (Ga)_k ≤ 0, and no constraint for the others; if no (Ga)_k is positive, all constraints are (Gw)_k ≥ 0. If u ≤ 1e-4: maximise Σ_k (Gw)_k with
  (Gw) ≥ 0 and wᵀGa ≥ min(0, max_k (Ga)_k). If a group is missing from the batch, w = 1/K.
- Both: if the programme has no solution, w = 1/K. Report how often this happened.

**Choosing the variant, without test data:** both are trained on split 5 with three seeds. The one with the higher mean validation AUROC is "CPT" from then on (a difference below 0.001 goes to P).
Only it is trained on splits 1–4. The choice and all checkpoints are frozen and pushed before any test image is scored. Both variants' split-5 test scores are reported.
No other setting is tried, whatever the result.

## 4. T4
- Preferred: the saved T4B predictions of the earlier machine, if the author supplies them. Check: per-split AUROC equal to the committed values to 1e-6.
- Otherwise T4 is refitted: P16 location pipeline, frozen settings (C = 0.3; λ = 1, 1, 1, 0.01, 0.01), the retrained lesion U-Net recorded in A74. The refit is used only if every split is within
  0.02 and the mean within 0.01 of the committed values in section 0. Otherwise the paired comparison is "unavailable" and only point estimates are compared. No setting of T4 may change.

## 5. Analysis
- CPT: AUROC per seed, averaged over seeds within a split, then over splits with equal weight. Predictions are never averaged. T4: one deterministic run per split.
- 10,000 paired bootstrap draws, seed 20261223; one weight per unique image ID, shared across splits, seeds and methods (as in T4B). Splits and seeds are fixed. At least 9,900 valid draws.
- **Wording fixed now:**

| Gate (split 5) | 95 % interval of T4 − CPT, five splits | What may be written |
|---|---|---|
| passed | entirely above 0 | "T4 exceeded our reproduction of CPT on identical images" |
| passed | includes 0 | "T4 and our reproduction of CPT were not separated"; the point difference is given |
| passed | entirely below 0 | "Our reproduction of CPT exceeded T4" |
| failed | any | "CPT was not reproduced"; the comparison is with our implementation only and supports no claim against the paper |

- Split 5, always descriptive: T4 0.691 against the published 0.649, unpaired.
- Also reported: per-split and per-seed AUROC, leave-one-split-out differences, both variants, the 50-epoch and hue-jitter scores, balanced accuracy, sensitivity and specificity at 0.5, training curves on validation
  data, no-solution counts, and runtime.
- **Always stated with the comparison:** T4 uses a dermatology foundation model (PanDerm-L), seven artifact labels and lesion masks in training. CPT uses a general ImageNet-21k ViT-B/16 and one
  artifact label. The comparison is between complete methods and does not show which part of T4 matters.

## 6. Rules
- Order: tests → split 5 training → variant choice → splits 1–4 training → freeze and push → score everything once → report.
- A crash may resume from a checkpoint. A finished run is never repeated. A diverged run is reported and counted, not replaced.
- Only aggregates are committed. Images, weights, checkpoints and per-image predictions stay private.

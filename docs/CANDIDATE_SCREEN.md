# Candidate screen (papers considered as further reproduction targets)

Screened from the released code at the commits below and the papers supplied by the author. Nothing here is registered.

## 2026-12-01

### LADDER — Ghosh et al., Findings of ACL 2025 (arXiv 2408.07832v13; github.com/batmanlab/Ladder @ db1cd9d)
- **Fit:** label-free (arm c is the information-matched comparison); NIH ChestX-ray14 pneumothorax with chest tubes as the
  shortcut, i.e. an artifact inside the lung ROI; official NIH split (large test set); outputs of every pipeline step and a
  seed-0 ResNet-50 released on Hugging Face, so the LLM step need not be re-run.
- **Target:** Table 8 / Table 2, NIH, ResNet-50 (IN1k): "WGA" 76.2 ± 0.0 (ERM 60.3, DFR 70.5, JTT 70.4); "mean AUROC" 86.8.
- **Red flags:**
  1. **Scorer mixes two models.** `metrics_factory/calculate_worst_group_acc.py:288-331` (`calculate_worst_group_acc_med_img`,
     called from `mitigate_error_slices.py:460-466`) scores the pneumothorax-positive images with the mitigated ensemble
     (`all_slices_y_ensemble_y_pred_proba`) and the negative images with the ORIGINAL classifier's output (`out_put_predict`,
     written by `Classifiers/experiments_CXR.py:92-106`), then computes AUROC over the union. That is not the AUROC of any one
     model: any upward shift of the retrained heads' scores (balanced last-layer retraining, 100 images per group) raises it
     with no change in ranking. The NIH medical numbers appear to be "positives without tube vs all negatives" from this
     function (inferred from the paper's definition of medical WGA, p. 4; not confirmed with the authors).
  2. "3 seeds" with ± 0.0 for every medical cell (Tables 2, 8): effectively one run.
  3. Tube labels are detector predictions (`tube_prob`, `tube_geq_0p5` in `data/nih/nih_processed_v2.csv`; Murali et al.
     2023 strategy), not annotations.
  4. The CXR text space uses MIMIC-CXR report sentences (PhysioNet credentialed access and data-use agreement required
     before using the released sentence bank).
- **Verdict:** possible tier-2 target only, and only as a scorer audit: the code-faithful score vs the AUROC of the mitigated
  model on all test images, beside our arms. Requires PhysioNet credentialing first. Not registered.

### Evidential Alignment — Ye, Zheng, Zhang, KDD 2025 (github.com/wenqian-ye/evidential_alignment @ e7f8452)
- **Rejected (relevance).** Medical experiment = CheXpert "No Finding" with sex x race as the spurious attribute
  (`data/chexpert.py`): demographic, no location, ROI masking does not apply. Mainly Waterbirds / CelebA / text. Related work
  at most.

### Prevalence calibration as shortcut mitigation — Kina & Petersen, arXiv 2609.07922v1, Sept 2026 (github.com/Amineki6/calibration @ f88bddb)
- **Rejected (preprint; test size; labels).** Not peer-reviewed. Test sets are 100 images per dataset (50 aligned + 50
  misaligned, 25 per cell). CheXpert drain labels are pseudo-labels from a DenseNet drain classifier (AUROC 0.84 on 60 images)
  trained on Jiménez-Sánchez et al.'s labels; SIIM-ACR drain labels are Saab et al.'s (our P4). Hyperparameters tuned with
  50 Optuna trials on a validation score that uses the drain labels.
- **Method note:** the post-hoc recalibration is fitted per drain group and needs the drain label at inference. On the fully
  misaligned test set the drain label determines the class exactly (all positives "no drain", all negatives "drain"), so a
  per-group monotone map can move the misaligned AUROC freely; the headline 0.23 -> 0.73 should be read in that light.
- **Possibly useful:** the released CSVs (`csv_data/`, `Drain` column for 2,984 CheXpert images) as a drain-inside-lung
  cohort, provided the label provenance (pseudo-labels) and the licence (none in the repository) are acceptable.
- **Update (same day, mining agent's report, checked):** the agent reports acceptance at the MICCAI 2026 MLMI workshop
  (LNCS 17272; not verified here: the proceedings site is not reachable from this session). If confirmed, requirement 1 is
  met and the paper becomes a **conditional candidate**. Checked against the code and arXiv v1: Table 1 values for
  MedImageInsight (DCSM, no recalibration: aligned 0.773 ± 0.003, misaligned 0.890 ± 0.017, fairness 0.828 ± 0.007;
  ERM* 0.898 / 0.642 / 0.749; N = 10) match; `dataset.py:192-218` rebuilds pure 50-image aligned / misaligned test sets from
  the two raw CSVs (each raw CSV is 40 + 10 of the other kind), so the raw CSVs must not be used directly; MedImageInsight is
  loaded from a local clone of the `lion-ai` MedImageInsights repository (`model.py:30-78`; weights licence to be checked).
  Still open: (1) venue confirmation; (2) CheXpert drain labels are pseudo-labels, test labels included; (3) 100 test images
  per dataset, so image-sampling uncertainty (roughly +/- 0.08-0.10 AUROC per 50-image set) dominates the reported run SDs;
  (4) target = DCSM without recalibration (recalibration needs the drain label at inference); (5) MedImageInsight and
  CheXpert licences.
- **Update 2 (author's agent, links supplied by the author; not re-checked from this session):** acceptance confirmed (MICCAI
  2026 proceedings page MLMI_069, MLMI 2026 programme, Fraunhofer MEVIS news; workshop, not main track; DOI pending).
  MedImageInsight is open-weight, MIT licence (Microsoft); the code loads the `lion-ai` mirror. Status stays **conditional,
  no GPU spending** until the preflight below is done:
  1. CheXpert data-use agreement read by the author: does it allow processing on rented cloud GPUs (vast.ai)?
  2. Weights: use what the code uses (`lion-ai` MedImageInsights) and record its file hashes; compare with Microsoft's
     official release; any difference is recorded before any run.
  3. Every released CSV path resolves in CheXpert-v1.0-small; the rebuilt test sets are 50 + 50.
  4. **Drain location is measured, not assumed:** on frontal images a drain usually crosses both the chest wall (outside the
     lung mask) and the pleural space (inside it), so this benchmark is a mixed case. The share of drain pixels inside a
     label-independent lung mask is measured on a sample before the benchmark is used as evidence for the location claim.

## 2026-12-01, P12 (machine 4, A63)
Screen by machine 4 under A63 (≈ 0.1 h of machine time; web search + the papers/code named below). Free disk at the start: 7.5 GB
(not ≈ 14 GB as A63 assumed: P11's caches). Data already here: ISIC 2019 (+ Bissoto trap sets, inferred artifact labels), HAM10000
and ISIC 2018 lesion masks, the lesion U-Net / ROI cache of P6 (A39), 4,700 CheXpert-small images (P11).

| # | paper | verdict | reason (one line) |
|---|---|---|---|
| 1 | **Bissoto, Barata, Valle, Avila, "Artifact-Based Domain Generalization of Skin Lesion Models", ECCV 2022 Workshops (ISIC), LNCS, doi 10.1007/978-3-031-25069-9_10; arXiv 2208.09756v1; code github.com/alceubissoto/artifact-generalization-skin @ 54b20fb** | **ELIGIBLE → chosen** | peer-reviewed (workshop proceedings); training code + trap sets + artifact labels released; Table 3 numbers (bias 1); 10 runs stated; data already on the machine; no reproduction found; not in any excluded list (P4/P6 used its trap sets, not its method) |
| 2 | Bissoto, Barata, Valle, Avila, "Test-Time Selection for Robust Skin Lesion Analysis", ISIC Workshop @ MICCAI 2023, doi 10.1007/978-3-031-47401-9_4; arXiv 2308.05595; code github.com/alceubissoto/skin-tts | not chosen (UNVERIFIED details) | human-in-the-loop: needs annotator keypoints on every test image (released for a subset only); not a training method our arms can be compared with on the same test set; paper/code not opened beyond the abstract |
| 3 | Bissoto, Valle, Avila, "Debiasing Skin Lesion Datasets and Models? Not So Fast", CVPR Workshops 2020 | rejected | outside 2022–2026 |
| 4 | Yan et al., "Towards Trustable Skin Cancer Diagnosis via Rewriting Model's Decision", CVPR 2023 | rejected | no code released (author's project page lists paper only) |
| 5 | Nauta et al., "Uncovering and Correcting Shortcut Learning in Machine Learning Models for Skin Cancer Diagnosis", Diagnostics 12(1):40, 2022 | rejected (UNVERIFIED code) | no code repository found; colour-patch inpainting on ISIC (patch masks not released as far as found) |
| 6 | Jiménez-Sánchez et al., "Detecting Shortcuts in Medical Images — A Case Study in Chest X-rays", ISBI 2023 (github.com/ameliajimenez/shortcuts-chest-xray) | rejected | detection / analysis, not a mitigation method with a target table |
| 7 | Boland, Tsaftaris, Dahdouh, "Preventing Shortcut Learning … Intermediate Layer Knowledge Distillation from Specialist Teachers", MELBA 2025 (arXiv 2511.17421) | rejected (UNVERIFIED code) | needs full CheXpert (≈ 11 GB) + ISIC 2017, not on the machine; does not fit 7.5 GB free disk |
| 8 | Fay et al., "MIMM-X", FAIMI 2025 (arXiv 2511.22990) | rejected | UK Biobank / NAKO (credentialed data) |
| 9 | Müller & Berens, "Mitigating Shortcut Learning via Feature Disentanglement in Medical Imaging: A Benchmark Study", arXiv 2602.18502 (2026) | watch list | preprint (peer review not found) |
| 10 | "ICON decomposition: multivariate concept auditing …", arXiv 2608.26083 (2026) | rejected | preprint; auditing, not mitigation |
| 11 | Bissoto et al., "Even Small Correlation and Diversity Shifts Pose Dataset-Bias Issues", arXiv 2305.05807 | rejected | analysis; no mitigation target table identified |
| 12 | Pewton & Yap, dark-corner artifact studies (2022) / "Dermoscopic Dark Corner Artifacts Removal: Friend or Foe?" (arXiv 2306.13446) | rejected (UNVERIFIED) | inpainting analysis; no training-code + table target identified |

### Scorecard — #1 Bissoto et al. 2022 (artifact-based environments + GroupDRO; NoiseCrop at test)
- **Relevance 5:** NoiseCrop is lesion-ROI masking at test time (artifacts mostly outside the lesion) — the outside-ROI case of the
  thesis; GroupDRO uses the artifact labels (arms a, b, d information-matched; A45).
- **Reproducibility risk 3:** training/test code released (`run_expt.py`, `train.py`, `run.sh`); **NoiseCrop is not released** (text
  only, §3.3; its segmentation model [10] differs from ours) → the code-complete row "GroupDRO (Ours)" is the primary target and
  "Full Pipeline" is secondary; `run.sh` experiment names contradict its own arguments (`exp_name …wd0.0001_lr0.001` vs `cfg.lr=0.0001
  cfg.weight_decay=0.01`; the arguments are what runs); validation and test use the random training augmentation (test: 50
  replicas, AUC over all replicas); hard-coded paths; OOD evaluation needs datasets not on the machine (not part of the target).
  No issues, no forks, no reproduction found (GitHub API; SOTAverified lists none).
- **Venue 3:** ECCV 2022 workshop (LNCS). **Benchmark fit 5:** Bissoto trap sets + ISIC 2019 + lesion ROIs already here (P4/P6);
  P6's DINOv2 / U-MtE features cover the whole 20,599-image pool. **Compute 4:** ResNet-50, ≈ 12.4k training images, ≤ 100 epochs
  (patience 22), AMP in their own code; ≈ 0.5–1 h per run on this GPU → 10 runs ≈ 5–10 h. **Labels:** uses artifact (group) labels.
- **Table caveat:** Table 3 prints no SD; §4.2 states 10 runs per curve (each with its own train/val partition and seed); Table 3's
  values are the bias-1 points of those curves (inferred, not stated next to the table).

### P12 re-screen after the author's instruction "Focus on papers after 2024 and not xray" (2026-12-01 ~21:45–22:00 UTC)
A63-P12 (Bissoto et al. 2022, row #1 above) was withdrawn before any P12 number (see `docs/PREREGISTRATION_REPLICATION.md`). Rules
now: A63 + published 2025 or later + not X-ray. Every paper considered (opened = paper and/or code read on this machine):

| # | paper | verdict | reason (one line) |
|---|---|---|---|
| 13 | Kuhn, Sadiya, Schlötterer, Buettner, Seifert, Roig, "Efficient Unsupervised Shortcut Learning Detection and Mitigation in Transformers", ICCV 2025 (github.com/Arsu-Lab/Shortcut-Detection-Mitigation-Transformers @ acb45bf; opened) | rejected | no training code: one notebook that loads an unreleased trained ViT (`models/vit_isic_{seed}.pth`) and unreleased `val/test_{w,wo}_patches` folders (construction not released) and calls an external API (`replicate`) |
| 14 | Pahde, Wiegand, Lapuschkin, Samek, "Ensuring Medical AI Safety …", Machine Learning 114:206, 2025 (github.com/frederikpahde/medical-ai-safety) | excluded | = our P2 (RR-ClArC) |
| 15 | "Background-Invariant Independence-Guided Multi-head Attention Network for Skin Lesion Classification" (BIIGMA-Net), MICCAI 2025 (github.com/shb2908/BIIGMA-Net @ dff308f; paper opened) | rejected | Table 1/2 without seeds or SD; random 80:20 train/test split not released (`dataset.py`: `path/to/train`); no validation split (ablation "best configuration" chosen on the test numbers); plain accuracy/F1, no shortcut test set; TensorFlow |
| 16 | Jin, Gerych, Ghassemi, "MaskMedPaint", ML4H 2024 Findings | rejected | 2024 (before the window); ISIC splits "released upon publication" |
| 17 | Boland, Tsaftaris, Dahdouh, "Preventing Shortcut Learning … Specialist Teachers", MELBA 2025 (arXiv 2511.17421) | rejected (UNVERIFIED code) | no code repository found; non-X-ray part = ISIC 2017 (not on the machine; does not fit the free disk with the archive) |
| 18 | Müller & Berens, "Mitigating Shortcut Learning via Feature Disentanglement in Medical Imaging: A Benchmark Study", arXiv 2602.18502 (github.com/berenslab/medical-shortcut-mitigation @ e2e045c; opened) | watch list | preprint (its own CITATION.cff cites arXiv; no peer-reviewed venue found); OCT drusen task is non-X-ray |
| 19 | Le, Schlötterer, Sadiya, Roig, Seifert, "Shortcut Mitigation via Spurious-Positive Samples" (SCORE), arXiv 2605.13340 (2026) | watch list | preprint; no code link found |
| 20 | "SpurCon …", arXiv 2608.17598 (2026) | watch list | preprint; no code found; ISIC 2020 (≈ 23 GB, does not fit) |
| 21 | Fay et al., "MIMM-X", FAIMI 2025 (github.com/lab-midas/MIMM-X) | rejected | UK Biobank / NAKO MRI (credentialed data) |
| 22 | "ShortcutProbe", IJCAI 2025 (paper opened) | rejected | only medical benchmark = CheXpert (X-ray; demographic attributes) |
| 23 | "Bias-Resilient Feature Learning … Mammography" (BRFL), 2025/26 | rejected | mammography = X-ray |
| 24 | "DermDiT", ISBI 2025 (github.com/Munia03/DermDiT) / "DermDiff" (arXiv 2503.17536) / skin-tone reweighting (arXiv 2512.08733) | rejected | demographic (skin-tone / race) bias, no artifact location; generative augmentation (DermDiT/DermDiff) |
| 25 | "Echo-DM: ultrasound marker removal via conditional latent diffusion" (2025/26, PubMed 42906425) | rejected (UNVERIFIED) | no code found; preprocessing method |
| 26 | Vigneshwaran et al., MIDL 2025 (counterfactual shortcut evaluation) | rejected | evaluation, not mitigation |
| 27 | GRASP-PsONet, MICCAI 2025 | rejected (UNVERIFIED) | no code found; psoriasis data not public as far as found |
| 28 | FairMoE ("Incorporating Rather Than Eliminating"), MICCAI 2025 | rejected | demographic fairness (skin type), no artifact location |

**Result: P12: no eligible target (A63)** under A63 + the author's restriction (2025 or later, not X-ray). Nothing is registered or run.
Closest to eligible, for the author: the Müller & Berens benchmark (OCT drusen task; code, pretrained models and result files on
Zenodo) if it is accepted at a peer-reviewed venue; SCORE (ISIC) if peer-reviewed and code is released.

### P12 re-screen 2 after the author's instruction "Allow 2024" (2026-12-01 ~22:05–22:20 UTC): 2024–2026, not X-ray
Rows 13–28 above stay valid (MaskMedPaint #16 is now in the window; it stays rejected for the other reasons below). Further papers:

| # | paper | verdict | reason (one line) |
|---|---|---|---|
| 16b | Jin, Gerych, Ghassemi, "MaskMedPaint", ML4H 2024 Findings (github.com/QixuanJin99/generative_validation @ 40048f7, opened) | rejected | research notebooks and one-off generation scripts (last commit 2024-05, before the paper), no training script for the ISIC table; ISIC splits "released upon publication" (not found in the repository); Stable-Diffusion inpainting pipeline (disk/compute) |
| 29 | Bayasi, Fayyad, Bissoto, Hamarneh, Garbi, "BiasPruner: Debiased Continual Learning for Medical Image Classification", MICCAI 2024 (github.com/nourhanb/BiasPruner @ d0cd574, opened) | rejected | continual-learning setting; biases = demographic attributes (Fitzpatrick skin type, HAM10000 age/sex) and NIH (X-ray); no artifact location |
| 30 | Wu et al., "Gaze-Directed Vision GNN for Mitigating Shortcut Learning in Medical Image" (GD-ViG), MICCAI 2024 (github.com/SX-SS/GD-ViG → IPMI-NWU/GD-ViG) | rejected | radiologist-gaze datasets = chest X-ray |
| 31 | Weng et al., "Shortcut Learning in Medical Image Segmentation", MICCAI 2024 (github.com/nina-weng/shortcut_skinseg) | rejected | segmentation (Dice), not classification: our arms a–d do not apply; mitigation = removing the annotations |
| 32 | Pahde et al., "Navigating Neural Space: Revisiting Concept Activation Vectors …" (pattern-CAV), ICLR 2025 (github.com/frederikpahde/pattern-cav @ 4b6ac06; paper opened) | rejected | Table 1: one model per setting (appendix ± = standard errors over test samples, no seeds); ISIC "real" columns barely move (vanilla 0.82–0.83 vs corrected 0.83 biased accuracy) so a 0.05 gate cannot separate methods; same RR-ClArC model-correction family as P2 (not reproduced) and P7; Bone Age column is X-ray |
| 33 | "Debiased Noise Editing on Foundation Models for Fair Medical Image Classification", MICCAI 2024 | rejected | sensitive (demographic) attributes; no artifact location |
| 34 | "Dataset Distribution Impacts Model Fairness: Single vs. Multi-Task Learning", arXiv 2407.17543 (MICCAI 2024 workshop) | rejected | fairness study, not a mitigation method |
| 35 | "Out of Spuriousity …", arXiv 2407.14974 (2024) | rejected (UNVERIFIED) | natural-image benchmarks; no medical experiment found |
| 36 | "Equitable Dermatology: Adversarial and Spectral Techniques for Fair Skin Lesion Classification", ACM 2025 | rejected (UNVERIFIED) | skin-tone fairness (demographic); ISIC 2020 (≈ 23 GB, does not fit) |
| 37 | Pewton, Cassidy, Kendrick, Yap, "Dermoscopic Dark Corner Artifacts Removal: Friend or Foe?" (arXiv 2306.13446; paper opened) | rejected | no seeds/folds; code "link will be provided following acceptance" (none found) |

**Result (2024–2026, not X-ray): still no eligible target.** Nothing is registered or run.

### 2026-12-02 (Cairo), P12 follow-up under the restored 2025–2026 non-X-ray restriction

The prior screen is retained above. This follow-up searched dermoscopy, ultrasound, endoscopy, and histopathology for localized artifact mitigation in classification, and checked for new publication evidence for the closest watch-list entries. The attached workspace had 16 GiB free, no visible NVIDIA devices, and no mounted Machine 4 datasets. This is distinct from the hardware and data inventory recorded in A63.

| # | Paper | Verdict | Reason |
|---|---|---|---|
| 38 | Qixuan Jin, [A Study of Artifacts on Melanoma Classification under Diffusion-Based Perturbations](https://proceedings.mlr.press/v287/jin25b.html), CHIL 2025, PMLR 287:1–14 | Rejected | The released trainer requires five fold-assignment columns absent from the public annotation CSV. The paper describes five-fold CV without giving a fold assignment or reconstruction seed. |
| 39 | [SHORTKIT-ML](https://pmc.ncbi.nlm.nih.gov/articles/PMC13142594/), 2026 | Rejected | Its medical experiments use CheXpert and MIMIC-CXR chest radiographs. |
| 40 | [When multi-institutional dataset aggregation masks shortcut-like behavior in Foundation Models for medical imaging](https://www.sciencedirect.com/science/article/pii/S1361841526003270), Medical Image Analysis, 2026 | Rejected | Mammography uses X-rays. |

Jin audit. The full paper and [training, dataset and evaluation code at 0f176536697cfd0887a85cea9ad3b328f4f7c961](https://github.com/QixuanJin99/dermoscopic_artifacts/tree/0f176536697cfd0887a85cea9ad3b328f4f7c961) were opened. Table 1 (p. 6) reports within-ISIC AUROC of 0.746 ± 0.040 for lesion-only training and 0.792 ± 0.024 for whole-image training. Section 3.4 specifies five folds. The ResNet-50 trainer matches the paper's 10 epochs, Adam at 1e-4, batch 32 and 224-pixel inputs. The five-fold training estimate is about 104,000 image passes on a single row (2,594 × 0.8 × 10 × 5), before scoring and arms. Wall-clock and disk needs on Machine 4 are UNVERIFIED.

The trainer and scorer read a hard-coded local copy of `isic_bias.csv` and require `split_1` through `split_5` with train/test values. The [public Bissoto CSV](https://github.com/alceubissoto/debiasing-skin/blob/f93c865/artefacts-annotation/isic_bias.csv) contains 2,594 artifact-annotated records and none of those columns. The training script has no fold builder. The released scorer omits lesion-only from its active mode list, points by default to PH2 checkpoints, and expects `resnet50_split{split}.pth` while the trainer saves `resnet50_split_{split}.pth`. The inspected ISIC loader applies provided lesion masks before returning diagnosis labels. No label-conditioned mask branch or shared image cache was found in that path. Table 4 is an artifact-insertion evaluation and prints no per-row seed counts or SDs. Public availability of its exact generated PH2 images is UNVERIFIED. The GitHub issues and releases lists were empty and the inspected fork was identical to upstream. A title search for an independent reproduction surfaced no match. Exact folds and exact published test identity remain UNVERIFIED.

Watch-list updates. [SCORE v2](https://arxiv.org/abs/2605.13340v2) is dated 2026-11-13 and identifies itself as a preprint. A peer-reviewed venue remains UNVERIFIED. [Müller and Berens](https://arxiv.org/abs/2602.18502) still cite arXiv for the scientific results in the [released code](https://github.com/berenslab/medical-shortcut-mitigation). A peer-reviewed publication remains UNVERIFIED. Both were already screened above.

**P12: no eligible target (A63).** No scorecard applies because no additional candidate cleared eligibility.

### P12 deeper screen and correction to row 38 (2026-12-02)

**Jin and Ghassemi, CHIL 2025, PMLR 287:844–861.** The previous rejection for missing folds was incorrect. At [commit 0f17653](https://github.com/QixuanJin99/dermoscopic_artifacts/blob/0f176536697cfd0887a85cea9ad3b328f4f7c961/dermatology_melanoma_classification.ipynb), notebook cells 10–11 implement shuffled five-fold KFold with random_state=42. Cells 20 and 23 train and score the same checkpoint naming scheme. Using the public semicolon-delimited Bissoto CSV at f93c865 in its original row order, the reconstruction gives 519/519/519/519/518 test images. All ten image IDs and test-fold assignments visible in the authors' saved dataframe output agree after normalizing filename extensions. The notebook does not print the intervening IDs. These are metadata checks only.

The feasible published scientific comparison is Table 1, ISIC lesion-only ResNet-50, 0.746 ± 0.040 AUROC, beside whole-image 0.792 ± 0.024. This is a five-fold ROI baseline on ordinary held-out images. The paper's proposed diffusion method inserts artifacts for evaluation. Its Table 4 concerns PH2 perturbations, whose exact generated images remain UNVERIFIED. A win on Table 1 would establish a difference on ordinary ISIC classification only. No formal P12 mitigation target cleared this deeper screen.

| Lead | Verdict |
|---|---|
| Le et al., *Out of Spuriousity*, TMLR 2025 (row 35 correction) | Section 6 and Table 2 do include dermoscopy. PruSC scores 75.1 ± 1.7% worst-group accuracy over five runs. Already screened under A63. Inspected aix-group/prusc @ 8264fdc: the ISIC loader expects a local multi_groups image tree and split metadata. Exact Table 8 inputs remain UNVERIFIED. |
| Yang et al., *Attribution-Guided Model Rectification*, CVPR 2026 | Table 6 studies ISIC colored patches. Its n=10 counts manually cleansed samples. Training-seed count, SD and released code for this table remain UNVERIFIED. |
| Fazla and Hashemi, UAI 2026 | Discovery lead only. The proceedings record establishes publication. An eligible medical target table and its code remain UNVERIFIED. |

### P12 additional search, 2026-12-02 — microscopy, dermoscopy and MRI

| Candidate | Verdict and evidence |
|---|---|
| Asaad, Shadaydeh & Denzler, [Mitigating Spurious Correlations in Patch-wise Tumor Classification on High-Resolution Multimodal Images](https://arxiv.org/abs/2511.13527), EurIPS 2025 UPLB workshop record | Closest new lead. Table 1 explicitly gives three-trial mean and SD on shortcut-conflicting microscopy groups. At tissue fraction threshold 0.10, GERNE WGA 80.93 ± 0.94% and balanced-class accuracy 90.90 ± 0.22%. At 0.03, 76.40 ± 0.46% and 88.63 ± 0.57%. The shortcut is tissue coverage. The original study supplies a [3.7 GB archive](https://zenodo.org/records/14604803). Exact workshop patch splits and masks are UNVERIFIED. [Official implementation](https://github.com/Ihab-Asaad/GERNE_Debias/tree/618b3dcc57eb57b816274cd7ada7d88b1584cec7) targets the original ICCV benchmarks. Inspection of the dataset modules, configuration and script tree found no microscopy loader or Table 1 configuration. No separate workshop repository surfaced in the author's public repositories. No GitHub issues or forks. Target-specific training release and full runtime remain UNVERIFIED. No registration. |
| Hao et al., AIRL, *Artifact-invariant representation learning for shortcut-robust histopathology image classification* | Localized acquisition artifacts with synthetic masks. Publisher lists January 2027 issue, a 2026 SSRN version exists. Exact online publication date, target training code and seed spread UNVERIFIED. |
| CUDE, *Causal Uncertainty-Decomposed Ensemble Learning for Confounding-Aware Skin Cancer Detection in Dermoscopic Images* | [Authors' package](https://github.com/drfaheem-007/CUDE_Git_Package) describes nuisance indicators as placeholders unless populated by detection or manual annotation. Released label-conflicting test group identity UNVERIFIED. |
| Yunianta, brain MRI leakage benchmark | Repository releases folds and predictions for a leakage audit. A published artifact mitigation target row remains UNVERIFIED. |
| Basak, PFD–GSTE, brain tumour MRI | Project cites its own work via Zenodo. Peer-reviewed publication UNVERIFIED. |

**P12: no eligible target (A63).** No additional candidate cleared the release requirements.

### P12 citation snowball, round 2 (machine 4, 2026-12-01 21:50–22:40 UTC): 2024–2026, not X-ray
Method: backward/forward citation snowball. 29 seed papers (the artifact-shortcut methods screened above plus 7 generation-2
seeds). Their 2024+ citers came from the Semantic Scholar Graph API (OpenAlex dropped after HTTP 429, on the author's instruction):
4,841 works, of which 186 pass a medical / shortcut / not-X-ray title-and-abstract filter. Ranked by the number of seeds cited.
Rows 38–40 and the tables above come from the parallel workspace (2026-12-02 Cairo entries); the rows below continue the numbering.

| # | paper | verdict | reason (one line) |
|---|---|---|---|
| 41 | Ghitu et al., "Model Guidance via Robust Feature Attribution" (R4), TMLR 2025 (arXiv 2506.19680; github.com/Mihneaghitu/ModelGuidanceViaRobustFeatureAttribution @ 3b07ac8, opened) | rejected | ISIC table (Table 1) = 3 restarts with SD up to 11.7 points in worst-group accuracy (a 0.05 gate does not separate methods); data = the Rieger CDEP folders `processed/{cancer,no_cancer,patch_no_cancer_again}` + `segmentation`, which no released code builds: the CDEP builder (laura-rieger/deep-explanation-penalization @ ac82aa4) uses the retired, login-only ISIC API v1 with an unstated image count, and R4's `patch_no_cancer_again` set has no script; the 80/20 split is a seeded permutation of that unreleased file list; notebook-only, cluster-local path |
| 42 | Mikołajczyk-Bareła, Ferlin, Grochowski, "Targeted Data Augmentation for Improving Model Robustness" (TDA), AMCS 2025 (github.com/AgaMiko/targeted-data-augmentations @ 2a6fe49, opened; arXiv 2308.11386 read) | rejected | skin table = one model per setting, no seeds/SD (averages over 5 inserted masks); metric = CBI switch rate / F1; data = ISIC 2020 from the Kaggle SIIM-ISIC competition (prepared copy on mostwiedzy.pl, licence UNVERIFIED: anti-bot page); printed table has copy errors (ViT p=0.25 row duplicates EfficientNet's) |
| 43 | Kang et al., "Token-Based Detection of Spurious Correlations in Vision Transformers", TMLR 2025 | rejected | detection pipeline, not a mitigation target |
| 44 | Aniraj et al., "Two-Stage Vision Transformers and Hard Masking …", ICPR 2025 | rejected | natural-image object benchmarks |
| 45 | "Robust Mitigation of Age-Dependent Confounding Effects via Sample-Difficulty Decorrelation", MICCAI 2026 | rejected | age confounder (demographic), no artifact location |
| 46 | "Shortcut Learning in Glomerular AI: Adversarial Penalties Hurt, Entropy Helps", ISBI 2026 | rejected | curated multi-centre lupus-nephritis set (not public as far as found); reports no measurable shortcut |
| 47 | "Shortcut Invariance: Targeted Jacobian Regularization in Disentangled Latent Space", arXiv 2511.19525 | rejected | preprint |
| 48 | "MeDi: Metadata-Guided Diffusion Models for Mitigating Biases in Tumor Classification", MICCAI 2025 | rejected | TCGA whole-slide pipeline (does not fit the disk); generative augmentation; site/demographic subpopulations |
| 49 | BackMix, MICCAI 2024 | rejected | TMED needs an access agreement; WASE proprietary |
| 50 | LCRReg (in-hoc concept representations), ICCVW 2025 (arXiv 2508.13880, read) | rejected | APTOS/EyePACS = Kaggle competitions; no code found |
| 51 | CHORD ("Let Samples Sing in Chorus"), 2026; Unsupervised Causal Prototypical Networks (dermoscopy), arXiv 2026 | rejected | preprints |
| 52 | Causally Guided Gaussian Perturbations (CGP), 2025 | rejected | Camelyon17 (does not fit the disk) |
| 53 | Invariant Shape Representation Learning (ISRL), WACV 2024 | rejected | brain MRI cohort (credentialed) / not an artifact-location task |
| 54 | AIM, ICCV 2025; MiMu, Front. Comput. Sci. 2025 | rejected | natural images / text |
| 55 | Generative classifiers, ICLR 2025 | rejected | repository has a LICENSE only, no weights; Camelyon17 |

Remaining top-ranked works in the 186 are analyses, audits, surveys, datasets, demographic fairness, segmentation or
non-medical (e.g. MMFair, "There Are No Shortcuts to Anywhere Worth Going", ICON, DermArtifactDB, PatchAlign, DuetMoE).

**Result: P12: no eligible target (A63)** under A63 + "2024–2026, not X-ray". Agrees with the parallel workspace. Nothing
is registered or run.

### P12 check of the parallel workspace's closest lead (machine 4, 2026-12-01 ~23:00 UTC)

| # | paper | verdict | reason (one line) |
|---|---|---|---|
| 56 | Asaad, Shadaydeh, Denzler, "Mitigating Spurious Correlations in Patch-wise Tumor Classification on High-Resolution Multimodal Images", EurIPS 2025 UPLB workshop (arXiv 2511.13527v1, 5 pp., read in full) | rejected | **no released training code for Table 1.** The only release, the GERNE codebase (github.com/Ihab-Asaad/GERNE_Debias @ 618b3dc, 2026-04-07, 2 commits; linked from gerne-debias.github.io), covers the ICCV 2025 benchmarks only (Waterbirds, CelebA, CMNIST, CIFAR-10C, bFFHQ, MetaShift, NICO++, CivilComments, dogs/cats). It has no microscopy loader, patch extraction, tissue-ratio grouping (τ = 0.1 / 0.03) or Table 1 configuration. The paper gives no patch size, β, epochs, learning rate, batch composition or split procedure beyond "following [5]". Otherwise: Table 1 = 3 trials, mean ± SD (GERNE WGA 80.93 ± 0.94 at τ = 0.1); data = Calvarese et al. 2024, Zenodo 14604803, CC BY 4.0, 3.74 GB (open, would fit). Fit to arms a–d is also poor: the spurious attribute is tissue size, so a tissue ROI *is* the shortcut, not a region to mask. Workshop peer review stated ("Accepted at …") but not checked on OpenReview. |

**Result unchanged: P12: no eligible target (A63).** This confirms the parallel workspace's "training release UNVERIFIED" as *not released*.

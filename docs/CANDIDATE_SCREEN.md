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
  (arXiv 2609.07922 comments, checked 2026-12-10: "Accepted at the 17th International Workshop on Machine Learning in Medical Imaging (MLMI 2026), held in conjunction with MICCAI 2026"; no LNCS volume or DOI listed yet, Springer search has no hit). If confirmed, requirement 1 is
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

## 2026-12-03, P12b (A64)

Screen by the P12b machine (new rental: RTX 5060 Ti 16 GB, 31.6 GB free, **no earlier data on disk**) under A63 + A64: 2025 or
later, A64 strong venues only, non-X-ray, artifact / spurious-correlation mitigation, a TABLE number with seeds or SD, open data
that fits, re-implementation allowed when the paper specifies the method (≤ 3 unstated details that could move the target).
≈ 0.6 h of machine time (15:24–16:00 UTC). Sources: the full MICCAI 2025 (1,027) and MICCAI 2026 (1,165) open-access title lists
(keyword scan, then abstract + reviews page of each hit); Semantic Scholar bulk queries 2025–2026 (556 works, A64-venue filter);
2025+ A64-venue citers of seven ISIC-shortcut seed papers (DISC, CDEP/Rieger, Bissoto 2020 and 2022, Nauta 2022, EPVT, Codella
2019); targeted web searches (MedIA, TMI, Nature family, npj Digit Med, ICLR/NeurIPS/ICML/CVPR/ICCV/AAAI). A venue-filtered
abstract search (15 venues × 8 queries) was stopped incomplete after repeated HTTP 429 responses (10 of the queries failed).

**Re-check of rows rejected only for missing code (A64 could change their verdict):**

| # | paper | verdict | reason (one line) |
|---|---|---|---|
| 13r | Kuhn et al., "Efficient Unsupervised Shortcut Learning Detection and Mitigation in Transformers", ICCV 2025 (arXiv 2501.00942v2, read in full incl. supplement) | rejected (A64) | > 3 unstated details: which 2 × 2,000 ISIC images; the 10 "artificially generated" malignant-with-bandage training images; the test images were made by hand in GIMP from Replicate cut-outs (no reproducible rule); fine-tuning settings chosen by Optuna and not reported; KNN k, M, λ1–3 of Eq. 5 |
| 57 | Yang, Akhtar, Jiang, Mian, "Attribution-Guided Model Rectification of Unreliable Neural Network Behaviors", CVPR 2026 (arXiv 2603.15656 + CVF supplement, read) | rejected (A64) | Table 6 (ISIC) = one model, no seeds/SD ("n=10" = cleansed images, not seeds); cleansed images made by hand ("covering the patches with skin tissue", App. 10) and not released; data = Rieger et al.'s ISIC setting, not rebuildable (row 41); no code |
| 58 | Enouen & Galhotra, "Debugging Concept Bottleneck Models through Removal and Retraining" (CBDebug), ICLR 2026 (arXiv 2509.21385v2, read; code ericenouen/cbdebug @ 3808f71, unchanged since 2025-09-29) | rejected (A64) | ISIC row (Table 2, 58.0 ± 11.6 AUROC; DISC's trap sets) has > 3 unstated details: the spurious-concept set removed by GPT-3.5-turbo for ISIC (prompt task description for ISIC not given, concepts not listed); how 3 seeds map onto the 5 trap-set splits; CAV vs BioMedCLIP text concept vectors; ISIC concept-bank images for the Mixup step |

**New papers:**

| # | paper | verdict | reason (one line) |
|---|---|---|---|
| 59 | Jia, Zhang, Xu, Fan, "Artifact-aware Prompt Learning for Domain Generalization" (APDG), MICCAI 2026 (paper 4954, read in full) | rejected | Table 1 single numbers, no seeds/SD; no code; > 3 unstated details (λ, β, τ, validation split, "standard" augmentation, mask-MLP width, how the two branches are combined at inference, assignment of multi-artifact images to the five domains) |
| 60 | Won et al., "SpurBreast", MICCAI 2025 | rejected | dataset paper (breast MRI), no mitigation method (also dropped in A28) |
| 61 | Lin et al., "Enhancing Soft Tissue Sarcoma Classification by Mitigating Patient-Specific Bias in WSI", MICCAI 2025 | rejected | patient/site bias (not an artifact); private STS cohorts; no code |
| 62 | Corbetta et al., "Beyond Clean Test Sets: Spurious Correlations in Medical VLMs …", MICCAI 2026 | excluded | = valecorbetta/framework_for_vlm_eval (A63 screened list); evaluation framework; mammography part is X-ray |
| 63 | "CIPHER: Causal Intervention Pathways for Healthcare Equity and Robustness", MICCAI 2026 | rejected | demographic (sensitive-attribute) bias; CheXpert/MIMIC part is X-ray |
| 64 | "SmartStu" adversarial distillation of pathology foundation models, MICCAI 2026 (paper 0753) | rejected | site / nuisance confounding in WSI foundation-model distillation (TCGA-scale data, does not fit); no artifact with a location |
| 65 | Fournel et al., "Are Foundational Models Less Biased Than Specialized Models? An Ultrasound Study", MICCAI 2026 | rejected | bias analysis, not a mitigation method; private data |
| 66 | Lu, Chai, Wang, "Mitigating Spurious Correlations in Zero-Shot Multimodal Models", ICLR 2025 | excluded | = lu876/TIE (A63 screened list) |
| 67 | Mulchandani & Kim, "Severing Spurious Correlations with Data Pruning", ICLR 2025 (arXiv 2503.18258) | rejected | no medical experiment |
| 68 | De Santis et al., "Learning Concept Bottleneck Models from Mechanistic Explanations", ICLR 2026 (arXiv 2603.07343) | rejected | interpretability (CBM accuracy on ISIC 2018), not shortcut mitigation |
| 69 | Anthony et al., "The Invisible Gorilla Effect in Out-of-distribution Detection", CVPR 2026 (arXiv 2602.20068) | rejected | OOD artefact detection, not mitigation of a classifier's shortcut; our arms do not apply |
| 70 | Li, Kumar, Pathak, "Generative Classifiers Avoid Shortcut Solutions", ICLR 2025 (row 55 re-checked: code and disk no longer block) | rejected | compute: "models can be trained on a single GPU in 2-3 days" (diffusion classifier), several runs far above US$8; Camelyon17 = hospital shift, not an artifact |
| 71 | Hierarchical-ambiguity DRO (ICLR 2026, arXiv 2510.02818); NeuronTune (ICML 2025); DDB (ICCV 2025); Gradient Extrapolation (ICCV 2025); Project-Probe-Aggregate (CVPR 2025); Let Samples Speak (CVPR 2025); ALIGN (AAAI 2025); Black Sheep (ICLR 2025) | rejected | full texts grepped: no medical experiment |
| 72 | Hao et al., AIRL, "Artifact-invariant representation learning for shortcut-robust histopathology image classification" (row in the 2026-12-02 microscopy table) | rejected | venue = Pattern Recognition Letters (vol. 211, 2027), not an A64 venue |
| 73 | "FLEX: knowledge-guided adaptation of pathology foundation models", Nature Communications 16:11485 (2025) | rejected | site-specific signatures (no location; ROI arms do not apply); TCGA WSI cohorts do not fit 31 GB |
| 74 | SCORE (arXiv 2605.13340v2); Müller & Berens (arXiv 2602.18502v1) | watch list | still preprints (no venue found 2026-12-03) |
| 75 | Echo-DM (ultrasound marker removal) | rejected (UNVERIFIED venue) | no venue or code found |

**P12b: no eligible target (A64).** Nothing registered, downloaded or run for P12b. Closest: CBDebug (ISIC trap sets; fails the
unstated-details limit) and APDG (dermoscopy artifacts as domains; no SD and > 3 unstated details).

## 2026-12-03, P12c (A65)

A65 + addendum (steps: 1 = seeds / SD not required; 2 = + 2024; 3 = + any peer-reviewed journal or main-track conference;
X-ray, peer review, artifact (not demographic) shortcut, TABLE number, open data that fits, ≤ 3 unstated details never loosened).
The search stops at the first step with an eligible paper.

### Step 1 (seeds / SD not required)

**Re-screen of rows rejected only for the seeds / SD rule:**

| # | paper | verdict (step 1) | reason (one line) |
|---|---|---|---|
| 32 | Pahde, Dreyer, Weber, Weckbecker, Anders, Wiegand, Samek, Lapuschkin, "Navigating Neural Space: Revisiting Concept Activation Vectors to Overcome Directional Divergence" (pattern-CAV), ICLR 2025 (arXiv 2202.03482v3, read in full; code github.com/frederikpahde/pattern-cav @ 4b6ac06, read, not run) | **ELIGIBLE (step 1) → chosen, then WITHDRAWN by the author (duplicates P7; A63-P12c withdrawn)** | Row 32's only failed eligibility rule was "one model per setting" (seeds / SD), loosened at step 1. Its other notes are not eligibility rules: (i) "ISIC real columns barely move" holds for the *real* (band-aid) column, but the *controlled* ISIC column (timestamp shortcut) separates methods well beyond 0.05 (biased accuracy VGG-16 0.28 → 0.69, EfficientNet-B0 0.55 → 0.72); (ii) "same RR-ClArC family as P2 / P7" — A63 excludes those papers, not the method family; (iii) the Bone Age column is X-ray and is not used. **Decision recorded for the author** (can be overruled). |
| 57 | Yang et al., CVPR 2026 | rejected (step 1) | also hand-made cleansed images and a non-rebuildable data setting |
| 59 | APDG, MICCAI 2026 | rejected (step 1) | also > 3 unstated details |

**New search at step 1:** the P12b search (above) covers the same window and venues; it found no further paper rejected only for
seeds / SD. Steps 2 and 3 are not opened (A65: stop at the first step with an eligible paper).

### Scorecard — #32 pattern-CAV, ISIC 2019 controlled ("timestamp" Clever-Hans artifact), RR-ClArC with pattern-CAV
- **Target cells:** Table 1 / Table 8 (controlled ISIC 2019, 8 classes, test = 10 % of the 25,331 images, accuracy on the
  **biased** test set where the timestamp is inserted into every test image): RR-ClArC (Pattern) **VGG-16 0.69, EfficientNet-B0
  0.72** (Table 1 and 8), **ResNet-18 0.66** (Table 8); Vanilla (benchmark check) 0.28 / 0.55 / 0.43, clean 0.82 / 0.87 / 0.84.
  One model per cell; the ± of Table 8 (0.01) are test-sample standard errors, not seeds.
- **Relevance 4:** a localized artifact (a date-time string drawn near one of the four image corners, `insert_artifact_ch_time`,
  20-px padding, ±3° rotation) in 1 % of MEL training images — the outside-ROI case of the thesis; RR-ClArC uses the artifact
  labels (which training images carry it) → arms a, b, d are information-matched (A45); arm c reported.
- **Reproducibility risk 4 (low-moderate):** training + correction + evaluation code released; **the trained Vanilla models for
  this benchmark are released** (Google Drive folder in the README: `checkpoint_{vgg16,resnet18,efficientnet_b0}_isic_attacked_ch_time.pth`,
  2024-02-02), so only the 10-epoch correction is re-run, as in P7 (same code lineage, reproduced on all three architectures; P7's
  `signal` CAV is the pattern-CAV). Code ≠ paper: training generator `p_artifact 0.0` and 150 epochs vs the paper's 1 % and 300
  (irrelevant: released checkpoints); correction lr in code (ResNet-18 SGD 5e-4, EfficientNet-B0 Adam 1e-4) vs the paper's
  "initial training LR / 10" (5e-5 for both; paper wins); λ generator grid {1e5} vs Table 7's selected λ (paper wins); layer
  "one of the last three Conv layers" (unstated). No issues, no forks, no reproduction found.
- **Venue 5** (ICLR 2025). **Benchmark fit 4:** ISIC 2019 (CC BY-NC, S3 links in the README, ≈ 9.1 GB) fits 31 GB; lesion ROIs by
  the A39 recipe need HAM10000 and ISIC 2018 Task 1 masks (small). **Compute 5:** corrections only (10 epochs × 3 architectures ×
  5 runs) + arms. **Labels:** artifact labels (no oracle information beyond what arms a, b, d use; A65 ranking addition satisfied).

## 2026-12-03, P12d (A66)

Screen by the P12d machine under A66: **no released training code for the targeted table** (re-implementation from the paper;
a model file or partial code may be used); seeds / SD not required; 2024+; any peer-reviewed journal or main-track conference
(no workshops, no preprints); **never loosened:** non-X-ray, artifact / acquisition shortcut (not demographic), a TABLE number,
open data that fit (≈ 31 GB free), **≤ 3 unstated details that could move the target (counted below, "U = n")**; near-duplicates
of P1–P11, A63-P12 and A63-P12c excluded. ≈ 1.1 h of machine time (16:22–17:30 UTC). Sources: the re-screen below; OpenAlex,
84 queries (6 shortcut / spurious / artifact / Clever-Hans / confounding terms × 14 modalities: dermoscopy, skin lesion,
ultrasound, endoscopy, colonoscopy, histopathology, whole-slide image, OCT, fundus, retina, MRI, CT, echocardiography), 2024+,
3,398 works (1 query failed), titles filtered to non-preprint, non-X-ray shortcut / artifact / debiasing works (85 kept, read);
Semantic Scholar bulk search (33 of 50 queries completed under HTTP 429; 11 further titles not in OpenAlex); the CVPR 2026
open-access index; targeted web searches per modality (dermoscopy rulers / ink, ultrasound calipers / markers, histopathology pen
marks, fundus / OCT / endoscopy overlays).

**Re-screen of rows rejected only for missing code or for a rule A65 loosened:**

| # | paper | code | U | verdict (A66) | reason (one line) |
|---|---|---|---|---|---|
| 59 | APDG, Jia et al., MICCAI 2026 | none | **≥ 8** | rejected | unstated: λ (Eq. 9), β (Eq. 7), τ (Eq. 10), validation split, "standard" augmentation, mask-MLP width, how the invariant and domain branches combine at inference, assignment of multi-artifact images to the 5 domains; Derm7pt (2 of 4 test columns) has no open licence |
| 58 | CBDebug, Enouen & Galhotra, ICLR 2026 (ISIC row) | non-medical only | **≥ 4** | rejected | unstated: the ISIC concepts removed by GPT-3.5-turbo (and its ISIC task prompt), the 3 seeds ↔ 5 trap splits mapping, CAV vs BioMedCLIP text concept vectors, the ISIC concept images used for Mixup; the LLM step is not deterministic |
| 13r | ASM, Kuhn et al., ICCV 2025 | notebook only (no training) | **≥ 5** | rejected | unstated: the 2 × 2,000 ISIC images, the 10 synthetic malignant-with-bandage training images, the hand-made GIMP test set (no rule), Optuna-chosen fine-tuning settings, KNN k / M / λ1–3 |
| 57 | Yang et al., CVPR 2026 (Table 6, ISIC) | none | **≥ 3 + data** | rejected | hand-made cleansed images (not released), Rieger ISIC setting not rebuildable (row 41), class/sample counts of the edit set; data not obtainable as specified |
| 17 | Boland, Tsaftaris, Dahdouh, MELBA 2025 (ISIC 2017, Table 3, ResNet-18) | none | **≥ 6** | rejected | unstated: synthetic square size / colour / coordinates, the benign down-sampling draw, the 5-fold assignment and seed, ImageNet pre-training, batch size, KD temperature and per-layer α_i (probe schedule also unclear); CheXpert columns are X-ray |
| 72 | AIRL, Hao, Cai, Yang, Zhao, Liu, "Artifact-invariant representation learning for shortcut-robust histopathology image classification", Pattern Recognition Letters 2026 (doi 10.1016/j.patrec.2026.10.034; SSRN 6985085) | none found | **not countable** | rejected (UNVERIFIED) | venue now admissible; NCT-CRC-HE-100K (open) with synthetic multi-severity artifacts; reported severe-artifact balanced accuracy ERM 0.657 ± 0.047 → AIRL 0.934 ± 0.009 (from a citing page). **Full text unreachable from this machine** (SSRN closes the connection; ScienceDirect serves a bot wall; closed access), so the unstated details cannot be counted. Closest lead: re-screen if the author supplies the PDF |
| 37 | Pewton et al., "Dermoscopic dark corner artifacts removal: Friend or foe?", Computer Methods and Programs in Biomedicine 244:107986 (2024) | released (mmu-dermatology-research/dca_artifact_removal: modules, notebooks, split CSVs) | – | excluded | A66: training code released (row 37's "code not found" is corrected) |
| 41, 42, 35, 38 | R4 (TMLR 2025), TDA (AMCS 2025), PruSC (TMLR 2025), Jin & Ghassemi (CHIL 2025) | released | – | excluded | A66: training code released |
| 16b | MaskMedPaint, ML4H 2024 Findings | partial notebooks | **≥ 3** | rejected | Findings = non-archival track (not main track); ISIC splits unreleased, Stable-Diffusion fine-tuning settings and mask sources unstated |
| 27 | GRASP-PsONet, MICCAI 2025 | none | – | rejected | psoriasis data not public |
| 56, 50 | Asaad et al. (EurIPS-W 2025); LCRReg (ICCVW 2025) | – | – | rejected | workshops |
| 74, 19 | SCORE (arXiv 2605.13340v2); Müller & Berens (arXiv 2602.18502) | – | – | rejected | preprints |
| 52 | CGP, "Causally Guided Gaussian Perturbations …" (arXiv 2509.26027) | – | – | rejected | preprint; Camelyon17 hospital shift |

**New papers (2024+, any peer-reviewed venue):**

| # | paper | code | U | verdict (A66) | reason (one line) |
|---|---|---|---|---|---|
| 76 | CUDE, "Causal Uncertainty-Decomposed Ensemble Learning for Confounding-Aware Skin Cancer Detection in Dermoscopic Images", Diagnostics 16 (2026) | released (drfaheem-007/CUDE_Git_Package: train_experts / train_fusion / train_svae) | – | excluded | A66: training code released |
| 77 | BMR-Restormer, ultrasound marker removal, Computer Methods and Programs in Biomedicine (2026) | – | – | rejected | internal (non-public) data; target is restoration quality, classification is a side demonstration |
| 78 | "Causal debiasing for unknown bias in histopathology — a colon cancer use case", PLoS ONE 2024 | released | – | excluded | survival prediction on private multi-site data; code released |
| 79 | "Debiasing Ultrasound Video Learning via Motion-Aware State-Space Modeling" (listed as CVPR 2026 by OpenAlex) | – | – | rejected (UNVERIFIED) | not in the CVPR 2026 main-track open-access index (workshop / Findings likely); no DOI |
| 80 | Elisha et al., "Concept-Guided Fine-Tuning: Steering ViTs away from Spurious Correlations …", CVPR 2026 | – | – | rejected | no medical experiment |
| 81 | "Shift happens: a fairness-oriented framework for medical classification under hidden bias", IJCARS 2026 | – | – | rejected (UNVERIFIED) | closed access, no abstract available; fairness framing |
| 82 | "Towards Bias-Free Teledermatology …" (ICCSIT 2025) | – | – | rejected | skin-tone (demographic) target; ISIC 2020 does not fit; federated partitions unstated |
| 83 | BackMix, MICCAI 2024 (echocardiography) | – | – | rejected | TMED needs an access agreement; WASE proprietary |
| 84 | Hospital-bias adversarial disentanglement for pathology FMs (MIDL 2026); language-mediated batch-effect embeddings (CVPR 2026 Findings); IAIC-MIL (JBHI 2026) | – | – | rejected | site / batch confounding in TCGA-scale WSI (does not fit; no artifact location; Findings track) |
| 85 | BOUND-U, "Boundary-Based Debiasing for Dermatological Diagnosis with Curvature-Aware Unlearning", CCIS 2026 | – | – | rejected (UNVERIFIED) | not opened; framing suggests demographic debiasing; venue is a CCIS conference volume |
| 86 | Analyses / audits, not mitigation methods: skull-stripping shortcuts (Insights into Imaging 2025), "risk of shortcutting" (Sci Rep 2024), shortcut estimation without external data (npj Digit Med 2024), deceptive bias in TCGA (PLOS Digit Health 2026), DermArtifactDB (Front Big Data 2026), visual-concept ranking of LMMs (PMLR 2026), thyroid case-level audit (BMC Med Imaging 2026), ISMRM 2025 abstracts | – | – | rejected | not a mitigation method with a target table (or conference abstract) |
| 87 | Demographic: "Drop the shortcuts" (EBioMedicine 2024), photoacoustic sex bias (IJCARS 2025), skin-colour confounding in photoacoustics (Nat Commun 2026), fairness-aware melanoma (IJISRT 2026) | – | – | rejected | demographic, not artifact / acquisition |

**P12d: no eligible target (A66).** No paper without released code is specified to ≤ 3 unstated details; the code-free
candidates that are specified best still leave ≥ 6 (Boland) or ≥ 8 (APDG) open. **Closest lead: AIRL (Pattern Recognition Letters
2026)** — admissible venue, open data, localized synthetic artifacts, no code found — whose full text could not be read from this
machine; it can be re-screened if the author supplies the PDF. Nothing is registered, downloaded or run for P12d.

### Correction to the P12d AIRL row (2026-12-03, from the author's copy of the paper; checked in this session)
AIRL (Hao, Cai, Yang, Zhao, Liu, *Pattern Recognition Letters* 211 (2027) 142–159, online 2 Nov 2026) **has released code**: the
paper's Code availability section points to github.com/tyut2018/AIRL (2 commits, 2026-05-27: `prepare_data.py`, `dataset.py`,
`train_airl.py`, `train_erm_baseline.py`, `train_baselines{,_ext}.py`, `eval_histoartifacts.py`). So it is **outside A66** (no-code
targets only). Further points for any later decision: the repository README names an earlier submission ("Submitted to
Computerized Medical Imaging and Graphics") and its data-preparation example builds a balanced 300 / 100 / 100-per-class subset,
whereas the paper uses an 80,000 / 10,000 / 10,000 class-stratified split (paper ≠ code); the published values are three-seed
means (seeds 42, 123, 456): severe-artifact balanced accuracy 0.9341 ± 0.0086 vs contaminated ERM 0.6570 ± 0.0470; AIRL trains
with oracle clean views and oracle artifact masks (information our arms do not use); NCT-CRC-HE-100K (Zenodo 1214456, CC BY 4.0)
is an ≈ 11.7 GB archive.

## 2026-12-03, P12e (A67)

A67 = A66 except that **up to 6 unstated details** are allowed, each fixable before any run by the A64 rule (code-base default, else
the most common default; never by trying values); a detail with **no** such default makes a paper ineligible whatever the count.
Re-rank of the P12d screen (≈ 0.3 h, 18:10–18:30 UTC). AIRL is out (released code, github.com/tyut2018/AIRL; author's correction
above). Every P12d candidate that failed A66 **only** on the unstated-detail count:

| # | paper | unstated details (fixable by the A64 rule?) | verdict (A67) |
|---|---|---|---|
| 17 | **Boland, Tsaftaris, Dahdouh, MELBA 2025** — target would be Table 3, ISIC 2017, ResNet-18, 100 % prevalence, **biased-test AUC: Ours 0.777 ± 0.024 (Square C) / 0.805 ± 0.016 (Square R)**; benchmark row ERM 0.600 / 0.612; 5-fold CV; official ISIC 2017 test (207 / 393) | (1) **synthetic square: size, colour / intensity, the fixed position (C) and the position distribution (R)** — no code base, no common default (data construction, shown only in Fig. 2) → **NOT fixable**; (2) share of test images carrying the square ("balanced across both classes") → 50 % per class (natural reading; fixable); (3) seeds of the benign down-sampling, the 20 % teacher subset and the 5 folds → 0 / sklearn defaults (fixable); (4) ImageNet pre-training → torchvision ImageNet weights (most common; fixable); (5) batch size → 32 (fixable); (6) KD per-layer weights α_i (and temperature) → 1 (fixable); (7) which layers carry probes (Fig. 4 shows 17 positions) → after every conv layer (partly fixable from the figure); (8) probe fine-tuning amount per epoch → one pass over the training split (common default; fixable); (9) whether ERM / the augmentation baselines train on the teacher's 20 % too (unstated; fixable only by choice) | **ineligible** — 9 > 6 and detail (1) has no A64 default |
| 59 | APDG, Jia et al., MICCAI 2026 | λ, β, τ (method-specific; no code base, no common default), validation split, "standard" augmentation, mask-MLP width, branch combination at inference, multi-artifact domain assignment (≥ 8) | **ineligible** — 8 > 6; λ, β, τ have no A64 default |
| 58 / 13r / 57 / 16b | CBDebug (ICLR 2026); ASM (ICCV 2025); Yang (CVPR 2026); MaskMedPaint (ML4H 2024 Findings) | unlisted LLM-chosen concept set (CBDebug); hand-made test images (ASM); hand-made cleansed images and a non-rebuildable Rieger split (Yang); unreleased ISIC splits + non-main-track Findings (MaskMedPaint) | **ineligible whatever the count** (A67: no default exists) |

**New search (only because nothing above qualifies):** the P12d search already covered the same population (no released code,
2024+, any peer-reviewed venue, non-X-ray, artifact shortcut); A67 changes only the count threshold, which matters only for
code-free papers whose details can be counted. The three code-free leads P12d could not open were re-checked: **BOUND-U** (CCIS 2026;
closed, no abstract anywhere; UNVERIFIED), **"Debiasing Ultrasound Video Learning via Motion-Aware State-Space Modeling"** (no
record found under that title outside one OpenAlex entry; not in the CVPR 2026 main-track index; UNVERIFIED), **"Shift happens"**
(IJCARS 2026; closed, no abstract; fairness framing; UNVERIFIED). None can be counted, so none qualifies.

**P12e: no eligible target (A67).** Nothing registered, downloaded, built or run for P12e.

## 2026-12-03, P13 (A68)

Target choice by the P13 machine under A68 (≈ 0.75 h, 18:36–19:25 UTC). Eligible = shortcut / artifact mitigation (not demographic),
2024–2026, A64 strong venue, ISIC data, a TABLE number for the method and a baseline, open data, test set constructible, method
inputs specifiable, not a near-duplicate; released code not required.

| candidate | verdict (A68) | reason |
|---|---|---|
| **APDG**, Jia et al., MICCAI 2026 (preferred first) | **not usable** | Data: training = ISIC 2019 + Bissoto's inferred artifacts (public); tests = Derm7pt-D, Derm7pt-C (need a registered account / agreement, which the machine may not accept), PH2, PAD-UFES-20 (CC BY 4.0). No supplement, no code. **Blocking:** A68's calibration set (15 % of the training data, "built exactly as the paper builds its test set") cannot reproduce APDG's test construction: its tests are *external* datasets never seen in training, so any calibration set cut from ISIC 2019 measures in-domain AUROC, which has no known relation to the published OOD numbers (PAD 87.55, PH2 93.28); tuning unstated details toward them on such a set would be meaningless. Open question to the author: accept a calibration set = one held-out ISIC 2019 source (e.g. MSK or BCN), not as A68 words it? |
| CPT, Phan, Wilson, Lei, "Controllable Prompt Tuning …", ICML 2024 (ISIC AUROC: ERM 36.4 ± 0.7, CPT 64.9 ± 1.2) | excluded | ISIC split 1,826 / 154 / 618 matches no public trap set (Bissoto / DISC = 1,822 / 259 / 772) and is not released (github.com/VietHoang1512/CPT holds only a README, "coming soon"); its ISIC baselines are copied from DISC, not run on its split |
| SLIM, Xuan et al., ECCV 2024 (ISIC colour patches) | excluded | needs human attention-correctness labels (120 images) — an input that cannot be specified; Rieger-type colour-patch data (row 41: not rebuildable); A63 screened list |
| TIE, Lu et al., ICLR 2025 (ISIC, zero-shot BioMedCLIP) | excluded | Rieger-type colour-patch groups (not rebuildable); A63 screened list |
| pattern-CAV (ICLR 2025) | excluded | near-duplicate of P7 (A63-P12c withdrawn) |
| CBDebug (ICLR 2026); ASM (ICCV 2025); Yang (CVPR 2026) | excluded | A68: LLM-chosen concept list; hand-made test images; hand-made cleansed images |
| PLDG (TMI 2025), EPVT (MICCAI 2023) | excluded | earlier targets (P6b, P6) |
| 2024 strong-venue citers of the ISIC shortcut benchmarks (MAVias, RaVL, ConBias, multi-objective spurious, concept-based ECCV 2024, GIC, ExMap, Decompose-and-Compose, CoBalT, Common-sense bias; full texts grepped) | rejected | no ISIC experiment |
| MICCAI 2024 skin titles (skin-tone fairness, XTranPrune, federated debiasing) | rejected | demographic / not artifact |


### Screen 2026-12-04 (after TIE was refused; rules: 2024+, strong venue, non-X-ray, reproduce -> beat -> location)
Sources: 2024+ citers of DISC / CPT / Bissoto 2020 (Semantic Scholar, 246 works) plus web search.
| paper | verdict | reason |
|---|---|---|
| SCORE, Le et al., AAAI-27 (arXiv 2605.13340, "Accepted at AAAI-27" 2026-12-02) | closest; not eligible as is | ISIC = Rieger CDEP colour-patch set (5 runs; SCORE WGA 79.9 +- 2.5, ERM 34.4 +- 0.8). No code. Rieger's patch masks (Google Drive) now 404; the image list can't be pinned (today's archive with Rieger's rule = 19,759 benign / 4,494 malignant vs the paper's 17,881 / 2,513; SONIC = 9,251 vs 8,349 patched); the malignant-with-patch insertion rule is unstated |
| PruSC, TMLR 2025 | rejected | same Rieger data; the repo's `raw_val_4groups.csv` is unreleased |
| SLIM, ECCV 2024 | rejected | same Rieger data; no ISIC code; expert attention labels unreleased |
| Yang et al., CVPR 2026 | rejected | single numbers (no SD), hand-cleansed images unreleased, no code, Rieger data |
| LVLM-VA, CVPR 2026 | rejected | ISIC bandage set of ASM (baseline not reproduced in P14); ISIC results only as figure deltas; needs paid GPT-4o |
| DKT, IJCAI 2025 | rejected | no medical experiment |
| SAGE (arXiv 2609.01051) | watch list | DISC ISIC splits (AUROC 57.8 +- 3.3), but a preprint with no venue; code repo not public |
| BackMix, MICCAI 2024 | rejected | out-of-distribution test = proprietary WASE Normals; sector masks from proprietary software |
| Adaptive CBM (arXiv 2412.14097) | rejected | ICML 2024 workshop; Camelyon17 domain shift, not an artifact shortcut |
ISIC archive metadata (ordered by upload date) and the SONIC ID list are kept at /workspace/data/shared/isic_meta/.

### Dataset-anchored screen 2026-12-04 (author's suggestion)
2024+ citers of ISIC 2017 / 2018 (Codella), BCN20000, DDI, Bissoto 2019 / 2020, Bevan 2022, Nauta 2022, Rieger 2020, Cassidy 2022,
Winkler 2019, Pewton 2024 (Semantic Scholar; HAM10000 citation list failed to download): 3,418 works -> 230 on shortcut /
artifact mitigation -> about 40 in strong venues. No new eligible target. New rows: SWiFT (MELBA 2025), KnoBo (NeurIPS 2024),
the skin-tone channel-pruning paper (MICCAI 2024) and "Incorporating rather than eliminating" (MICCAI 2025) = fairness /
demographic confounds, not artifacts; SemanticLens (NMI 2025) and Clever Hans unsupervised (NMI 2024) = audits, not methods;
Lin et al. (MICCAI 2024) = segmentation centre-crop shortcut; Let Samples Speak (CVPR 2025), Key Patches (CVPR 2024), GD-ViG
(MICCAI 2024), CIPHER (MICCAI 2026) = no dermatology artifact experiment. All others were already screened.
| LVLM-VA, CVPR 2026 (re-check 2026-12-04) | skipped by the author | ISIC numbers exist (supp. Table 5: original 0.740 / 0.230; LVLM-VA 0.749 +- 0.020 / 0.446 +- 0.089, 7 seeds) and the P14 bandage builder could be reused, but it needs paid GPT-4o calls (~US$50-100); the author declined. Its limitation ('not always clear or spatially separable') stays citable. |

### Deeper artifact screen 2026-12-05 (author: artifacts natural or synthetic; outside the ROI is fine if it affects the ROI)
2024+ citers of MedMNIST-C, Bissoto 2022 DG, hair-mask dataset, DCA 2022/2024, Winkler 2021, Bevan 2022, ImageNet-C, AugMix
(4,627 works) + extended web search. SLIM (ECCV 2024) rejected by the author (simulated annotator). R4 (TMLR 2025): ERM SD 0.05
on unrebuildable Rieger data. KnoBo, SWiFT: demographic (not artifacts). CUDE (Diagnostics 2026): MDPI with 0 citations.
Hu et al. Skin-TTA (ISIC2019-C): preprint. Bender et al. (Information Fusion 2025): no ISIC. Remaining (workshop rule):
MedMNIST-C (MICCAI 2024 ADSMI workshop; dermatology artifacts on the lesion; public data/code) and Reactive Model Correction
(CVPR 2024 workshop; ISIC band-aids / rulers).

## 2026-12-15 — DermFM-Zero ("PanDerm-2"; arXiv 2602.10624, Feb 2026; weights redlessone/DermFM-Zero, CC BY-NC 4.0)

Vision-language model on a PanDerm ViT-L/16 image encoder + PubMedBERT text encoder; zero-shot results on 20 benchmarks; claims
sparse-autoencoder concepts reduce artifact-driven bias without retraining. **Not a target:** preprint (fails the strong-venue
rule); its published table is zero-shot (HAM 0.796 ACC, PAD 0.694 / Open 0.759 ACC, ISIC 2020, PH2, SNU, SD-128, Daffodil), not
comparable with a trained head. Only overlap with our runs: PAD-UFES-20, where v7L reached accuracy 0.704 on our patient-disjoint
split (345 images) — different split and setting, no claim. **Planned after P1 (author, 2026-12-15), to be registered before any
run:** exploratory E10 — v7L with DermFM-Zero's image encoder vs DermFM-Zero's linear probe (and its zero-shot score as a reference)
on the P1 BCN20000 lesion-disjoint folds and location test, PAD-UFES-20 and HAM10000; descriptive only unless the paper is
published in a strong venue first. Cite as related work in both papers.

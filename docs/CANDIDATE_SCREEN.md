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

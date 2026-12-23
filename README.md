# Where the Shortcut Sits

**Masking cannot remove what is inside the region of interest.** This repository contains everything behind the
manuscript prepared for BMC Medical Imaging, never submitted (`manuscript_bmc/manuscript.pdf`, Additional file 1
`manuscript_bmc/additional_file_1.pdf`): data preparation, pre-registered experiments, the audit of fourteen published
mitigation methods, statistics, figures and a backbone-agnostic tool. Earlier versions (`paper/`, `paper_neurips/`,
`report/`) are kept as archives and do not contain the audit or the final arm.

Main findings (numbers: 95 % hierarchical / crossed bootstrap CIs; full results `docs/REPLICATION_RESULTS.md`; overview
`docs/FINDINGS_OVERVIEW.md`):
- **Location law.** In four cohorts (dermoscopic hair, thyroid and ovarian sonographer calipers, capsule-endoscopy debris)
  ROI masking provided less protection when the artifact lay inside the ROI than outside it: the outside-versus-inside
  difference in its benefit was +0.15 to +0.38 reversed-test AUROC, all Holm-significant. Inside the ROI masking still
  helped in three cohorts, much less, and harmed with real hair.
- **Patient-level harm.** On the unaltered official TN3K test split masking changed overall AUROC by −0.004 but lowered
  sensitivity for malignant nodules carrying a caliper from 0.744 to 0.223.
- **Inside other papers' settings.** Moving the artifact into the lesion (or lungs) made masking collapse in CBDebug's
  trap sets (0.577 → 0.227), Pewton et al.'s setting (0.799 → 0.379) and SilverLining's benchmark (0.990 → 0.511); on
  CheXpert, where the drain lies inside the lungs, lung masking scored below the unmasked model (0.301 vs 0.387).
- **Audit of fourteen papers.** Six reproduced (three under documented metric variants), one only preliminarily, seven
  did not, including PLDG (IEEE TMI 2025) and SilverLining (WACV 2026) also as calibrated re-implementations; PanDerm's
  released BCN20000 split leaks lesions (90.4 % of test images).
- **What protects inside the ROI.** Within-class constraints: our class-conditional constraint improved on masking in
  every in-ROI trap (it did not dominate masking overall); the final arm (frozen encoder, lesion-masked and lesion-zoom
  views, within-class LEACE erasure) outperformed several recent methods on their own tests and location tests, showed no
  significant difference from PanDerm's probe on unseen PAD-UFES-20, and did not beat DCSM (MICCAI 2026 MLMI) or a
  whole-image trigger. Claims marked with an asterisk in the manuscript carry the author's statement there.
- **Theory.** A linear-Gaussian model fitted only to each model's clean and correlated AUROC matches held-out
  reversed-test AUROC (MAE 0.039) and explains when in-ROI masking harms (`docs/THEORY.md`).

## Install
```bash
git clone https://github.com/hossam1999/Where_shortcut_sits && cd Where_shortcut_sits
pip install -r requirements.txt && pip install -e .
export WTSS_DATA=/path/with/350GB     # downloads, caches, features
export HF_TOKEN=...                   # gated models: DermLIP (redlessone/DermLIP_PanDerm-base-w-PubMed-256), MedSigLIP
export KAGGLE_API_TOKEN=...           # Kaggle datasets; accept the RANZCR-CLiP competition rules on kaggle.com first
```
Keep tokens in a `chmod 600` file that you `source`; never commit them. Optional: `tectonic` to build the PDFs.

## Data (all public; licences in `docs/DATA.md`)
| Cohort | Source | Download |
|---|---|---|
| ISIC 2018 / 2019, HAM10000 masks | ISIC archive (CC BY-NC), Harvard Dataverse | `scripts/data/download_data.sh` |
| ISIC 2019 artifact masks | Wegley et al. 2026, doi:10.71674/man1-qa33 | `download_data.sh` |
| NIH ChestX-ray14 + NEATX drains | NIH (HF mirror), zenodo 14944064 | `download_data.sh` |
| RANZCR-CLiP devices | Kaggle competition | `scripts/data/download_extra.sh` |
| TN3K + TNCD labels (thyroid) | TRFE-Net / ACL repos (Google Drive archive, verified) | `download_extra.sh` |
| MMOTU OTU_2d (ovary) | Kaggle, CC BY 4.0 | `download_extra.sh` |
| SEE-AI (capsule) + expert contamination masks | Kaggle CC BY 4.0; figshare 27645021 | `download_extra.sh` |

## Reproduce everything
```bash
make data data_extra     # downloads + preparation (lesion U-Nets, pHash groups, lung masks, detectors, caches)
make verify              # pilot CIs recomputed from archived predictions
make synthetic isic2019  # dermoscopy: controlled rulers, real hair (author spec E13/E15)
make thyroid ovary capsule cxr drain
make natural finetune sensitivity lama baselines
make analysis            # SUMMARY, Holm-corrected primary claims, cross-cohort tables, theory check, figures
make paper               # LaTeX tables + paper/main.pdf, paper/supplement.pdf
make test
make review2     # second-review analyses (rebuild, matched traps, transplant, operating points, fine-tuned hair)
```
Runtime on 1× RTX 3090 (24 GB), 8 CPU cores, 31 GB RAM: about 2 days end to end, dominated by feature extraction
and fine-tuning. Run heavy targets **one at a time** (two concurrent DataLoader-heavy jobs fit in 31 GB, three do not).
Every method is deterministic given seed and features: the per-dataset `*_universal` run contains all arms; the
analysis scripts fall back to it when a historical per-ablation folder is absent (identical predictions, verified).

## Results you will get
- `manuscript_bmc/` — an earlier manuscript and Additional file 1 (never submitted); `FINAL_SUBMISSION_CHECK.md` lists the
  open author items.
- `docs/REPLICATION_RESULTS.md` — the audit: summary table for all fourteen papers, then one section per paper (gate,
  comparison, location test, files); `results/replication/<paper>/` holds the per-image scores and tables;
  `results/replication/GATES_TOLERANCE.md` the unrounded reproduction gaps.
- `docs/PREREGISTRATION_REPLICATION.md` — audit registrations and amendments A1–A70; `docs/CANDIDATE_SCREEN.md` — every
  paper screened and why it was or was not audited; `docs/V7L_ENCODER_FOLLOWUP.md` — the final arm on competitors' encoders.
- `results/SUMMARY.md` — pilot replication (73/88 numbers matched; 12 same sign and significance; 3 differ).
- `results/PRIMARY_CLAIMS.md` — Holm-corrected primary family (12/16 supported).
- `results/CROSS_COHORT.md`, `paper/tables/main_inroi.tex` — every arm × cohort × backbone.
- `docs/PREREGISTRATION_*.md` — each experiment's registration **and** its results section (supported / not).
- `paper/figures/` — dose–response, forest plot, theory (simulation and real-encoder test), examples.
- `results/scale/scale_compare.csv` — DINOv2 ViT-S/B/L: location law 9/9, protected U-MtE > mask on thyroid/ovary at
  every size; larger models exploit in-ROI calipers more.
- `results/ablation_umte/summary.csv` — U-MtE rank ablation (thyroid +0.18 to +0.22 for ≥ 16 erased directions).
- `docs/PREREGISTRATION_FT_ERASE.md` — U-MtE applied after full fine-tuning does not help (+0.004).
- `results/leakage/embedding_groups_compare.csv` — primary contrasts under stricter embedding-based leakage groups
  (11/12 unchanged).
- `results/natural/clinical_metrics.csv`, `paper/tables/natural_clinical.tex` — AUPRC, Brier, ECE, sensitivity /
  specificity on the unaltered test sets.
- `paper/main.pdf`, `paper_neurips/main.pdf` — earlier versions (journal draft of November 2026; U-MtE-centred NeurIPS
  format), archived; `manuscript_bmc/` is the current manuscript.
- `report/full/full_report.pdf` — **complete standalone research record** (pilot → earlier manuscript, Stages 0–17, updated December 2026): every stage's design,
  data, seeds, leakage assessment, results, figures, real images, conclusions, the external review, and every
  pre-registration/audit document verbatim (`make report_full`).
- `report/report.pdf` — plain-language project report with real example images of every dataset and all plots; its
  replication chapter is updated to December 2026.

## Use the methods on your own data (any backbone, any artifact)
**U-MtE** (images + ROI masks only):
```bash
python -m wtss.umte fit   --backbone dino518 --images "train/*.png" --rois train_rois/ --out umte.pt
python -m wtss.umte embed --model umte.pt --images "test/*.png" --rois test_rois/ --out test_feats.npz
```
Python: `UMtE(backbone).fit(imgs, rois[, y=..., artifact_free=...])` → `.transform(imgs, rois)` → any head
(`UMtE.fit_head(Z, y, artifact=a)` for the group-balanced variant). Backbones: `dino518`, `dermlip224`, `raddino518`,
`medsiglip448`, `convnext384`, or any `wtss.backbones.Backend`. Reproduces the experimental features exactly.

**SLAS** (few-shot patch-token artifact localisation; annotate ~5–50 images of any artifact):
```bash
python -m wtss.slas fit   --backbone dinov2 --images "ann/*.jpg" --masks ann_masks/ --out probe.pt
python -m wtss.slas embed --probe probe.pt --images "test/*.jpg" --rois test_rois/ --out feats.npz
```

## Layout
```
src/wtss/
  stats.py            hierarchical paired bootstrap (+ p-values), crossover test
  synthetic.py        controlled artifacts (ruler, tube, caliper, debris), generic overlay library, placements
  heads.py            ERM, balanced, DFR, GroupDRO, JTT, LEACE, SPLINCE, prevalence calibration, pseudo-groups
  methods/insertion.py  insertion-pair subspace erasure (I2E / U-MtE), disease protection
  umte.py, slas.py    public tools
  backbones.py        DINOv2, DermLIP, RAD-DINO, MedSigLIP, ConvNeXt
  data/               ISIC 2018/2019, thyroid & ovary (caliper detector us_markers.py), capsule, CXR
  experiments/        synthetic sweeps, real/spec traps, fine-tuning
scripts/              data preparation, run_* entry points, analysis/, verify/, make_* (tables, figures)
docs/                 pre-registrations + results, statistical plan, theory, audits, sensitivity, related work
paper/                main.tex, supplement.tex, sections/, tables/ (generated), figures/ (generated)
```
The original pilot folders (`isic_pcam_code_results/`) are superseded; the pilot's numbers are reproduced by
`make verify` and `scripts/make_summary.py` (author specification: `docs/REPLICATION_SPEC.md`).

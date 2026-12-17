# PAD-UFES-20 class-label audit (engineering correction, 2026-12-17; no registration change)

**Error:** `scripts/replication/final/padgroup.py` hard-coded `CLS = ["ACK","BCC","MEL","NEV","SCC","SEK"]` (alphabetical). The E7 /
DermFM-Zero LP PAD labels are encoded **0 NEV, 1 BCC, 2 ACK, 3 SEK, 4 SCC, 5 MEL**.
- **How the right map was derived:** `padgroup.pad_classes()` joins the E7 image ids with PAD-UFES-20 `metadata.csv` (`diagnostic`). It
  asserts the map is one-to-one, the class counts equal metadata.csv (244 / 845 / 730 / 235 / 192 / 52) and the order is NEV, BCC, ACK,
  SEK, SCC, MEL.
- **What the wrong names did:** in the first push (08dda8a), the columns `recall_/support_` ACK, MEL, NEV and SEK showed NEV, ACK, SEK
  and MEL respectively. BCC and SCC were right by coincidence (same index in both lists).
- **Not affected:** accuracy, W-F1, macro-F1, balanced accuracy, every comparison, bootstrap and p. None depends on class names, and
  the code asserts that the rebuilt values are identical.

## Audit

| Report | Per-class PAD output? | Affected? | Action |
|---|---|---|---|
| `results/final/padgroup_vfimgpd_metrics.csv` (A73 am. 6 item 2) | yes, named recall / support | **yes** | **Corrected** from the saved predictions (`padgroup.py fix_metrics`). No refit, no rescore, scoring markers untouched. Overall metrics and `padgroup_vfimgpd.csv` asserted identical. |
| `results/final/padgroup_vfimgpd.csv`, `.json`, `_scores.csv.gz` | no (overall metrics; scores keyed p0–p5) | no | none |
| P27, `results/replication/padufes/own_*` (`p27_padufes/evaluate.py`) | own_scores columns `v7L_<cls>` / `probe_<cls>` | no | P27 builds its own labels from `metadata.diagnostic` with the same alphabetical list (`evaluate.py:15`), so indices and names agree. `own_comparison.csv` / `own_verdict.json` have no per-class values. |
| `docs/V19_RESULTS.md` "PAD per-class recall, v19 vs Open" | yes | no | Headed NEV, BCC, ACK, SEK, SCC, MEL (the correct order). Values checked against `results/v19/context.csv` recall_0–5: they match. |
| `results/v13`, `v14`, `v16`, `v19` context CSVs | recall_0 … recall_6 (integer indices, no names) | no | none |
| `results/v20/STATUS.md` error analysis ("SCC 108 / 154 wrong, mostly called BCC (72) or ACK (36)") | yes, in text | no | Re-checked from the saved v17 grouped out-of-fold predictions (`V17_C1.0_grouped.npy`, 1,489 correct = the v20 base). SCC (label 4) 112 / 154 wrong, predicted label 1 (BCC) 75 and label 2 (ACK) 37; consistent with the correct map. Under the wrong list label 2 would read "MEL". |
| `scripts/replication/v17/v21spec.py` (ACK / BCC / SCC = labels 2 / 1 / 4) | specialist classes | no | correct map |
| A73 Step 1a / 1b PAD rows, Amendment 3 PAD rows (DermLIP PAD, PanDerm PAD), PAD location E5 rows, ablation (am. 7 / 12), E9 budget | no per-class output (accuracy / W-F1 / balanced accuracy / AUROC) | no | none |
| `results/v7l_p1/e1_*`, `e4_strata.csv` | per-class by integer index | no (BCN20000, not PAD) | none |
| `docs/VF_IMG_RESULTS.md` | not yet written | n/a | Built from the corrected file, with the correction note in its PAD section |

## Corrected per-class recall, patient-separated PAD folds (all 2,298 images; out-of-fold)

| Method | NEV (244) | BCC (845) | ACK (730) | SEK (235) | SCC (192) | MEL (52) |
|---|---|---|---|---|---|---|
| vF-img-PD | 0.791 | 0.859 | 0.823 | 0.736 | **0.146** | **0.462** |
| PanDerm-L probe | 0.754 | 0.807 | 0.790 | 0.715 | 0.245 | 0.558 |
| DermLIP ViT-B/16 probe | 0.746 | 0.820 | 0.797 | 0.770 | 0.224 | 0.500 |
| DermLIP PanDerm-B probe | 0.746 | 0.780 | 0.795 | 0.655 | 0.271 | 0.577 |

Without the 32 byte-identical images, vF-img-PD: SCC 0.153, MEL 0.462; PanDerm-L probe: SCC 0.257, MEL 0.558.
vF-img-PD's accuracy gain comes from the common classes (NEV / BCC / ACK). It has **lower recall than all three probes on SCC and
melanoma**, the two malignant minority classes.

## Correction note for the PAD section of docs/VF_IMG_RESULTS.md
> **Correction (2026-12-17).** In the first push of the patient-separated PAD results (commit 08dda8a), the per-class recall / support
> columns carried the wrong class names: an alphabetical list was used for labels encoded NEV, BCC, ACK, SEK, SCC, MEL. Overall
> metrics and all comparisons were unaffected. The per-class columns were rebuilt from the saved predictions (no refit). Corrected
> recall for vF-img-PD vs the PanDerm-L / DermLIP ViT-B/16 / DermLIP PanDerm-B probes:
> - melanoma: 0.462 vs 0.558 / 0.500 / 0.577;
> - SCC: 0.146 vs 0.245 / 0.224 / 0.271;
> - BCC: 0.859 vs 0.807 / 0.820 / 0.780;
> - ACK: 0.823 vs 0.790 / 0.797 / 0.795;
> - NEV: 0.791 vs 0.754 / 0.746 / 0.746;
> - SEK: 0.736 vs 0.715 / 0.770 / 0.655.
>
> See `results/final/pad_label_audit.md`.

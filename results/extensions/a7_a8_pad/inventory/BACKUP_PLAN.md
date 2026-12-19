# Private-backup plan (A73 am. 17 extension machine)

Generated 2026-12-19 08:12 UTC by `backup_manifest.py` from the private inventory. **Nothing has been uploaded.** `/workspace` is not a persistent volume: everything below is lost if the instance is destroyed, except what is already on the git branch (code, frozen choices, aggregate results, per-image score files allowed by the rules). The per-file list with SHA-1 and recovery note is private (`/workspace/data/extensions/a7_a8_pad/backup_manifest_full.csv`).

| tier | group | files | GB | recovery |
|---|---|---|---|---|
| 1 indispensable (back up first) | extension per-image predictions and P4 statistics inputs | 15 | 0.017 | Refitting reproduces them only by rerunning the frozen fits; keep the originals (regen.py / p4.regen_evlog verify them against the tables). |
| 1 indispensable (back up first) | extension provenance (hash list, re-open log, environment, image listing, manifests) | 6 | 0.001 | Rebuilt by inventory.py only while the same files exist; keep as the record of what existed. |
| 1 indispensable (back up first) | extension score records (per-unit checkpoints, one-time markers, lane state) | 614 | 0.008 | Not regenerable without refitting (and the one-time markers are the evidence that each test set was scored once). Restore to the same paths. |
| 1 indispensable (back up first) | main-project saved per-image predictions (references for the extension) | 89 | 0.007 | Saved test predictions of the registered main-project runs (official probes, ablation scores); not regenerable without refitting. |
| 1 indispensable (back up first) | split manifests, tables and placements (cohort definitions) | 148 | 0.028 | Small; define every cohort and split. Regenerable from the split scripts and raw tables, but keep them as the frozen record. |
| 2 expensive to regenerate | feature caches and fitted heads (GPU hours to regenerate) | 364 | 64.533 | Regenerable from the raw images and the pretrained weights with the repository's extraction scripts (GPU; hours per dataset). |
| 2 expensive to regenerate | lesion masks | 11 | 5.108 | Regenerable with the lesion U-Net (shared/lesion_unet) from the raw images (GPU). |
| 3 re-obtainable from source | pretrained encoder / segmenter weights | 97 | 14.307 | Re-download from the official model sources with the author's own account where a licence applies (never accepted by the agent). |
| 3 re-obtainable from source | raw dataset archives and source files | 25 | 18.69 | Re-download from each dataset's official source (some need the author's account / licence acceptance). |
| 3 re-obtainable from source | raw images | 210492 | 57.901 | Re-download from each dataset's official source (some need the author's account / licence acceptance); check against the per-folder listing hashes. |
| 4 cheap / scratch | logs, scratch and other derived files | 554 | 0.84 | Cheap to regenerate or not needed for any result. |

Cumulative size if backed up in tier order: tier 1-1: 0.06 GB; tier 1-2: 69.70 GB; tier 1-3: 160.60 GB; tier 1-4: 161.44 GB.

## Recovery instructions

1. Tier 1 is the minimum: restore it to the same paths under `/workspace/data/` before any regeneration check. It holds every per-unit checkpoint, one-time score marker, per-image prediction and the saved P4 statistics inputs; `regen.py <study>` and `p4.regen_evlog(<name>)` then rebuild every aggregate table bitwise without a fit, and `inventory.py` re-verifies the SHA-1 of each restored file.
2. Tier 2 is regenerated (GPU) by the repository's extraction scripts from tier 3 inputs; compare with the SHA-1 in the private manifest (GPU nondeterminism may change low-order bits of features; scored results are defined by the tier-1 predictions, not by re-extracted features).
3. Tier 3 is re-downloaded from the official sources by the author (accounts, licences and tokens are the author's; the agent never accepts one).
4. Tier 4 is not needed for any reported number.

Destination: none is authorized yet. A copy must stay private (patient-level predictions and image identifiers), e.g. an encrypted volume or bucket under the author's control. The author decides whether and where.

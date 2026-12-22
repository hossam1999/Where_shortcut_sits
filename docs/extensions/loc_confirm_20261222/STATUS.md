# Status (append-only, UTC)
- 2026-12-21 22:56 — Registered. Nothing rendered, fitted or scored.
- 2026-12-22 12:34 — Step 0, inventory (new machine; nothing from the earlier one).
  - Machine: RTX 5060 Ti 16 GB (driver 595.104.02), 12 CPU cores allocated (48 visible), 60 GiB container RAM limit, 67 GB disk free after downloads,
    US$0.1268/h plus US$0.0533/GB of traffic; started 12:03. Push to the branch works.
  - Versions: Python 3.12.16, torch 2.11.0+cu128, torchvision 0.26.0+cu128, timm 1.0.30, scikit-learn 1.9.1, numpy 2.5.2, scipy 1.18.1, pandas 3.0.6, Pillow 12.3.0,
    OpenCV 5.0.0, segmentation-models-pytorch 0.6.0. PanDerm code at fd7a807.
  - PanDerm-L weights: sha256 23405e92f853c6f7ac9da80ccf4cfde84d4feb22cd9d7b98c7e850e3875554b2, the file recorded for earlier runs.
  - Archives (PanDerm's public Drive links, no login): HIBA.zip 534,083,166 bytes; MSKCC.zip 6,600,405,839 bytes, sha256
    d61f400272614af03714e25c4b85b00190b7d112d0cd46a28e7050cb0d8a0839. Rows: HIBA 1,635, MSKCC 8,984.
  - GPU against CPU, one PanDerm-L batch (12 images, 8 views): largest absolute difference 1.22e-4 (W blocks, largest value 403) and 1.34e-5 (CLS / mean-patch pooling,
    largest value 20.5); relative 3.0e-7 and 6.5e-7. Both are below the float16 storage step.
  - Lesion U-Net: file not supplied, so it must be retrained. The HAM10000 masks it needs come from Harvard Dataverse (doi:10.7910/DVN/DBW86T), whose API has answered
    404 / 504 since 12:19. Retried every minute. No other source used.
  - HAM images for the retraining: the ISIC 2018 Task 3 archive holds all 10,015 with the same CRC-32 and size as in the ISIC 2019 archive the script names (checked from
    the two zip directories), so the smaller archive can be used.
- 2026-12-22 12:34 — Step 1, code and tests. 34 synthetic tests pass (`tests/extensions/loc_confirm/`). Parity with PAD-UFES-20 (protocol §6.1): **not possible here**, the PAD
  features do not exist on this machine; the study relies on the tests, as the protocol allows.
- 2026-12-22 12:34 — Step 2, exclusions (images / melanomas / groups). The ISIC overlap was asserted before any exclusion: MSKCC 1,726 and 1,907, HIBA 0 and 0.
  The ISIC 2018 Task 1/2 IDs are the 2,594 file names of the official Task 1-2 image archive; the ISIC 2019 IDs come from the repository's flag file.
  - HIBA: released 1,635 / 261 / 628 (626 groups after merging groups that share a byte-identical file); dermoscopic only 1,280 / 196 / 587 (removed: "clinical: overview" 349,
    "clinical: close-up" 6); earlier ISIC data 1,280; copies with different labels 1,280; byte-identical copies 1,278 / 196 / 587.
  - MSKCC: released 8,984 / 2,858 / 5,551 (no merge); dermoscopic only 8,984; earlier ISIC data 7,076 / 2,459 / 3,951; copies with different labels 7,074 / 2,458 / 3,951;
    byte-identical copies 7,064 / 2,455 / 3,951. 3,522 released images have no `patient_id` and are their own group.
  - No render, location feature, fit or score exists yet.
- 2026-12-22 12:40 — HAM10000 lesion masks: source and check, recorded before any training.
  - Source: Kaggle dataset `tschandl/ham10000-lesion-segmentations` (the dataset author's own; CC BY-NC 4.0; no acceptance prompt), approved by the author today, because Harvard
    Dataverse still answered 404 / 504. Downloaded 12:36 UTC with the author's token. `~/.kaggle/kaggle.json` does not exist on this machine; the same author's token in `/workspace/.env`
    was used. Archive 10,766,207 bytes, sha256 d202bafd346e4ce16477575e871bc574528a8d044a0fbf654910ed49224bec7b.
  - Against `results/extensions/a7_a8_pad/inventory/image_listing.csv`: files 10,015 = 10,015; bytes 10,965,060 = 10,965,060; `listing_sha1` **differs**
    (b95891487446a79c89b71d0ab131fd903c0323ac here).
  - File order explains the difference. `inventory.py` hashes "name, size" in raw directory order. `docs/DATA_MANIFEST.md` holds a second hash of the same folder in **sorted** order
    (SHA-256 346a3ee1…, 10,018 files, 11,655,513 bytes), and it is reproduced exactly with these 10,015 masks plus the earlier copy's three other files (the `__MACOSX` entry, identified
    from its own listing row; the 2-byte `.unzipped` marker; a metadata table of 690,218 bytes). Changing one mask size by one byte breaks the match. So every mask name and size equals the
    earlier copy. File contents were not hashed earlier and cannot be compared.
  - `HAM10000_metadata.csv` (also on Dataverse) is replaced by the committed table of the earlier training, `results/replication/epvt/arms/unet_split.csv` (image, lesion ID, original row
    order). Its lesion IDs equal ISIC's official Task 3 lesion table for 10,015 of 10,015 images. The trainer uses only these two columns.
- 2026-12-22 12:52 — U-Net stop rule, recorded while the retraining is still running (after epoch 1 or later of 25): if the final held-out Dice is below 0.93 (earlier training: 0.942), the run stops
  and the author is asked. No mask, render, study fit or score exists yet. Correction: the entry marked 12:40 was written at 12:37.
- 2026-12-22 12:55 — Protocol addendum 1 (lesion IDs) applied and pushed before any fit; counts there. Folds after it (images / melanomas / groups):
  HIBA 257/40/113, 256/39/120, 255/39/121, 255/39/116, 255/39/117 (unchanged); MSKCC 1,414/491/778, 1,416/493/788, 1,412/491/786, 1,411/490/803, 1,411/490/793.
  The support rule is evaluated after the placements. 36 synthetic tests pass (2 new: lesion merging and crossing counts). Fit timings were taken on random numbers only.
- 2026-12-22 13:20 — Lesion U-Net: **a retrained copy**, not the earlier file. `scripts/data/train_lesion_unet.py` unchanged (25 epochs, 384 px, seed 0), split identical to
  `results/replication/epvt/arms/unet_split.csv` (12,609 images, 1,253 held out). Held-out Dice mean 0.9421, median 0.9649, HAM 0.9516, ISIC 2018 0.9051 (earlier training: 0.9419 / 0.9648 /
  0.9518 / 0.9034). The 0.93 stop rule does not trigger. sha256 e382ae8c7bf45d094f7c44a48c57cc5f65c9004e24e3375f7c0f5eda2d48626c.

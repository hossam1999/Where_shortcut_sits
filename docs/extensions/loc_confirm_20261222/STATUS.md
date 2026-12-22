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
- 2026-12-22 13:25 — Step 2, masks, placements, support and render audit (no fit, no score).
  - **HIBA**: empty lesion masks 0; no feasible outside place 11, no feasible inside place 48 (may overlap). Usable: 1,219 images, 193 melanomas, 581 groups; 0 without a patient ID (0 without either ID). Marked test images 971 (20 melanomas).
    Support rule: melanomas per test fold [38, 39, 39, 38, 39], minimum 15: met. Render audit: 4,380 renders, changed pixels outside the footprint: 0. Masked input differs between clean and disc-outside for 2 of 971 marked test images.
    sha256: fold_assignment 2e02a0031c208f4432d2b76c09a3a8760cdc34157ef441316e562b33affd804c, eligible_images fb111a71009a61242dffab9cc167c7145145c66a38e979598caccdf3bf6810cf, masks224 8ba98b1d4354902ed5699ff39f5a7b708eb1c469a97b96a5ebd2075d4abbbfd3, placements 9382c823e105b8d44c7b0396989dd2a69f9d871c7d6e206fd11a393c1c31d967, assignment b8a0ca2a19f07659da25e451e11393219a8c82b374a8ff095985d0a6a2b4a679.
  - **MSKCC**: empty lesion masks 8; no feasible outside place 71, no feasible inside place 167 (may overlap). Usable: 6,818 images, 2,386 melanomas, 3,821 groups; 1,966 without a patient ID (1,058 without either ID). Marked test images 4,208 (251 melanomas).
    Support rule: melanomas per test fold [480, 485, 477, 475, 469], minimum 15: met. Render audit: 22,052 renders, changed pixels outside the footprint: 0. Masked input differs between clean and disc-outside for 2 of 4,208 marked test images.
    sha256: fold_assignment c7a044201a00565d5604a8737042903eb6bd6ccc2b7fac278e223bdbc7cf83d8, eligible_images 8479e1545a243b9df8a4e045f2e311c56bb83b60215d9b9df529b2e1853a7ef8, masks224 2e8f58f0baaa22faabcb803c9f88e0221fe615b9c3dc648f76c363ac7e0af0a2, placements e16a95e4d51f84b69d2fa1934153d7a87891392ed352fd5e863024e9f7337651, assignment 2f4606f82b9c185580d4f498931e3da60aee58751ac946446cc393a7144d5e89.
  - Two engineering crashes before any fit, both fixed: table rows could not be handed to the placement workers; an import check named a module that is only loaded later. No registered choice changed. Extraction smoke-tested on 25 HIBA images in a separate folder.
- 2026-12-22 13:42 — Step 2, HIBA features extracted (1,219 images; neutral versions 971 marked test images; 992 s).
  Masked view, clean vs disc outside, marked test images: input differs for 2 of 971 (0.21 %), features differ for 2; largest feature difference 0.05371 (largest clean feature 21.03); where the input is identical 0.
  sha256: `pd/HIBA_clean.npz` 8a9be58f6dea2fa296de663b55d0665d163c409318e8a8a8122fdd83615bccab, `pd/HIBA_inside.npz` f98352c25b773fbd04cd8d4135f27599cb9cb38c79961c2e893cb32ee2ce8484, `pd/HIBA_outside.npz` 4860eb56f94ab0a2dd31fe1d30c1570976d65535c87ede271dce87396b652709, `feats/HIBA_clean_pd_masked.npy` 55cd03195326e1827991a146d083564c9e1b0c4aaf5d3595451b818c0b864151, `feats/HIBA_inside_pd_masked.npy` 466fefe0c5fbf97bfc173332a2ceb2b938dc12ead5553d536f983bf09c65782a, `feats/HIBA_neutral_inside_pd_masked.npy` 0319552456892603c40009f2c7353d185d4af2b4ae66a0652a78645be120149e, `feats/HIBA_neutral_outside_pd_masked.npy` e62fd08826e071567c2983cde8271142b8294e762777c0a51990423fa848d2d5, `feats/HIBA_outside_pd_masked.npy` fccd6bbf79b6f8780e4ce8391ec34b9055b59fa3a7a729a518d99265cfd0820d.
- 2026-12-22 13:42 — Schedule, on the author's request to use all hardware: selection for a dataset starts once the hashes of the features it reads are pushed, while the GPU still extracts the rest. Selection reads
  the clean / inside / outside features only, never the neutral ones or test rows. Two 4-thread fits run next to the extraction, three afterwards (CPU quota 11.5 cores). The freeze waits for all features and both datasets.
  `counts.csv` gets one more row (groups after addendum 1).
- 2026-12-22 14:54 — Step 2, MSKCC: the six feature files that selection reads are complete (6,818 images); the neutral versions are still being extracted.
  sha256: `pd/MSKCC_clean.npz` 48f228501a29f9a4f005ed03971e931ffc19ca57db7b8f383bc3c24ab186a03c, `pd/MSKCC_inside.npz` c260081644c25e64c4bafd316e02e25f509fb9676f3b756a8ae6a1a16a081b9e, `pd/MSKCC_outside.npz` e495c274e8b3933346d44ff1df2dc3addab084c696b2e75c0d93b54324016faa, `feats/MSKCC_clean_pd_masked.npy` 80831d3abd286e662839007a1ecf0e94e1a37f7e94263449984b2f13022166c1, `feats/MSKCC_inside_pd_masked.npy` 40296fac08bace3d2c41f61d35890f045a2d72d8ef17a8de28a3d7f4f5e16aea, `feats/MSKCC_outside_pd_masked.npy` 3ec2b0db4fa01cebf1eae597858048819c31d2e56c079348b73395ec54f7612e.
  HIBA selection finished before this entry: five folds, no failed setting.
- 2026-12-22 15:09 — Step 2, MSKCC features extracted (6,818 images; neutral versions 4,208 marked test images; 5220 s).
  Masked view, clean vs disc outside, marked test images: input differs for 2 of 4,208 (0.05 %), features differ for 2; largest feature difference 0.05371 (largest clean feature 20.97); where the input is identical 0.
  sha256: `pd/MSKCC_clean.npz` 48f228501a29f9a4f005ed03971e931ffc19ca57db7b8f383bc3c24ab186a03c, `pd/MSKCC_inside.npz` c260081644c25e64c4bafd316e02e25f509fb9676f3b756a8ae6a1a16a081b9e, `pd/MSKCC_outside.npz` e495c274e8b3933346d44ff1df2dc3addab084c696b2e75c0d93b54324016faa, `feats/MSKCC_clean_pd_masked.npy` 80831d3abd286e662839007a1ecf0e94e1a37f7e94263449984b2f13022166c1, `feats/MSKCC_inside_pd_masked.npy` 40296fac08bace3d2c41f61d35890f045a2d72d8ef17a8de28a3d7f4f5e16aea, `feats/MSKCC_neutral_inside_pd_masked.npy` c535b21e495c723d44291bd94c9c00d2bba0823969d0d9c1c7226c2ef7065a39, `feats/MSKCC_neutral_outside_pd_masked.npy` ab11ffe1c4275cff72d36b6c7d6cc61948907e61bdd023c3402232f24dc9fb13, `feats/MSKCC_outside_pd_masked.npy` 3ec2b0db4fa01cebf1eae597858048819c31d2e56c079348b73395ec54f7612e.
- 2026-12-22 15:12 — Label-free observation, recorded before the freeze and before any score; **nothing is changed**. PanDerm-L's released preprocessing (Resize 256, CenterCrop 224; reused as registered) keeps only
  the central square of the photograph, and about 99 % of these photographs are not square. A disc placed near the long ends is therefore partly or fully outside what the encoder sees.
  - Inside disc completely unseen: HIBA 13 of 1,219 images (6 of 971 marked test images), MSKCC 53 of 6,818 (23 of 4,208). Mean visible share of the disc's bounding box on marked test images: 0.97 in both.
  - Outside disc completely unseen by the whole-image view: HIBA 437 (345 marked), MSKCC 2,282 (1,368 marked). Mean visible share on marked test images: 0.42 / 0.43.
  - Consequence: H1 uses the masked view, where the outside disc is removed anyway, so it is hardly touched (the few unseen inside discs should dilute an effect slightly). For T4 and T0 the outside disc is a weaker mark
    than the inside disc; this matters when reading their losses and H2. To be stated in REPORT.md.
- 2026-12-22 15:25 — **Added by the author before any test score exists** (no choices.json, no start marker, no prediction): one descriptive analysis, label "*", no verdict, no effect on H1 or H2.
  - **Rule:** keep every unmarked test image, and only those marked test images whose disc bounding box is at least half visible after the encoder's crop (Resize 256, CenterCrop 224) at **both** positions. From the saved
    predictions, recompute on them the losses of A1-in, A1-out, T4 and T0, the interaction and the H2 contrast, with 95 % intervals (same estimate, bootstrap and seed). No refit.
  - **Script:** `lc_visible.py` (sha256 167d4fac5ce7208495e457bf5676828476fb4f68d662d1d5caa96a8fcc992cf3), separate from the frozen code; 4 geometry tests against the real transform and 1 analysis test pass.
  - **Counts:** HIBA 647 of 1,219 test images, 180 melanomas, 405 groups, marked images kept 399 of 971 (7 melanomas). MSKCC 4,422 of 6,818, 2,238 melanomas, 2,743 groups, marked images kept 1,812 of 4,208 (103 melanomas).
    Subset sha256: HIBA d07365216043bf4187793fbccf15640502ab2b8a2a50a60ac4f378bdcf1d556e, MSKCC 4c118720569c7d49baa92e9dbf7e4ed345e34c7b9de2eec47267b802ddef00da.
  - **Wording for REPORT.md:** the crop makes T4's location loss look larger, not smaller, so it does not favour H2; robustness to outside discs cannot be claimed for images where the disc was not visible.
- 2026-12-22 15:36 — Step 3 done: settings chosen on validation folds for all 10 dataset-folds, 0 failed settings, no arm stopped. choices.json sha256 364f220ffb221605088097def8fb7611eccdf1cf53c108ab1355ffd7c02c62a8. Scoring starts only after this copy is verified on the remote.
- 2026-12-22 15:46 — Steps 4 and 5 done. HIBA scored once (marker 15:38:36 UTC), MSKCC once (marker 15:41:54 UTC); every refit had the frozen weights. **H1 and H2 pass in both datasets**: "the interaction was confirmed in two further
  cohorts". Statistics recomputed from the saved predictions are identical and the CSV files rebuild byte for byte. 41 tests pass. REPORT.md, results and manifest.json written.
  Spend about US$1.97 (3.71 h at 0.1268, 28.1 GB at 0.0533). A74 is complete.

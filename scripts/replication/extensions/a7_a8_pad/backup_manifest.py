"""Prioritised private-backup manifest (author, 2026-12-18): which private files are indispensable, which are regenerable and how, with
sizes.  Reads the inventory's private hash list (inventory.py) and image listing; uploads nothing.

  Private (never committed): /workspace/data/extensions/a7_a8_pad/backup_manifest_full.csv  (path, bytes, sha1, tier, group, recovery)
  Public (aggregate, folder level only): results/extensions/a7_a8_pad/inventory/backup_manifest_summary.csv and BACKUP_PLAN.md
    python scripts/replication/extensions/a7_a8_pad/backup_manifest.py"""
import re, time
from pathlib import Path
import pandas as pd

DATA = Path("/workspace/data"); PRIV = DATA / "extensions/a7_a8_pad"
OUT = Path(__file__).resolve().parents[4] / "results/extensions/a7_a8_pad/inventory"

# (tier, group, regex on the path relative to /workspace/data, recovery); first match wins
RULES = [
    (1, "extension score records (per-unit checkpoints, one-time markers, lane state)", r"^extensions/a7_a8_pad/(checkpoints|markers|lanes)/",
     "Not regenerable without refitting (and the one-time markers are the evidence that each test set was scored once). Restore to the same paths."),
    (1, "extension per-image predictions and P4 statistics inputs", r"^extensions/a7_a8_pad/(.*predictions.*|b2_decisions.*|p4/preds_.*|p4/overlap_audit_.*|a8.*_val.*)$",
     "Refitting reproduces them only by rerunning the frozen fits; keep the originals (regen.py / p4.regen_evlog verify them against the tables)."),
    (1, "extension provenance (hash list, re-open log, environment, image listing, manifests)", r"^extensions/a7_a8_pad/[^/]+\.(csv|json|txt)$",
     "Rebuilt by inventory.py only while the same files exist; keep as the record of what existed."),
    (1, "main-project saved per-image predictions (references for the extension)", r"(probe_.*\.csv|_pred\.csv|_scores.*\.csv(\.gz)?|valtest\.csv|_decisions.*\.csv(\.gz)?)$",
     "Saved test predictions of the registered main-project runs (official probes, ablation scores); not regenerable without refitting."),
    (1, "split manifests, tables and placements (cohort definitions)", r"(table.*\.csv|disc_table\.csv|place\.pkl|split.*\.(csv|json)|folds?.*\.(csv|json)|names\.csv)$",
     "Small; define every cohort and split. Regenerable from the split scripts and raw tables, but keep them as the frozen record."),
    (2, "feature caches and fitted heads (GPU hours to regenerate)", r"(feat|tok|_pd_|/pd/|/v8/|/p4/|/padx/|/dlm/|dfz|W_s3|L_s3|\.npz$|v13/models|v17/cv|v11/G)",
     "Regenerable from the raw images and the pretrained weights with the repository's extraction scripts (GPU; hours per dataset)."),
    (2, "lesion masks", r"masks?224|masks_|/masks/",
     "Regenerable with the lesion U-Net (shared/lesion_unet) from the raw images (GPU)."),
    (3, "pretrained encoder / segmenter weights", r"(/hf/|torch_hub/|DermFM-Zero-weights|p26_panderm/ckpt|unet_resnet34|weight_clip\.pt|texture\.bin|\.safetensors$|\.pth$|\.pt$|\.bin$)",
     "Re-download from the official model sources with the author's own account where a licence applies (never accepted by the agent)."),
    (3, "raw dataset archives and source files", r"(/raw/|\.zip$|^isic20|^derm7pt/kaggle|^p1_ham/HAM10000|pad-ufes)",
     "Re-download from each dataset's official source (some need the author's account / licence acceptance)."),
    (4, "logs, scratch and other derived files", r".*", "Cheap to regenerate or not needed for any result."),
]
TIER_NAME = {1: "1 indispensable (back up first)", 2: "2 expensive to regenerate", 3: "3 re-obtainable from source", 4: "4 cheap / scratch"}


def classify(path):
    for tier, group, rx, rec in RULES:
        if re.search(rx, path): return tier, group, rec
    return 4, "other", ""


def main():
    H = pd.read_csv(PRIV / "artefact_hashes.csv"); H = H[~H.path.str.startswith("extensions/a7_a8_pad/regen_")]
    c = H.path.map(classify); H["tier"] = [t for t, _, _ in c]; H["group"] = [g for _, g, _ in c]; H["recovery"] = [r for _, _, r in c]
    I = pd.read_csv(PRIV / "image_listing_full.csv")
    raw = pd.DataFrame([{"path": "(raw images: every folder of image_listing_full.csv)", "bytes": int(I.bytes.sum()), "sha1": "per-folder listing sha1 in image_listing_full.csv",
                         "tier": 3, "group": "raw images", "recovery": "Re-download from each dataset's official source (some need the author's account / licence acceptance); "
                                                                     "check against the per-folder listing hashes."}])
    full = pd.concat([H[["path", "bytes", "sha1", "tier", "group", "recovery"]], raw], ignore_index=True).sort_values(["tier", "group", "path"])
    full.to_csv(PRIV / "backup_manifest_full.csv", index=False)
    S = full.groupby(["tier", "group"]).agg(files=("path", "count"), gb=("bytes", lambda s: round(s.sum() / 1e9, 3)), recovery=("recovery", "first")).reset_index()
    S.loc[S.group == "raw images", "files"] = int(I.images.sum()); S["tier"] = S.tier.map(TIER_NAME); OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "backup_manifest_summary.csv", index=False)
    cum = full.groupby("tier").bytes.sum().cumsum() / 1e9
    md = ["# Private-backup plan (A73 am. 17 extension machine)\n",
          f"Generated {time.strftime('%F %H:%M UTC', time.gmtime())} by `backup_manifest.py` from the private inventory. **Nothing has been uploaded.** "
          "`/workspace` is not a persistent volume: everything below is lost if the instance is destroyed, except what is already on the git branch "
          "(code, frozen choices, aggregate results, per-image score files allowed by the rules). The per-file list with SHA-1 and recovery note is private "
          "(`/workspace/data/extensions/a7_a8_pad/backup_manifest_full.csv`).\n",
          "| tier | group | files | GB | recovery |\n|---|---|---|---|---|"]
    md += [f"| {r.tier} | {r.group} | {r.files} | {r.gb} | {r.recovery} |" for r in S.itertuples()]
    md += ["", "Cumulative size if backed up in tier order: " + "; ".join(f"tier 1-{t}: {g:.1f} GB" for t, g in cum.items()) + ".", "",
           "## Recovery instructions", "",
           "1. Tier 1 is the minimum: restore it to the same paths under `/workspace/data/` before any regeneration check. It holds every per-unit "
           "checkpoint, one-time score marker, per-image prediction and the saved P4 statistics inputs; `regen.py <study>` and `p4.regen_evlog(<name>)` "
           "then rebuild every aggregate table bitwise without a fit, and `inventory.py` re-verifies the SHA-1 of each restored file.",
           "2. Tier 2 is regenerated (GPU) by the repository's extraction scripts from tier 3 inputs; compare with the SHA-1 in the private manifest "
           "(GPU nondeterminism may change low-order bits of features; scored results are defined by the tier-1 predictions, not by re-extracted features).",
           "3. Tier 3 is re-downloaded from the official sources by the author (accounts, licences and tokens are the author's; the agent never accepts one).",
           "4. Tier 4 is not needed for any reported number.", "",
           "Destination: none is authorized yet. A copy must stay private (patient-level predictions and image identifiers), e.g. an encrypted "
           "volume or bucket under the author's control. The author decides whether and where."]
    (OUT / "BACKUP_PLAN.md").write_text("\n".join(md) + "\n")
    print(S.to_string(index=False)); print(cum.to_string())


if __name__ == "__main__":
    main()

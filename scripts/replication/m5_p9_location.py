"""Machine 5, P9 location variant (A47, A51, A59 item 5): counter-shortcut-half AUROC per method with the letters in the corner
(pnu_spatial, their benchmark) and inside the lungs (pnu_spatial_loc, letters at the A51 template centroids), and the crossover
[method(corner) - method(inside)], 95 % CI from the crossed seed x image bootstrap (wtss.replication_stats.paired_bootstrap, 10,000
replicates; the corner and inside test sets are the same 624 images with the letter moved, so one Poisson(1) weight per image is shared
by both positions and every seed; seed i at the corner is paired with seed i inside; one-run methods form one cluster).

Methods: ERM and the chosen SilverLining configuration (their code; corner = the committed A49 runs or this machine's released-defaults
runs, inside = this machine's location runs), "ROI masking alone" (DINOv2 ViT-B/14 + linear head on template-masked images) and its
unmasked reference, arms a-d (template ROI). Descriptive unless the pnu_spatial gate passed (A47); the A52 / A57 / A59 disclosures apply.

    .venv/bin/python scripts/replication/m5_p9_location.py
Output: results/replication/silverlining/location.{json,csv,md}
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src")]
from wtss.replication_stats import paired_bootstrap
RES = ROOT / "results/replication/silverlining"
LOGD = Path("/workspace/logs/p9m5")
ARMS = [("mask_alone_dino518", "ROI masking alone (DINOv2 + linear head, template-masked)"),
        ("plain_dino518", "reference: DINOv2 + linear head, unmasked"),
        ("a_slvr_mask_cmc", "arm a: mask_cmc on the SilverLining classifier"), ("b_dino518_mask_cmc", "arm b: DINOv2 + mask_cmc"),
        ("c_umte", "arm c: U-MtE (label-free; information-matched)"), ("d_effb0_mask_cmc", "arm d: EfficientNet-B0 + mask_cmc")]


def choice():
    d = [json.loads(x) for x in open(LOGD / "decisions.jsonl") if "location configuration" in x][-1]
    return d["chosen"]


LOCROOT = {"loc": "/workspace/runs/slvr_loc", "rdloc": "/workspace/runs/rd_loc"}
VDIR = {"ERM": "erm", "SLVR (Spatial)": "slvr_spatial_erm", "SLVR (Spectral)": "slvr_spectral_erm", "SLVR (Both)": "slvr_spectral_then_spatial_erm"}


def export_loc(cfg):
    """This machine's location runs (their saved test.npz / test_counter.npz) -> runs/scores_pnu_spatial_loc_<cfg>_m5.csv.gz."""
    import glob
    import torch
    per = []
    for m, v in VDIR.items():
        for s in (10, 11, 12):
            d = glob.glob(f"{LOCROOT[cfg]}/s{s}/pnu_spatial_loc_{v}_{s}" + ("" if m == "ERM" else "_k*"))
            if len(d) != 1 or not Path(d[0], "test_counter.npz").exists():
                continue
            sel = float(torch.load(Path(d[0], "best.pth"), map_location="cpu", weights_only=False)["best_score"])
            for split in ("test", "test_counter"):
                z = np.load(Path(d[0], f"{split}.npz"), allow_pickle=True)
                per.append(pd.DataFrame({"cfg": cfg, "setting": "pnu_spatial_loc", "method": m, "seed": s, "split": split,
                                         "img_idx": z["img_idx"], "label": z["y_r"].astype(int), "bias_label": z["y_b"].astype(int),
                                         "score": z["op"][:, 1].astype(float) - z["op"][:, 0].astype(float), "val_clean_auroc_selected": sel}))
    if per:
        pd.concat(per).to_csv(RES / f"runs/scores_pnu_spatial_loc_{cfg}_m5.csv.gz", index=False, float_format="%.6f")


def their_scores(st, cfg, method):
    """Per-seed test_counter scores of ERM / the chosen variant from the committed score files."""
    files = {("pnu_spatial", "a49"): RES / "runs/scores_pnu_spatial.csv.gz"}
    f = files.get((st, cfg), RES / f"runs/scores_{st}_{cfg}_m5.csv.gz")
    s = pd.read_csv(f); s = s[(s.method == method) & (s.split == "test_counter")]
    return {int(k): g.set_index("img_idx").sort_index() for k, g in s.groupby("seed")}


SEC = "secondary, per-image PSPNet masks, no verdict"


def main(roi="template"):
    sx = "" if roi == "template" else "_pi"
    ch = choice(); cfg_c = ch["cfg"]; cfg_i = {"a49": "loc", "rd": "rdloc"}[cfg_c]
    export_loc(cfg_i)
    vname = {"spatial": "SLVR (Spatial)", "spectral": "SLVR (Spectral)", "spectral_then_spatial": "SLVR (Both)"}[ch["variant"]]
    rows, out = [], {"chosen_configuration": ch}
    erm = "ERM (their code)" + (" — corner runs at the released defaults added by machine 5, not registered" if cfg_c == "rd" else "")
    pairs = [("ERM", "ERM", erm), (vname, vname, f"SilverLining {vname} ({cfg_c})")]
    for mc, mi, label in pairs:
        C, I = their_scores("pnu_spatial", cfg_c, mc), their_scores("pnu_spatial_loc", cfg_i, mi)
        per = {}
        for s in sorted(set(C) & set(I)):
            c, i = C[s], I[s].loc[C[s].index]; h = c.bias_label.values != 0
            assert (c.label.values == i.label.values).all() and (c.bias_label.values == i.bias_label.values).all()
            per[s] = (c.index[h].astype(str).tolist(), c.label.values[h], c.score.values[h], i.score.values[h])
        rows.append((label, per))
    for arm, label in ARMS:
        fc, fi = RES / f"arms/scores_pnu_spatial{sx}.csv.gz", RES / f"arms/scores_pnu_spatial_loc{sx}.csv.gz"
        if not (fc.exists() and fi.exists()):
            continue
        C, I = pd.read_csv(fc), pd.read_csv(fi); C, I = C[C.method == arm], I[I.method == arm]
        if C.empty or I.empty:
            rows.append((label + " — not available at one position", {})); continue
        per = {}
        for s in sorted(set(C.seed.astype(str)) & set(I.seed.astype(str))):
            c = C[C.seed.astype(str) == s].set_index("img_idx").sort_index(); i = I[I.seed.astype(str) == s].set_index("img_idx").loc[c.index]
            h = c.bias_label.values != 0
            per[s] = (c.index[h].astype(str).tolist(), c.label.values[h], c.score.values[h], i.score.values[h])
        rows.append((label if roi == "template" else label.replace("template-masked", "per-image-PSPNet-masked"), per))
    T = []
    for label, per in rows:
        if not per:
            T.append({"method": label, "n_seeds": 0}); continue
        r = paired_bootstrap(per, "auroc")
        T.append({"method": label, "n_seeds": len(per), "seeds": ",".join(map(str, per)), "corner": r["ours_mean"], "inside": r["theirs_mean"],
                  "crossover": r["delta"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "p_boot_two_sided": r["p_boot_two_sided"],
                  "seed_crossovers": json.dumps([round(x, 4) for x in r["seed_deltas"]])})
    D = pd.DataFrame(T); D.to_csv(RES / f"location{sx}.csv", index=False, float_format="%.6f")
    out["roi"] = roi if roi == "template" else SEC
    out["rows"] = D.to_dict("records"); (RES / f"location{sx}.json").write_text(json.dumps(out, indent=1, default=float))
    if roi != "template":
        M = ["", f"## SECONDARY — {SEC} (A51)", "",
             "The same table with each image's own PSPNet lung mask (empty mask -> whole image) for the masked methods (ROI masking alone, "
             "arms a-d); ERM, SilverLining and the unmasked reference do not use a ROI and are repeated unchanged. No verdict (A51).", "",
             "| method | seeds | corner | inside | crossover [corner − inside] (95 % CI) |", "|---|---|---|---|---|"]
    else:
        M = ["# P9 location variant — corner vs inside the lungs (machine 5; A47, A51, A59 item 5)", "",
         "Counter-shortcut-half AUROC of test_counter (312 images). Corner = their pnu_spatial; inside = pnu_spatial_loc (the same letters, "
         "font and size at the A51 template's lung centroids: \"R\" (65.4, 111.9), \"L\" (164.7, 115.0)). Crossover = corner − inside, "
         "crossed seed × image bootstrap (10,000 replicates; one weight per image shared by both positions). Arms use the A51 template ROI.",
         f"SilverLining configuration (A59 item 5): {ch['cfg']} {ch['variant']} — {ch.get('n_seeds')} seed(s), mean clean-validation AUROC "
         f"{ch['mean_val']:.4f} on pnu_spatial ({ch['source']}).",
         "Descriptive (the pnu_spatial gate did not pass under any configuration, A47) unless gates.md says otherwise. A52 / A57 / A59 "
         "disclosures as in gates.md.", "",
         "| method | seeds | corner | inside | crossover [corner − inside] (95 % CI) |", "|---|---|---|---|---|"]
        M[2:2] = ["## PRIMARY — A51 template ROI", ""]
    for t in T:
        if not t.get("n_seeds"):
            M.append(f"| {t['method']} | — | — | — | not available |"); continue
        M.append(f"| {t['method']} | {t['seeds']} | {t['corner']:.3f} | {t['inside']:.3f} | {t['crossover']:+.3f} [{t['ci95_lo']:+.3f}, {t['ci95_hi']:+.3f}] |")
    if roi == "template":
        (RES / "location.md").write_text("\n".join(M) + "\n")
    else:
        (RES / "location_pi.md").write_text("\n".join(M) + "\n")
        with open(RES / "location.md", "a") as f:
            f.write("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--roi", default="template", choices=("template", "perimage"))
    main(ap.parse_args().roi)

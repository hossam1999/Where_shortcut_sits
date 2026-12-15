"""E6 — HAM10000 vs PanDerm's linear probe (PREREGISTRATION_V7L_P1.md, Part 2; target in targets.md: Supplementary Data Table 3,
PanDerm (Linear probe) weighted F1 0.8252, accuracy 0.8306).
  gate   their linear_eval.py, unmodified (PanDerm_Large_LP, their HAM10000 split HAM_clean.csv from their benchmark archive, 7
         classes, percent_data 1.0); weighted F1 within 0.05 of 0.8252 -> reproduced (also reported at 0.03).
  feats  LP feature and v7 features ([masked || ring_zoom], D4) for all 10,015 images; lesion masks = the official HAM10000 manual
         segmentations (Tschandl et al. 2020), native resolution.
  run    lesion overlap of their split; R0, R5, R7 on their split (reported); R0-R7 on five lesion-disjoint re-splits built exactly as
         lesion_split.py (StratifiedGroupKFold(10, shuffle, 0), groups = HAM10000 lesion_id; test k, val k+1). Flags: ISIC 2019 artifact
         flags (missing = 0). Primary H1 = R7 - R0 on W-F1 (lesion-disjoint), H2 = R7 - R5; Bonferroni over 2, 97.5 % lesion-level
         intervals. If the gate is not reproduced: the same runs, descriptive only (no "improved")."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import common as C, boot

H = Path("/workspace/data/p1_ham/HAM10000_clean"); IMG = H / "ISIC2018"; CSV = H / "ISIC2018_splits/HAM_clean.csv"
SEG = Path("/workspace/data/ham_seg/HAM10000_segmentations_lesion_tschandl"); TARGET = 0.8252; K = 7
OUT = Path("/workspace/data/p1_ham/gate_out")


def gate():
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "7", "--percent_data", "1.0",
           "--num_workers", "6", "--csv_filename", "PanDerm_Large_LP_HAM.csv", "--output_dir", str(OUT), "--csv_path", str(CSV),
           "--root_path", str(IMG) + "/", "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
    r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(OUT / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
    res = sorted(OUT.rglob("PanDerm_Large_LP_HAM.csv"))
    if r.returncode != 0 or not res: print("GATE_RUN_FAILED", r.returncode, r.stderr[-2000:], flush=True); sys.exit(1)
    R = pd.read_csv(res[-1]); print(R.to_string(), flush=True)
    col = [c for c in R.columns if re.sub(r"[^a-z0-9]", "", c.lower()) in ("wf1", "weightedf1")][0]
    wf1 = float(str(R[col].iloc[-1]).split()[0]); acc_col = [c for c in R.columns if c.lower().startswith("acc")]
    acc = float(str(R[acc_col[0]].iloc[-1]).split()[0]) if acc_col else None
    g = {"target_wf1": TARGET, "target_acc": 0.8306, "their_code_wf1": wf1, "their_code_acc": acc, "diff": wf1 - TARGET,
         "reproduced_0.05": abs(wf1 - TARGET) <= 0.05, "reproduced_0.03": abs(wf1 - TARGET) <= 0.03, "results_csv": R.to_dict("records")}
    json.dump(g, open(C.RES / "e6_gate.json", "w"), indent=1, default=str); print("E6_GATE", g, flush=True)


def masks(df):
    from PIL import Image
    return {n: (np.asarray(Image.open(SEG / f"{Path(n).stem}_segmentation.png").convert("L")) > 127).astype(np.uint8) for n in df.image}


def feats():
    import feats as FT
    df = pd.read_csv(CSV); M = masks(df); print("masks", len(M), "empty", sum(int(m.sum() == 0) for m in M.values()), flush=True)
    M = {n: (m if m.sum() else np.ones_like(m)) for n, m in M.items()}
    L, _ = FT.run(df.image, "lp", root=IMG, tag="ham"); np.save(C.FE / "e6_lp.npy", L.astype(np.float32))
    _, V = FT.run(df.image, "v7", M=M, root=IMG, tag="ham"); np.save(C.FE / "e6_v7.npy", V.astype(np.float16)); print("E6_FEATS_DONE", flush=True)


def run():
    from e1 import record, save_tables
    df = pd.read_csv(CSV); Y = df.label.to_numpy(); les = df.lesion_id.to_numpy()
    fl = pd.read_csv(C.ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
    A = fl.reindex(df.image_id)[C.FLAGS].fillna(False).astype(int).to_numpy(); miss = int(fl.reindex(df.image_id)[C.FLAGS].isna().any(axis=1).sum())
    Lp = np.load(C.FE / "e6_lp.npy").astype(np.float32); V7 = np.load(C.FE / "e6_v7.npy").astype(np.float32)
    g = json.load(open(C.RES / "e6_gate.json")); repro = bool(g["reproduced_0.05"])
    fo = np.empty(len(df), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, les)): fo[te] = f
    def idx_of(sp):
        if sp == "their": return {s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val", "test")}
        k = int(sp[2:]); return {"test": np.flatnonzero(fo == k), "val": np.flatnonzero(fo == (k + 1) % 10), "train": np.flatnonzero((fo != k) & (fo != (k + 1) % 10))}
    ov = {}
    for sp in ["their"] + [f"rs{k}" for k in range(5)]:
        i = idx_of(sp); ls = {s: set(les[v]) for s, v in i.items()}
        ov[sp] = {"n": {s: len(v) for s, v in i.items()}, "lesions_train&test": len(ls["train"] & ls["test"]),
                  "test_images_lesion_in_train": int(np.isin(les[i["test"]], list(ls["train"])).sum()), "flags_eligible": [C.FLAGS[j] for j in C.eligible(A[i["train"]], Y[i["train"]])]}
    rows_ch, rows_fl, sc, probs, folds = [], [], [], {}, []
    for sp in ["their"] + [f"rs{k}" for k in range(5)]:
        i = idx_of(sp); y = {s: Y[v] for s, v in i.items()}; Xl = {s: Lp[v] for s, v in i.items()}; Xv = {s: V7[v] for s, v in i.items()}
        if sp != "their": folds.append((y["test"], les[i["test"]]))
        for arm in (C.ARMS if sp != "their" else ["R0", "R5", "R7"]):
            P, ch = C.fit_arm(arm, Xl, Xv, y, A[i["train"]]); probs.setdefault(arm, {})[sp] = P["test"]; record("E6", rows_ch, rows_fl, arm, sp, ch, C.FLAGS)
            sc.append(pd.DataFrame({"split": sp, "arm": arm, "image": df.image.to_numpy()[i["test"]], "lesion_id": les[i["test"]], "label": y["test"], **{f"p{c}": P["test"][:, c] for c in range(K)}}))
            print("E6", sp, arm, ch, {m: round(v, 4) for m, v in boot.point(y["test"], P["test"]).items() if m in ("wf1", "bacc", "auroc_w")}, flush=True)
    pd.concat(sc).to_csv(C.RES / "e6_scores.csv.gz", index=False); save_tables(rows_ch, rows_fl)
    MET = ["wf1", "bacc", "auroc_w", "auroc_m", "aupr_w", "aupr_m"]; rs = [f"rs{k}" for k in range(5)]
    FB = boot.FoldBoot(folds); rows = []
    for name, a, b in (("H1", "R7", "R0"), ("H2", "R7", "R5"), ("erasure", "R7", "R4"), ("class_conditioning", "R7", "R6"), ("views", "R4", "R1"), ("head", "R1", "R0")):
        r = FB.contrast([probs[a][s] for s in rs], [probs[b][s] for s in rs])
        for m in MET: rows.append({"setting": "lesion_disjoint", "contrast": name, "a": a, "b": b, "metric": m, **r[m],
                                   "improved": (bool(r[m]["lo"] > 0) if repro else None) if name in ("H1", "H2") and m == "wf1" else None})
    i = idx_of("their"); FBt = boot.FoldBoot([(Y[i["test"]], les[i["test"]])])
    for name, a, b in (("their_R7_R0", "R7", "R0"), ("their_R7_R5", "R7", "R5")):
        r = FBt.contrast([probs[a]["their"]], [probs[b]["their"]])
        for m in MET: rows.append({"setting": "their_split", "contrast": name, "a": a, "b": b, "metric": m, **r[m], "improved": None})
    R = pd.DataFrame(rows); R.to_csv(C.RES / "e6_comparison.csv", index=False)
    pf = [{"arm": a, "split": s, **boot.point(Y[idx_of(s)["test"]], probs[a][s])} for a in probs for s in probs[a]]; pd.DataFrame(pf).to_csv(C.RES / "e6_per_fold.csv", index=False)
    json.dump({"overlaps": ov, "flags_missing_images": miss}, open(C.RES / "e6_data.json", "w"), indent=1)
    md = ["# E6 — HAM10000 vs PanDerm's linear probe", "",
          f"Target (targets.md): Supplementary Data Table 3, PanDerm (Linear probe) W-F1 0.8252. Gate with their code on their split: W-F1 "
          f"{g['their_code_wf1']:.4f} (Δ {g['diff']:+.4f}) → {'reproduced' if repro else 'NOT reproduced'} at 0.05; at 0.03: {g['reproduced_0.03']}.", "",
          f"Their split: n {ov['their']['n']}, {ov['their']['lesions_train&test']} lesions shared train/test, {ov['their']['test_images_lesion_in_train']} test images whose "
          f"lesion is in train. Flags passing the ≥ 3 rule: " + "; ".join(f"{s}: {', '.join(v['flags_eligible']) or 'none'}" for s, v in ov.items()), "",
          "| setting | contrast | metric | a | b | diff | 97.5 % interval |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.setting} | {r.contrast} ({r.a} − {r.b}) | {r.metric} | {r.val_a:.4f} | {r.val_b:.4f} | {r['diff']:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] |" for _, r in R.iterrows()]
    for n in ("H1", "H2"):
        x = R[(R.contrast == n) & (R.metric == "wf1")].iloc[0]
        md.append(f"\n**{n}** ({x.a} − {x.b}, W-F1, lesion-disjoint): {x['diff']:+.4f} [{x.lo:+.4f}, {x.hi:+.4f}] → "
                  + (("improved" if x.lo > 0 else "not improved") if repro else "descriptive only (gate not reproduced)"))
    open(C.RES / "e6_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md[:8]), flush=True); print("E6_DONE", flush=True)


if __name__ == "__main__":
    {"gate": gate, "feats": feats, "run": run}[sys.argv[1]]()

"""E1 — natural 9-class task on the five lesion-disjoint re-splits (PREREGISTRATION_V7L_P1.md). Arms R0-R7 with the three ISIC
flags; C / eraser mode chosen on the natural validation fold; each test fold scored once per arm. R0, R5, R7 also on the released
(leaky) split, reported beside (R0's released scores come from E0). Lesion-level paired bootstrap (boot.FoldBoot).
Primary family N (Bonferroni over 2, 97.5 % intervals): N1 = R7 - R0, N2 = R7 - R5 on W-F1. Secondary (same intervals):
the other metrics of N1 / N2; R7 - R4, R7 - R6, R4 - R1, R1 - R0.
Outputs: e1_scores.csv.gz (per image x arm x split), e1_comparison.csv, e1_per_fold.csv, e1_summary.md, chosen.csv / flags_used.csv rows."""
import json, sys
import numpy as np, pandas as pd
import common as C, boot

MET = ["wf1", "bacc", "auroc_w", "auroc_m", "aupr_w", "aupr_m"]
CONTRASTS = [("N1", "R7", "R0"), ("N2", "R7", "R5"), ("erasure", "R7", "R4"), ("class_conditioning", "R7", "R6"), ("views", "R4", "R1"), ("head", "R1", "R0")]


def load_feats():
    return np.load(C.FE / "lp.npy").astype(np.float32), np.load(C.FE / "v7.npy").astype(np.float32)


def record(exp, rows_ch, rows_fl, arm, split, ch, flagnames):
    rows_ch.append({"experiment": exp, "arm": arm, "split": split, "C": ch["C"], "eraser_mode": ch["mode"], "val_score": ch.get("val_score")})
    er = arm.split("_")[0] in ("R5", "R6", "R7"); used = [flagnames[j] for j in ch["flags_used"]] if er else []
    for f in flagnames:
        rows_fl.append({"experiment": exp, "arm": arm, "split": split, "flag": f, "offered": er, "used": f in used})
    if er and not used: print(f"NOTE {exp} {arm} {split}: eraser used no flag", flush=True)


def save_tables(rows_ch, rows_fl):
    for name, rows in (("chosen.csv", rows_ch), ("flags_used.csv", rows_fl)):
        p = C.RES / name; new = pd.DataFrame(rows)
        if p.exists():
            old = pd.read_csv(p); keys = set(zip(new.experiment, new.arm, new.split)); old = old[[k not in keys for k in zip(old.experiment, old.arm, old.split)]]
            new = pd.concat([old, new])
        new.to_csv(p, index=False)


def main():
    df = C.load_df(); fo = C.fold_ids(df); A, _ = C.flags(df); Y = df.label.to_numpy(); Lp, V7 = load_feats(); les = df.lesion_id.to_numpy()
    rows_ch, rows_fl, sc = [], [], []; probs = {a: [] for a in C.ARMS}; folds = []
    for k in range(5):
        sp = f"rs{k}"; idx = C.split_idx(df, fo, sp); y = {s: Y[i] for s, i in idx.items()}
        Xl = {s: Lp[i] for s, i in idx.items()}; Xv = {s: V7[i] for s, i in idx.items()}; folds.append((y["test"], les[idx["test"]]))
        for arm in C.ARMS:
            P, ch = C.fit_arm(arm, Xl, Xv, y, A[idx["train"]]); probs[arm].append(P["test"]); record("E1", rows_ch, rows_fl, arm, sp, ch, C.FLAGS)
            sc.append(pd.DataFrame({"split": sp, "arm": arm, "image": df.image.to_numpy()[idx["test"]], "lesion_id": les[idx["test"]], "label": y["test"],
                                    **{f"p{c}": P["test"][:, c] for c in range(C.K)}}))
            print(sp, arm, ch, {m: round(v, 4) for m, v in boot.point(y["test"], P["test"]).items() if m in MET}, flush=True)
    # released split: R0 from E0 (scored once there), R5 and R7 here
    idx = C.split_idx(df, fo, "released"); y = {s: Y[i] for s, i in idx.items()}; Xv = {s: V7[i] for s, i in idx.items()}
    r0 = pd.read_csv(C.RES / "e1_released_R0_scores.csv.gz"); assert (r0.image.to_numpy() == df.image.to_numpy()[idx["test"]]).all()
    rel = {"R0": r0[[f"p{c}" for c in range(C.K)]].to_numpy()}
    sc.append(pd.DataFrame({"split": "released", "arm": "R0", "image": r0.image, "lesion_id": les[idx["test"]], "label": y["test"], **{f"p{c}": rel["R0"][:, c] for c in range(C.K)}}))
    for arm in ("R5", "R7"):
        P, ch = C.fit_arm(arm, None, Xv, y, A[idx["train"]]); rel[arm] = P["test"]; record("E1", rows_ch, rows_fl, arm, "released", ch, C.FLAGS)
        sc.append(pd.DataFrame({"split": "released", "arm": arm, "image": df.image.to_numpy()[idx["test"]], "lesion_id": les[idx["test"]], "label": y["test"],
                                **{f"p{c}": P["test"][:, c] for c in range(C.K)}}))
    rows_ch.append({"experiment": "E1", "arm": "R0", "split": "released", "C": "their fixed (D*C/100)", "eraser_mode": "-", "val_score": None})
    pd.concat(sc).to_csv(C.RES / "e1_scores.csv.gz", index=False); save_tables(rows_ch, rows_fl)
    # per-fold metrics (incl. per-class recall)
    pf = []
    for arm in C.ARMS:
        for k in range(5):
            pf.append({"arm": arm, "split": f"rs{k}", **boot.point(folds[k][0], probs[arm][k])})
    for arm, P in rel.items(): pf.append({"arm": arm, "split": "released", **boot.point(y["test"], P)})
    PF = pd.DataFrame(pf).drop(columns=["err"]); PF.to_csv(C.RES / "e1_per_fold.csv", index=False)
    # lesion-level bootstrap
    FB = boot.FoldBoot(folds); rows = []
    for name, a, b in CONTRASTS:
        r = FB.contrast(probs[a], probs[b])
        for m in MET + [f"recall_{c}" for c in range(C.K)]:
            if m in r: rows.append({"contrast": name, "a": a, "b": b, "metric": m, **r[m], "primary": name in ("N1", "N2") and m == "wf1",
                                    "improved": bool(r[m]["lo"] > 0) if name in ("N1", "N2") and m == "wf1" else None})
    FBr = boot.FoldBoot([(y["test"], les[idx["test"]])])
    for name, a, b in (("released_R7_R0", "R7", "R0"), ("released_R7_R5", "R7", "R5")):
        r = FBr.contrast([rel[a]], [rel[b]])
        for m in MET: rows.append({"contrast": name, "a": a, "b": b, "metric": m, **r[m], "primary": False, "improved": None})
    R = pd.DataFrame(rows); R.to_csv(C.RES / "e1_comparison.csv", index=False)
    arm_iv = {a: FB.interval(probs[a]) for a in C.ARMS}
    json.dump({a: {m: arm_iv[a][m] for m in MET} for a in C.ARMS}, open(C.RES / "e1_arm_intervals.json", "w"), indent=1)
    md = ["# E1 — natural 9-class task, five lesion-disjoint re-splits", "",
          "Arm means over the five test folds (equal weight); [97.5 % lesion-level interval].", "",
          "| arm | W-F1 | BACC | AUROC (w) | AUROC (macro) | AUPR (w) | AUPR (macro) |", "|---|---|---|---|---|---|---|"]
    for a in C.ARMS:
        md.append(f"| {a} | " + " | ".join(f"{arm_iv[a][m]['value']:.4f} [{arm_iv[a][m]['lo']:.4f}, {arm_iv[a][m]['hi']:.4f}]" for m in MET) + " |")
    md += ["", "## Contrasts (difference a − b, 97.5 % interval; N1 / N2 on W-F1 are the primary family, Bonferroni over 2)", "",
           "| contrast | metric | a | b | diff | 97.5 % interval | p |", "|---|---|---|---|---|---|---|"]
    for _, r in R[R.metric.isin(MET)].iterrows():
        md.append(f"| {r.contrast} ({r.a} − {r.b}) | {r.metric} | {r.val_a:.4f} | {r.val_b:.4f} | {r['diff']:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {r.p:.4f} |")
    for n in ("N1", "N2"):
        x = R[(R.contrast == n) & (R.metric == "wf1")].iloc[0]
        md.append(f"\n**{n}** ({x.a} − {x.b}, W-F1): {x['diff']:+.4f} [{x.lo:+.4f}, {x.hi:+.4f}] → {'improved' if x.lo > 0 else 'not improved'}")
    md += ["", "Per-fold metrics and per-class recall: `e1_per_fold.csv`. Released (leaky) split, reported beside (no verdict): see the "
           "`released_*` rows of `e1_comparison.csv`. Chosen C / eraser mode: `chosen.csv`; flags used: `flags_used.csv`."]
    open(C.RES / "e1_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md), flush=True); print("E1_DONE", flush=True)


if __name__ == "__main__":
    main()

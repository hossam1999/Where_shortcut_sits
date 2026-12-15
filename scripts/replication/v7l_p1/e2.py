"""E2 — location test on the lesion-disjoint folds (PREREGISTRATION_V7L_P1.md). Binary malignant (binary_label = 1) vs benign.
Same five re-splits (lesions assigned to folds before placement), restricted to images feasible for both disc positions (feats.py
disc: P26 location rule, disc 0.12 x width, outside overlap <= 0.02, inside >= 0.95). Presence by wtss presence_vector (seed 0):
train = train_corr (90 % malignant / 10 % benign); validation = the training environment (train_corr; primary); test = test_rev
(10 % / 90 %); plus the clean test (no disc) on the same images. Sensitivity (reported beside, never a verdict): validation with the
disc on 50 % of each class (env test_uncorr, 0.5 / 0.5).
Arms: R0, R2, R4, R5 and R7 each under 'disc only' (_d) and 'disc + three ISIC flags' (_df).
Primary: inside reversed-test AUROC, mean over the five folds; L1 = R7_df - R0, L2 = R7_df - R5_df (Bonferroni over 2, 97.5 %).
Lesion-level paired bootstrap: one set of lesion draws per fold, shared by both positions, the clean test and every arm."""
import json, sys
import numpy as np, pandas as pd
import common as C, boot
from e1 import record, save_tables
from wtss.synthetic import presence_vector

ARMS2 = ["R0", "R2", "R4", "R5_d", "R5_df", "R7_d", "R7_df"]
VAL_ENV = {"train_env": "train_corr", "val50": "test_uncorr"}
MET = ["auroc", "bacc", "wf1"]


def fit2(arm, Xl, Xv, y, pres_tr, Aisic):
    base = arm.split("_")[0]
    if base in ("R0", "R2", "R4"): return C.fit_arm(base, Xl, Xv, y, None)
    A = pres_tr[:, None].astype(int) if arm.endswith("_d") else np.c_[pres_tr.astype(int), Aisic]
    return C.fit_arm(base, Xl, Xv, y, A)


def main():
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fpos = -np.ones(len(df), int); fpos[feas] = np.arange(feas.sum())
    Lp = np.load(C.FE / "lp.npy").astype(np.float32); V7 = np.load(C.FE / "v7.npy").astype(np.float32)
    D = {v: (np.load(C.FE / f"disc_{v}_lp.npy").astype(np.float32), np.load(C.FE / f"disc_{v}_v7.npy").astype(np.float32)) for v in ("outside", "inside")}
    # exclusions
    ex = df[~feas]; excl = {"feasible_images": int(feas.sum()), "of": len(df), "excluded_by_class": ex.diagnosis.value_counts().to_dict(),
                            "excluded_by_binary": ex.binary_label.value_counts().to_dict(), "lesions_with_excluded_image": int(ex.lesion_id.nunique()),
                            "lesions_fully_excluded": int(len(set(ex.lesion_id) - set(df.lesion_id[feas])))}
    rows_ch, rows_fl, sc = [], [], []; probs = {}; folds = []; pres_summary = {}
    for k in range(5):
        sp = f"rs{k}"; idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, sp).items()}; y = {s: Yb[i] for s, i in idx.items()}
        names = df.image.to_numpy()
        pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
        for vm, env in VAL_ENV.items(): pres[f"val_{vm}"] = presence_vector(names[idx["val"]], y["val"], 0, env)
        pres_summary[sp] = {s: {"n": int(len(p)), "disc_on_malignant": float(p[(y["val"] if s.startswith("val") else y[s]) == 1].mean()),
                                "disc_on_benign": float(p[(y["val"] if s.startswith("val") else y[s]) == 0].mean())} for s, p in pres.items()}
        folds.append((y["test"], les[idx["test"]]))
        for v in ("outside", "inside"):
            dl, dv = D[v]
            def feat(i, p, clean_l=Lp, clean_v=V7):
                Xl, Xv = clean_l[i].copy(), clean_v[i].copy(); j = fpos[i[p]]; Xl[p] = dl[j]; Xv[p] = dv[j]; return Xl, Xv
            F = {"train": feat(idx["train"], pres["train"]), "test": feat(idx["test"], pres["test"]), "clean": (Lp[idx["test"]], V7[idx["test"]])}
            for vm in VAL_ENV:
                F["val"] = feat(idx["val"], pres[f"val_{vm}"])
                Xl = {s: f[0] for s, f in F.items()}; Xv = {s: f[1] for s, f in F.items()}; yy = {**y, "clean": y["test"]}
                for arm in ARMS2:
                    if arm == "R0" and vm != "train_env": continue                          # R0 uses no validation data
                    P, ch = fit2(arm, Xl, Xv, yy, pres["train"], Aall[idx["train"]])
                    tag = f"{v}|{vm}"; probs.setdefault((v, vm, arm), {"test": [], "clean": []})
                    probs[(v, vm, arm)]["test"].append(P["test"]); probs[(v, vm, arm)]["clean"].append(P["clean"])
                    fl = ["disc"] if arm.endswith("_d") else (["disc"] + C.FLAGS if arm.endswith("_df") else [])
                    record(f"E2_{v}_{vm}", rows_ch, rows_fl, arm, sp, ch, fl)
                    sc.append(pd.DataFrame({"split": sp, "position": v, "validation": vm, "arm": arm, "image": names[idx["test"]], "lesion_id": les[idx["test"]],
                                            "label": y["test"], "present": pres["test"], "p_reversed": P["test"][:, 1], "p_clean": P["clean"][:, 1]}))
                    print(sp, tag, arm, ch, {m: round(boot.point(y["test"], P["test"])[m], 4) for m in MET}, flush=True)
    for (v, vm, arm) in [k for k in probs if k[2] == "R0"]:                                # R0 has no validation: same fit under both
        probs[(v, "val50", "R0")] = probs[(v, vm, "R0")]
    pd.concat(sc).to_csv(C.RES / "e2_scores.csv.gz", index=False)
    save_tables(rows_ch, rows_fl)
    FB = boot.FoldBoot(folds); rows = []
    def add(name, a, b, v, vm, which="test"):
        r = FB.contrast(probs[(v, vm, a)][which], probs[(v, vm, b)][which])
        for m in MET: rows.append({"contrast": name, "a": a, "b": b, "position": v, "validation": vm, "test": which, "metric": m, **r[m],
                                   "primary": name in ("L1", "L2") and v == "inside" and vm == "train_env" and which == "test" and m == "auroc"})
    for vm in VAL_ENV:
        for v in ("inside", "outside"):
            for which in ("test", "clean"):
                add("L1", "R7_df", "R0", v, vm, which); add("L2", "R7_df", "R5_df", v, vm, which)
                add("R7_flags", "R7_df", "R7_d", v, vm, which); add("R5_flags", "R5_df", "R5_d", v, vm, which)
                add("R7d_vs_R0", "R7_d", "R0", v, vm, which); add("masking", "R2", "R0", v, vm, which); add("views", "R4", "R2", v, vm, which)
    R = pd.DataFrame(rows); R["improved"] = np.where(R.primary, R.lo > 0, None)
    # per-arm values, clean-to-reversed loss and location interaction (inside minus outside benefit over R0)
    av = []
    for vm in VAL_ENV:
        for arm in ARMS2:
            dist = {}
            for v in ("inside", "outside"):
                for which in ("test", "clean"):
                    dist[(v, which)] = FB.dist(probs[(v, vm, arm)][which])
                    pt = np.mean([boot.point(f[0], P)["auroc"] for f, P in zip(folds, probs[(v, vm, arm)][which])])
                    d = dist[(v, which)]["auroc"]; av.append({"validation": vm, "arm": arm, "position": v, "test": which, "quantity": "auroc", "value": pt,
                                                              "lo": np.percentile(d, 1.25), "hi": np.percentile(d, 98.75)})
                    for m in ("bacc", "wf1"):
                        av.append({"validation": vm, "arm": arm, "position": v, "test": which, "quantity": m,
                                   "value": np.mean([boot.point(f[0], P)[m] for f, P in zip(folds, probs[(v, vm, arm)][which])]),
                                   "lo": np.percentile(dist[(v, which)][m], 1.25), "hi": np.percentile(dist[(v, which)][m], 98.75)})
                loss = dist[(v, "clean")]["auroc"] - dist[(v, "test")]["auroc"]
                pl = [x for x in av if x["validation"] == vm and x["arm"] == arm and x["position"] == v and x["quantity"] == "auroc"]
                av.append({"validation": vm, "arm": arm, "position": v, "test": "clean-reversed", "quantity": "auroc_loss",
                           "value": pl[1]["value"] - pl[0]["value"], "lo": np.percentile(loss, 1.25), "hi": np.percentile(loss, 98.75)})
        r0 = {v: FB.dist(probs[(v, vm, "R0")]["test"])["auroc"] for v in ("inside", "outside")}
        for arm in ARMS2[1:]:
            a = {v: FB.dist(probs[(v, vm, arm)]["test"])["auroc"] for v in ("inside", "outside")}; d = (a["inside"] - r0["inside"]) - (a["outside"] - r0["outside"])
            p = lambda v, x: np.mean([boot.point(f[0], P)["auroc"] for f, P in zip(folds, probs[(v, vm, x)]["test"])])
            av.append({"validation": vm, "arm": arm, "position": "inside-outside", "test": "reversed", "quantity": "benefit_over_R0_interaction",
                       "value": (p("inside", arm) - p("inside", "R0")) - (p("outside", arm) - p("outside", "R0")), "lo": np.percentile(d, 1.25), "hi": np.percentile(d, 98.75)})
    AV = pd.DataFrame(av); AV.to_csv(C.RES / "e2_arms.csv", index=False); R.to_csv(C.RES / "e2_comparison.csv", index=False)
    json.dump({"exclusions": excl, "presence": pres_summary}, open(C.RES / "e2_data.json", "w"), indent=1, default=int)
    md = ["# E2 — location test on lesion-disjoint folds (malignant vs benign)", "",
          f"Feasible images: {excl['feasible_images']} of {excl['of']}; excluded by diagnosis {excl['excluded_by_class']}; "
          f"lesions with an excluded image {excl['lesions_with_excluded_image']}, fully excluded {excl['lesions_fully_excluded']}.", "",
          "## Reversed-test AUROC by arm (validation in the training environment; mean of 5 folds [97.5 % lesion-level interval]); clean AUROC beside", "",
          "| arm | inside reversed | outside reversed | inside clean | outside clean |", "|---|---|---|---|---|"]
    g = lambda vm, a, v, t, q="auroc": AV[(AV.validation == vm) & (AV.arm == a) & (AV.position == v) & (AV.test == t) & (AV.quantity == q)].iloc[0]
    for a in ARMS2:
        md.append(f"| {a} | " + " | ".join(f"{g('train_env', a, v, t).value:.4f} [{g('train_env', a, v, t).lo:.4f}, {g('train_env', a, v, t).hi:.4f}]"
                                         for v, t in (("inside", "test"), ("outside", "test"), ("inside", "clean"), ("outside", "clean"))) + " |")
    md += ["", "## Primary contrasts (inside reversed AUROC, training-environment validation; Bonferroni over 2, 97.5 %)", ""]
    for n in ("L1", "L2"):
        x = R[(R.contrast == n) & R.primary].iloc[0]
        md.append(f"- **{n}** ({x.a} − {x.b}): {x['diff']:+.4f} [{x.lo:+.4f}, {x.hi:+.4f}] → {'improved' if x.lo > 0 else 'not improved'}"
                  f" (clean-test AUROC beside: {g('train_env', x.a, 'inside', 'clean').value:.4f} vs {g('train_env', x.b, 'inside', 'clean').value:.4f})")
    md += ["", "## Secondary (descriptive)", "", "| contrast | position | validation | test | metric | diff | 97.5 % interval |", "|---|---|---|---|---|---|---|"]
    for _, r in R[~R.primary].iterrows():
        md.append(f"| {r.contrast} ({r.a} − {r.b}) | {r.position} | {r.validation} | {r.test} | {r.metric} | {r['diff']:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] |")
    md += ["", "Clean-to-reversed loss and the location interaction (inside minus outside benefit over R0): `e2_arms.csv` (quantities "
           "`auroc_loss`, `benefit_over_R0_interaction`). A non-significant difference is not equivalence."]
    open(C.RES / "e2_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md[:30]), flush=True); print("E2_DONE", flush=True)


if __name__ == "__main__":
    main()

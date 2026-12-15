"""E4 — natural artifact strata from the E1 predictions (descriptive; PREREGISTRATION_V7L_P1.md). Test images of the five
re-splits grouped before looking at errors: vignetting touching the lesion (mvig_in_roi), vignetting elsewhere (mvig_any and not
mvig_in_roi), none; images without a flag row kept separate ('missing'). Per stratum (pooled over the five test folds): lesion and
image counts, class prevalence, per-class recall (R0, R7), mean recall over classes with >= 10 test images, and the paired difference
in error rate R7 - R0 with a lesion-level interval (lesions resampled within each test fold, boot.FoldBoot draws, 10,000, seed
20261215). Stratum x method interaction = (R7 - R0 error difference in the stratum) - (the same in 'none'), estimated with the same
draws, not tested. Sparse strata are shown with counts and intervals only."""
import json
import numpy as np, pandas as pd, torch
import common as C, boot


def main():
    df = C.load_df(); A, miss = C.flags(df); S = pd.read_csv(C.RES / "e1_scores.csv.gz"); S = S[S.split != "released"]
    g = df.set_index("image"); stratum = np.where(miss, "missing", np.where(A[:, 0] == 1, "vig_touching_lesion", np.where(A[:, 1] == 1, "vig_elsewhere", "none")))
    st = pd.Series(stratum, index=df.image)
    folds, E = [], {}
    for k in range(5):
        a = {arm: S[(S.split == f"rs{k}") & (S.arm == arm)].reset_index(drop=True) for arm in ("R0", "R7")}
        assert (a["R0"].image == a["R7"].image).all(); folds.append(a)
    FB = boot.FoldBoot([(f["R0"].label.to_numpy(), f["R0"].lesion_id.to_numpy()) for f in folds])
    pc = [f"p{c}" for c in range(C.K)]; rows, recs = [], []; diffs = {}
    names = ["vig_touching_lesion", "vig_elsewhere", "none", "missing"]
    for s in names:
        num = {a: 0 for a in ("R0", "R7")}; den = 0; img = []; npt = {a: 0.0 for a in ("R0", "R7")}; n_img = 0
        for f, Wt in zip(folds, FB.W):
            m = (st.loc[f["R0"].image].to_numpy() == s); img.append(f["R0"][m])
            if not m.any(): continue
            Wm = Wt[:, torch.as_tensor(np.flatnonzero(m), device=boot.DEV)]; den = den + Wm.sum(1)
            for a in ("R0", "R7"):
                err = torch.as_tensor((f[a][pc].to_numpy()[m].argmax(1) != f[a].label.to_numpy()[m]).astype(float), device=boot.DEV, dtype=torch.float64)
                num[a] = num[a] + Wm @ err; npt[a] += float(err.sum())
            n_img += int(m.sum())
        I = pd.concat(img)
        if n_img == 0: rows.append({"stratum": s, "images": 0, "lesions": 0}); continue
        d = ((num["R7"] - num["R0"]) / den).cpu().numpy(); diffs[s] = d; d = d[np.isfinite(d)]
        prev = I.label.value_counts().reindex(range(C.K), fill_value=0)
        row = {"stratum": s, "images": n_img, "lesions": int(I.lesion_id.nunique()), "err_R0": npt["R0"] / n_img, "err_R7": npt["R7"] / n_img,
               "err_diff_R7_minus_R0": (npt["R7"] - npt["R0"]) / n_img, "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)),
               **{f"n_class_{c}": int(prev[c]) for c in range(C.K)}}
        for a in ("R0", "R7"):
            P = pd.concat([f[a][(st.loc[f[a].image].to_numpy() == s)] for f in folds]); pr = P[pc].to_numpy().argmax(1); y = P.label.to_numpy()
            rc = {c: float((pr[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(C.K)}
            row[f"mean_recall_{a}_classes_ge10"] = float(np.nanmean([rc[c] for c in range(C.K) if prev[c] >= 10])) if (prev >= 10).any() else np.nan
            for c in range(C.K): recs.append({"stratum": s, "arm": a, "class": c, "n": int(prev[c]), "recall": rc[c]})
        rows.append(row)
    R = pd.DataFrame(rows)
    for s in names:
        if s in diffs and s != "none":
            dd = diffs[s] - diffs["none"]; dd = dd[np.isfinite(dd)]
            R.loc[R.stratum == s, "interaction_vs_none"] = float(R.loc[R.stratum == s, "err_diff_R7_minus_R0"].iloc[0] - R.loc[R.stratum == "none", "err_diff_R7_minus_R0"].iloc[0])
            R.loc[R.stratum == s, "interaction_lo95"] = float(np.percentile(dd, 2.5)); R.loc[R.stratum == s, "interaction_hi95"] = float(np.percentile(dd, 97.5))
    R.to_csv(C.RES / "e4_strata.csv", index=False); pd.DataFrame(recs).to_csv(C.RES / "e4_recall.csv", index=False)
    md = ["# E4 — natural vignetting strata (descriptive, from E1 predictions; pooled over the five lesion-disjoint test folds)", "",
          "| stratum | images | lesions | error R0 | error R7 | R7 − R0 [95 % lesion-level] | mean recall R0 / R7 (classes ≥ 10) | interaction vs none [95 %] |", "|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        if r.images == 0: md.append(f"| {r.stratum} | 0 | 0 | | | | | |"); continue
        it = f"{r.interaction_vs_none:+.4f} [{r.interaction_lo95:+.4f}, {r.interaction_hi95:+.4f}]" if pd.notna(r.get("interaction_vs_none", np.nan)) else "—"
        md.append(f"| {r.stratum} | {r.images} | {r.lesions} | {r.err_R0:.4f} | {r.err_R7:.4f} | {r.err_diff_R7_minus_R0:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}] | "
                  f"{r.mean_recall_R0_classes_ge10:.4f} / {r.mean_recall_R7_classes_ge10:.4f} | {it} |")
    md += ["", "Class prevalence per stratum: `n_class_*` columns of `e4_strata.csv`; per-class recall: `e4_recall.csv`. The interaction is "
           "estimated, not tested; sparse strata are read from counts and intervals only."]
    open(C.RES / "e4_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md), flush=True); print("E4_DONE", flush=True)


if __name__ == "__main__":
    main()

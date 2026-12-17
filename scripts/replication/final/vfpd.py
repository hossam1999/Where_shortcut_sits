"""A73 Amendments 4 / 5 — vF-img-PD, the paper's single model: vF-img with PanDerm-L as the only encoder.
Blocks: PanDerm-L layers 15 / 18 / 21 (mean patch token) + the final pooled LP feature, each the 8-dihedral-view mean (pdfeat.py), and
the lesion block = PanDerm-L masked + ring views (v8 'pd' D4 features; no DermLIP).  Head, within-class LEACE (eligible flags), grid
(alpha in {0.5, 1}, C in {0.3, 1, 3, 10, 30}) and tie rule = vf.VF / vf.grid unchanged (vF-img, img=True: no metadata).
Step 3: alpha / C on each dataset's validation split by its headline metric -> results/final/step3_pd_choices.json (pushed before
any score); then scored ONCE vs the PanDerm-L probe (gate predictions), Step 3 bootstrap, verdict = Bonferroni-adjusted interval above 0 (A73 am. 6; Holm p reported beside); MSKCC also without
the 249 earlier-used images (complete_untouched.md) -> results/final/step3_pd.csv, step3_pd_scores.csv.gz.
    python vfpd.py choose | score"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, s3, s3prep as P
RES = ROOT / "results/final"; PD = Path("/workspace/data/final/pd"); DS = ("HIBA", "MSKCC", "PATCH16", "Dermnet")


def whole(set_, keys):
    z = np.load(PD / f"{set_}.npz", allow_pickle=True); pos = {str(k): i for i, k in enumerate(z["keys"])}; ix = np.array([pos[str(k)] for k in keys])
    F = z["F"][ix].astype(np.float64); return [F[:, j] for j in range(4)]


def lesion(tag, keys):
    import v8conf as V8
    out = []
    for view in ("masked", "ring"):
        a, order = V8._source(tag, "pd", view); pos = {n: i for i, n in enumerate(order)}; out.append(np.asarray(a[[pos[n] for n in keys]], np.float64))
    return np.concatenate(out, 1)


def blocks(set_, tag, keys): return whole(set_, keys) + [lesion(tag, keys)]


def model(a, C): return VFm.VF(a, C, True)


def data(ds):
    t = P.load_table(ds); y = t.y.to_numpy(); idx = {s: np.flatnonzero((t.split == s).to_numpy()) for s in ("train", "val", "test")}
    return t, y, idx, blocks(f"s3_{ds}", f"s3_{ds}", list(t.image))


def choose():
    out = {}
    for ds in DS:
        t, y, idx, B = data(ds); tr, va = idx["train"], idx["val"]
        a, c, sc = VFm.grid(lambda a, c: s3.ev(ds, y[va], model(a, c).fit([b[tr] for b in B], y[tr]).predict_proba([b[va] for b in B])))
        out[f"{ds}|vF-img-PD"] = {"alpha": a, "C": c, "val_scores": sc, "flags": "none"}; print(ds, a, c, flush=True)
    out["_meta"] = {"rule": "validation split, headline metric (AUROC HIBA / MSKCC, W-F1 PATCH16 / Dermnet); ties -> smaller alpha, then smaller C",
                    "utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    json.dump(out, open(RES / "step3_pd_choices.json", "w"), indent=1); print("PD_CHOICES_DONE", flush=True)


def earlier_used():
    """The 249 MSKCC test images scored before (P16 CBDebug or P6 EPVT test sets), as complete_untouched.md."""
    import glob, re
    def ids(df):
        s = set()
        for x in df.columns:
            v = df[x].astype(str)
            if v.str.contains("ISIC").any(): s |= set(v.str.extract(r"ISIC(?:2019)?_(\d{7})")[0].dropna())
        return s
    R = ROOT / "results/replication/"; u = ids(pd.read_csv(R / "cbdebug/cbdebug_scores.csv.gz"))
    for f in glob.glob(str(R / "epvt/runs/**/*test*.csv.gz"), recursive=True): u |= ids(pd.read_csv(f))
    return u


def pfmt(p, n):
    """Raw two-sided bootstrap p as text: '< 1e-4' when no draw falls on the other side of 0 (am. 6)."""
    return "< 1e-4" if p == 0 else f"{p:.4g}"


def finalize(R):
    """A73 am. 6 verdict rule (one rule).  R: one row per comparison with 'draws' (bootstrap draws of method - comparator), 'family',
    'gate_passed'.  Beaten iff family == primary, gate passed and the lower end of the Bonferroni-adjusted percentile interval
    (2.5/k, 100 - 2.5/k; k = primary rows with a passed gate) is > 0.  Reported beside, never used for the verdict: ordinary 95 %
    interval, raw two-sided p (2 x smaller tail share of usable draws), Holm-adjusted p (primary family), tail counts, usable draws
    (non-finite draws = metric undefined for that resample, counted and excluded)."""
    R = R.copy(); R["draws"] = [np.asarray(d, float)[np.isfinite(d)] for d in R.draws]
    R["n_draws_usable"] = [len(d) for d in R.draws]; R["n_draws_le0"] = [int((d <= 0).sum()) for d in R.draws]; R["n_draws_ge0"] = [int((d >= 0).sum()) for d in R.draws]
    R["p"] = [float(min(1.0, 2 * min(a, b) / n)) for a, b, n in zip(R.n_draws_le0, R.n_draws_ge0, R.n_draws_usable)]
    R["p_text"] = [pfmt(p, n) for p, n in zip(R.p, R.n_draws_usable)]
    R["lo95"] = [np.percentile(d, 2.5) for d in R.draws]; R["hi95"] = [np.percentile(d, 97.5) for d in R.draws]
    for c in ("p_holm", "lo_bonferroni_adj", "hi_bonferroni_adj"): R[c] = np.nan
    R["verdict"] = "reported"; mk = (R.family == "primary") & R.gate_passed.astype(bool); k = int(mk.sum()); R["k_bonferroni"] = k
    if k:
        R.loc[mk, "p_holm"] = s3._holm(R.loc[mk, "p"].to_numpy())
        for i in R.index[mk]: R.loc[i, ["lo_bonferroni_adj", "hi_bonferroni_adj"]] = np.percentile(R.draws[i], [2.5 / k, 100 - 2.5 / k])
        R.loc[mk, "verdict"] = np.where(R.loc[mk, "lo_bonferroni_adj"] > 0, "beaten", "not beaten")   # am. 6: Bonferroni-adjusted interval above 0
    R.loc[(R.family == "primary") & ~R.gate_passed.astype(bool), "verdict"] = "gate not reproduced (descriptive)"
    return R


def score():
    s3.once("step3_pd"); ch = json.load(open(RES / "step3_pd_choices.json")); rows, sc = [], []
    for ds in DS:
        g = json.load(open(RES / f"step3_gate_{ds}.json")); t, y, idx, B = data(ds); tr, te = idx["train"], idx["test"]; yt = y[te]; cl = t.cluster.to_numpy()[te]
        K = s3.NCLS[ds]; m = s3.metric(ds); s = ch[f"{ds}|vF-img-PD"]
        Pa = model(s["alpha"], s["C"]).fit([b[tr] for b in B], y[tr]).predict_proba([b[te] for b in B])
        Pb = pd.read_csv(f"/workspace/data/final/step3/runs/{ds}_panderm_test.csv").set_index("image").loc[t.image.to_numpy()[te]][[f"p{c}" for c in range(K)]].to_numpy()
        for a_, p in (("vF-img-PD", Pa), ("PanDerm-L", Pb)):
            sc.append(pd.DataFrame({"dataset": ds, "arm": a_, "image": t.image.to_numpy()[te], "cluster": cl, "label": yt, **{f"p{c}": p[:, c] for c in range(K)}}))
        subsets = {"all": np.ones(len(te), bool)}
        if ds == "MSKCC":
            used = earlier_used(); iid = t.image.str.extract(r"ISIC_(\d{7})")[0].to_numpy()[te]; keep = ~np.isin(iid, list(used))
            assert (~keep).sum() == 249, (~keep).sum(); subsets["without_249_earlier_used"] = keep
            subsets["not_in_ISIC2018_T12_or_ISIC2019"] = ~t.image.str.extract(r"(ISIC_\d{7})")[0].isin(s3._isic_ids()).to_numpy()[te]
        if ds == "Dermnet":
            fn = t.file.map(lambda f: Path(f).name); subsets["file_name_unique_in_csv"] = (~fn.duplicated(keep=False)).to_numpy()[te]
        for sub, keep in subsets.items():
            pa, pb, d = s3.boot_contrast(yt[keep], cl[keep], Pa[keep], Pb[keep], m)
            rows.append({"dataset": ds, "subset": sub, "n": int(keep.sum()), "metric": m, "method": "vF-img-PD", "comparator": "PanDerm-L probe (their code; gate run)",
                         "family": "primary" if sub == "all" else "reported", "method_val": pa, "comparator_val": pb, "diff": pa - pb,
                         "draws": np.sort(d), "gate_passed": bool(g["reproduced_0.05"]),
                         "gate_value": g["their_code"], "published": g["published"], "alpha": s["alpha"], "C": s["C"]})
            print(ds, sub, round(pa, 4), round(pb, 4), flush=True)
    R = finalize(pd.DataFrame(rows))
    R.drop(columns="draws").to_csv(RES / "step3_pd.csv", index=False); pd.concat(sc).to_csv(RES / "step3_pd_scores.csv.gz", index=False)
    print(R.drop(columns="draws").round(4).to_string(), flush=True); print("S3PD_DONE", flush=True)


if __name__ == "__main__":
    {"choose": choose, "score": score}[sys.argv[1]]()

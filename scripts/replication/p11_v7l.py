"""P11-v7L (A70): the final arm v7L against DCSM's 10 committed final runs on the CheXpert drain benchmark, with DCSM's own frozen
MedImageInsight encoder. DCSM is not re-run.

Data = A62 (`p11_arms.table()`: their csv_data splits, fit 2,307 / val 577, pure 50 + 50 test sets by their dataset.py:192-218 rule).
ROI = the A62 lung template (`p11_arms.rois`, rebuilt here into a scratch directory; area fraction checked against the committed
lung_template_summary.json within 0.005).
v7L (recipe unchanged except the encoder): views [template-masked full frame || armv7.ring_zoom around the template box], each through
DCSM's MedImageInsightTransform and encoder (model.py `_build_encoder("medimageinsight")`), embeddings averaged over armv3.D4;
within-class LEACE (armv4.leace) of Drain on the training images; class-balanced FastLR; C on the A21 grid chosen on the validation
fairness score (A62's criterion). Deterministic: one fit, paired with every DCSM run.
    .venv/bin/python scripts/replication/p11_v7l.py {check,rois,feats,fit,compare}
"""
import gzip, hashlib, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/round8"), str(ROOT / "scripts/replication"), str(ROOT / "scripts/replication/arm_v3"),
                str(ROOT / "scripts/replication/p26_panderm")]
import p11_arms as P11  # noqa: E402

KINA = ROOT / "results/replication/kina"; OUT = KINA / "v7l"; OUT.mkdir(parents=True, exist_ok=True)
W = Path("/workspace/data/p11_v7l"); W.mkdir(parents=True, exist_ok=True)
MII = Path("/workspace/models/MedImageInsights")
SPLITS = P11.SPLITS
TOL_AREA = 0.005


def dcsm_runs():
    """DCSM's 10 committed final runs: {k: DataFrame(test_set, Path, label, drain, score = their fp16 logit)}; logged AUROCs re-asserted."""
    from wtss.stats import binary_auc
    runs = {}
    for k in range(10):
        f = KINA / "scores" / f"dcsm_final_run_{k}.csv.gz"; x = pd.read_csv(f); m = json.loads((KINA / "scores" / f"dcsm_final_run_{k}.json").read_text())
        for ts in ("aligned", "misaligned"):
            q = x[x.test_set == ts]; assert abs(m[f"test/auroc_{ts}"] - binary_auc(q.label.to_numpy(), q.logit.to_numpy())) < 1e-5, (k, ts)
        runs[k] = x.drop(columns=["prob"]).rename(columns={"logit": "score"})
    return runs


# ------------------------------------------------------------------------------------------------------------ checks
def check():
    T = P11.table(); res = {"n": {s: int(len(df)) for s, df in T.items()}}
    assert res["n"] == {"fit": 2307, "val": 577, "test_aligned": 50, "test_misaligned": 50}, res["n"]
    allp = sorted({p for df in T.values() for p in df.Path}); miss = [p for p in allp if not (P11.CX / p).exists()]
    res["unique_paths"] = len(allp); res["missing"] = len(miss); assert not miss, miss[:5]
    dc = dcsm_runs(); ok = True
    for ts in ("aligned", "misaligned"):
        ours = T[f"test_{ts}"].set_index("Path")
        for k, x in dc.items():
            q = x[x.test_set == ts].set_index("Path")
            same = set(q.index) == set(ours.index) and len(q) == 50
            same = same and (q.loc[ours.index, "label"].to_numpy() == ours.y.to_numpy()).all() and (q.loc[ours.index, "drain"].to_numpy() == ours.g.to_numpy()).all()
            ok &= bool(same)
    res["test_paths_equal_dcsm_all_10_runs"] = ok; assert ok
    # cell counts (information only)
    res["cells"] = {s: {f"y{a}_d{int(b)}": int(n) for (a, b), n in df.groupby(["y", "g"]).size().items()} for s, df in T.items()}
    hs = {}
    for rel, want in (("2024.09.27/vision_model/medimageinsigt-v1.0.0.pt", "5eeda63bf616a61664bc95b2c09d3b3d7125209e635678bd3f5f324e9bdb1414"),
                      ("2024.09.27/config.yaml", "fb1ef53988b0128b4ef5ad829862cc80347cc8f4b009cdc70d8534f797c2851c"),
                      ("2024.09.27/language_model/clip_tokenizer_4.16.2/vocab.json", "1cd0c84552bb5ac2d4ba3bc02da0a7c76da4b8cd4764e56a95b8ba6ef86b7a6c"),
                      ("2024.09.27/language_model/clip_tokenizer_4.16.2/merges.txt", "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a")):
        h = hashlib.sha256()
        with open(MII / rel, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
        hs[rel] = {"sha256": h.hexdigest(), "match": h.hexdigest() == want}
    res["weights_sha256"] = hs; assert all(v["match"] for v in hs.values()), hs
    (OUT / "checks.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def rois():
    """A62 template rebuilt with p11_arms.rois (unchanged), written to a scratch dir (the committed summary is never overwritten)."""
    P11.W = W; P11.RES = W
    if not (W / "lung_template_summary.json").exists():
        P11.rois()
    ours = json.loads((W / "lung_template_summary.json").read_text()); ref = json.loads((KINA / "lung_template_summary.json").read_text())
    d = ours["template_area_fraction"] - ref["template_area_fraction"]
    r = {"template_area_fraction": ours["template_area_fraction"], "committed": ref["template_area_fraction"], "diff": d,
         "n_template_images": ours["n_template_images"], "committed_n_template_images": ref["n_template_images"],
         "core_area_fraction": ours["core_area_fraction"], "committed_core": ref["core_area_fraction"], "within_0.005": abs(d) <= TOL_AREA}
    (OUT / "template_check.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1)); assert r["within_0.005"]


# ---------------------------------------------------------------------------------------------------------- features
def feats(batch=32):
    import torch
    from PIL import Image
    import armv3, armv7
    f = W / "v7l_mii_feats.npz"
    if f.exists():
        print("features exist"); return
    os.environ["MEDIMAGEINSIGHT_REPO"] = str(MII); up = Path("/workspace/third_party/kina_calibration_upstream")
    cwd = os.getcwd(); sys.path.insert(0, str(up)); os.chdir(up)
    from model import _build_encoder
    from dataset import MedImageInsightTransform
    os.chdir(cwd)
    enc, nf = _build_encoder("medimageinsight"); enc = enc.cuda().eval(); tf = MedImageInsightTransform(str(MII), augment=False)
    tm = np.load(W / "lung_template512.npz")["template"].astype(np.uint8)
    T = P11.table(); out = {}
    with torch.inference_mode():
        for s, df in T.items():
            V = {}
            for view in ("masked", "ring_zoom"):
                F = []
                for k in range(0, len(df), batch):
                    ims = [np.asarray(P11.rgb(p)) for p in df.Path[k:k + batch]]
                    pil = [Image.fromarray(armv3.mask_image(a, tm)) for a in ims] if view == "masked" else [armv7.ring_zoom(a, tm) for a in ims]
                    x = torch.stack([tf(p) for p in pil]).cuda()
                    F.append((sum(enc(Tr(x)).float() for Tr in armv3.D4) / 8).cpu().numpy())
                V[view] = np.concatenate(F)
            out[s] = np.concatenate([V["masked"], V["ring_zoom"]], 1).astype(np.float32); print("feats", s, out[s].shape, flush=True)
    np.savez(f, **out)


# -------------------------------------------------------------------------------------------------------------- fit
def fit():
    """armv4.fit(eraser='leace') unchanged except the C criterion = validation fairness score (A70/A62); A21 grid. Test scored once."""
    import armv3, armv4
    from fastlr import FastLR
    from sklearn.metrics import roc_auc_score
    T = P11.table(); z = np.load(W / "v7l_mii_feats.npz"); X = {s: z[s] for s in SPLITS}; y = {s: T[s].y.to_numpy().astype(int) for s in SPLITS}
    A = T["fit"].g.to_numpy()[:, None].astype(int)
    used = [j for j in range(A.shape[1]) if all(((A[:, j] == v) & (y["fit"] == c)).sum() >= 3 for v in (0, 1) for c in range(2))]
    assert used == [0], used
    f = armv4.leace(X["fit"], y["fit"], A[:, used]); Z = {s: f(v) for s, v in X.items()}
    mu, sd = Z["fit"].mean(0), Z["fit"].std(0) + 1e-6; Z = {s: ((v - mu) / sd).astype(np.float32) for s, v in Z.items()}
    dec = lambda P: np.log(P[:, 1] + 1e-12) - np.log(P[:, 0] + 1e-12)
    sel, best = [], None
    for C in armv3.CS:   # A21 grid
        clf = FastLR(C, wpow=1.0).fit(Z["fit"], y["fit"]); v, (a1, a2) = P11.fairness(y["val"], dec(clf.predict_proba(Z["val"])), T["val"].g.to_numpy())
        sel.append({"C": C, "val_fairness": float(v), "val_auroc_pos_d1_neg_d0": float(a1), "val_auroc_pos_d0_neg_d1": float(a2)}); print(sel[-1], flush=True)
        if best is None or v > best[0]:
            best = (v, C, clf)
    v, C, clf = best
    frozen = {"C": C, "val_fairness": float(v), "C_edge": "lowest" if C == armv3.CS[0] else "highest" if C == armv3.CS[-1] else "",
              "eraser": "leace", "flags_used": ["Drain"], "grid": list(armv3.CS), "selection": sel}
    (OUT / "frozen.json").write_text(json.dumps(frozen, indent=1)); print("FROZEN", json.dumps(frozen), flush=True)
    # test: scored once, after the fit is frozen
    rows = []
    for ts in ("test_aligned", "test_misaligned"):
        rows.append(pd.DataFrame({"method": "v7L", "test_set": ts.split("_")[1], "Path": T[ts].Path, "label": y[ts], "drain": T[ts].g.astype(int),
                                  "score": dec(clf.predict_proba(Z[ts]))}))
    S = pd.concat(rows, ignore_index=True)
    with gzip.open(OUT / "scores.csv.gz", "wt") as g: S.to_csv(g, index=False, float_format="%.6f")
    for ts in ("aligned", "misaligned"):
        q = S[S.test_set == ts]; print(ts, "AUROC", roc_auc_score(q.label, q.score))


# ------------------------------------------------------------------------------------------------------------ compare
def compare():
    from wtss.stats import boot_p, binary_auc
    from wtss.replication_stats import holm
    import p11_gate_compare as G
    dc = dcsm_runs(); S = pd.read_csv(OUT / "scores.csv.gz"); v = S[["test_set", "Path", "label", "drain", "score"]]
    frozen = json.loads((OUT / "frozen.json").read_text())
    sv = G.summarize({0: v}); sd = G.summarize(dc)
    us = {}
    for i, d in dc.items():
        ua, ud = G.units({0: v})[0], G.units({0: d})[0]
        us[i] = {f"arm_{k}": t for k, t in ua.items()} | {f"dc_{k}": t for k, t in ud.items()}
    r = {}
    for m in ("misaligned", "aligned", "fairness"):
        f = (lambda a, m=m: a[f"arm_{m}"] - a[f"dc_{m}"]) if m != "fairness" else \
            (lambda a: G.hm(a["arm_aligned"], a["arm_misaligned"]) - G.hm(a["dc_aligned"], a["dc_misaligned"]))
        pt, arr = G.crossed(us, f)
        r[m] = {"delta": pt, "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]}
        if m == "misaligned":
            r[m]["p_boot"] = boot_p(arr); arr_m = arr
    old = json.loads((KINA / "comparison.json").read_text())
    fam = [(o["arm"], o["p_boot"]) for o in old if o.get("in_holm_family")] + [("v7L", r["misaligned"]["p_boot"])]
    assert len(fam) == 4, fam
    ph = dict(zip([a for a, _ in fam], holm([p for _, p in fam])))
    rank = sorted(fam, key=lambda t: t[1]).index(("v7L", r["misaligned"]["p_boot"])) + 1; al = 0.05 / (4 - rank + 1)
    hci = [float(np.quantile(arr_m, al / 2)), float(np.quantile(arr_m, 1 - al / 2))]
    v7 = {m: sv[m] for m in ("aligned", "misaligned", "fairness")}; dcs = {m: sd[m] for m in ("aligned", "misaligned", "fairness")}
    fair_ok = v7["fairness"]["mean"] >= dcs["fairness"]["mean"]
    beaten = bool(r["misaligned"]["ci95"][0] > 0 and fair_ok)
    out = {"contract": "A70", "frozen_C": frozen["C"], "C_edge": frozen["C_edge"], "val_fairness": frozen["val_fairness"],
           "v7L": v7, "DCSM_10_runs": dcs, "dcsm_per_run": sd["per_run"], "n_pairs": len(us),
           "delta_misaligned": r["misaligned"], "delta_aligned": r["aligned"], "delta_fairness": r["fairness"],
           "fairness_v7L_ge_dcsm_mean": bool(fair_ok), "fairness_v7L_ge_0.824": bool(v7["fairness"]["mean"] >= 0.824),
           "beaten_A70": beaten,
           "holm_over_4_reference": {"family": dict(fam), "p_holm": ph, "v7L_holm_adjusted_ci95": hci,
                                     "beaten_with_holm": bool(hci[0] > 0 and fair_ok)},
           "bootstrap": {"n_boot": G.N_BOOT, "seed": G.SEED, "scheme": "crossed run x image (p11_gate_compare.crossed)"},
           "disclosure": "A70 was decided after DCSM's reproduced result (A62) and the registered arms' scores on the same test sets were known; "
                         "v7L's recipe was fixed on PanDerm validation data (skin) and had never seen this benchmark. 50-image test sets."}
    (OUT / "comparison.json").write_text(json.dumps(out, indent=1))
    c = lambda d: f"{d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"
    dd = lambda d: f"{d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    md = ["# P11-v7L — v7L vs DCSM on the CheXpert drain benchmark (A70)", "",
          "v7L = [lung-template-masked frame ‖ ring zoom around the template box] through DCSM's frozen MedImageInsight, D4-averaged, "
          f"within-class LEACE of Drain (training images), class-balanced logistic regression; C = {frozen['C']} (A21 grid, validation "
          f"fairness {frozen['val_fairness']:.3f}{', grid edge: ' + frozen['C_edge'] if frozen['C_edge'] else ''}). One deterministic fit, "
          "paired with each of DCSM's 10 committed final runs (not re-run). Crossed run × image bootstrap 95 % CIs (10,000). Test sets: 50 + 50 images.", "",
          "| method | aligned AUROC [CI] | **misaligned AUROC** [CI] | fairness score [CI] |", "|---|---|---|---|",
          f"| v7L (MedImageInsight) | {c(v7['aligned'])} | **{c(v7['misaligned'])}** | {c(v7['fairness'])} |",
          f"| DCSM (10 committed runs) | {c(dcs['aligned'])} | **{c(dcs['misaligned'])}** | {c(dcs['fairness'])} |", "",
          "| Δ (v7L − DCSM) | misaligned (primary) | aligned | fairness |", "|---|---|---|---|",
          f"| paired [95 % CI] | **{dd(r['misaligned'])}** (p {r['misaligned']['p_boot']:.4f}) | {dd(r['aligned'])} | {dd(r['fairness'])} |", "",
          f"**A70 verdict: {'BEATEN' if beaten else 'not beaten'}** — CI of Δ misaligned {'above' if r['misaligned']['ci95'][0] > 0 else 'not above'} 0; "
          f"fairness {v7['fairness']['mean']:.3f} {'≥' if fair_ok else '<'} DCSM {dcs['fairness']['mean']:.3f}.", "",
          f"Reference (Holm over A62's arms a, b, d + v7L): v7L p_Holm {ph['v7L']:.4f}, Holm-adjusted CI [{hci[0]:+.3f}, {hci[1]:+.3f}] → "
          f"{'beaten' if out['holm_over_4_reference']['beaten_with_holm'] else 'not beaten'}.", "",
          "Disclosure (A70): " + out["disclosure"]]
    (OUT / "comparison.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    {"check": check, "rois": rois, "feats": feats, "fit": fit, "compare": compare}[sys.argv[1]]()

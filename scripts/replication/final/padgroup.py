"""A73 amendment 6, item 2 (label: reported; these folds were used by earlier versions).  vF-img-PD on the v16 patient-separated
PAD-UFES-20 folds, vs the PanDerm-L probe refitted per fold with PanDerm's linear_eval.py and both DermLIP probes refitted with Derm1M's
linear_eval.py (e7.their), on identical rows.
Folds: v16.patient_folds(y, cluster) in v13's E7 order, verified before fitting: 2,298 images, 1,373 patients, assignment sha1
9cc2d81c00ab..., zero shared patients between partitions, one held-out prediction per image.  Fold k: test k, validation k + 1 (mod 5),
training the rest.  vF-img-PD: alpha / C on that fold's validation rows by accuracy (frozen grid / tie rule), fit on training rows.
Primary measure: pooled out-of-fold accuracy; also W-F1, macro-F1, per-class recall and support, fixes / breaks.  Paired bootstrap of
patients within their held-out folds (boot.lesion_weights per fold, 10,000, seed 20261215), pooled metric per draw.  Sensitivity: the
same without the 32 images of the 16 byte-identical PAD pairs.
    python padgroup.py runs | score"""
import hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v16"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, vfpd
RES = ROOT / "results/final"; W = Path("/workspace/data/final/padgroup"); W.mkdir(parents=True, exist_ok=True)
PADIMG = Path("/workspace/data/final/a3/PAD/pad-ufes/images"); SEED = 20261215
META = Path("/workspace/data/p27_padufes/metadata.csv")      # PAD-UFES-20 metadata.csv (img_id, diagnostic)


def pad_classes(d=None):
    """Integer label -> diagnosis for the E7 / DermFM-Zero LP PAD encoding, derived by joining the E7 image ids with PAD-UFES-20
    metadata.csv (diagnostic).  Asserts a one-to-one map and class counts equal to metadata.csv.  (Replaces a hard-coded alphabetical
    list that was wrong; engineering correction 2026-12-17.)"""
    import v13 as V
    d = V.e7_meta("PAD") if d is None else d; m = pd.read_csv(META)[["img_id", "diagnostic"]]
    j = d.merge(m, left_on="image", right_on="img_id", how="left", validate="one_to_one"); assert j.diagnostic.notna().all() and len(j) == len(d)
    pairs = j.groupby("label").diagnostic.agg(lambda s: sorted(set(s)))
    assert all(len(v) == 1 for v in pairs) and len({v[0] for v in pairs}) == len(pairs) == 6, pairs.to_dict()
    cls = [pairs[c][0] for c in range(6)]; cnt = m.diagnostic.value_counts()
    assert all(int((d.label == c).sum()) == int(cnt[cls[c]]) for c in range(6)), (cls, cnt.to_dict())
    assert cls == ["NEV", "BCC", "ACK", "SEK", "SCC", "MEL"], cls
    return cls


CLS = None    # set from pad_classes() where needed (never hard-coded)


def folds():
    import v13 as V, v16 as P16
    d = V.e7_meta("PAD"); y = d.label.to_numpy(); g = d.cluster.astype(str).to_numpy(); fo = np.full(len(d), -1); spl = []
    for k, (tr, va, te) in enumerate(P16.patient_folds(y, g)): fo[te] = k; spl.append((tr, va, te))
    sha = hashlib.sha1(fo.tobytes()).hexdigest()
    assert len(d) == 2298 and len(set(g)) == 1373 and sha.startswith("9cc2d81c00ab"), (len(d), len(set(g)), sha)
    for tr, va, te in spl:
        assert not (set(g[tr]) & set(g[va]) or set(g[tr]) & set(g[te]) or set(g[va]) & set(g[te]))
    assert (fo >= 0).all() and np.bincount(fo).sum() == len(d)
    return d, y, g, fo, spl, sha


def dup32(d):
    h = [hashlib.sha1(open(PADIMG / n, "rb").read()).hexdigest() for n in d.image]; s = pd.Series(h); dup = s.duplicated(keep=False).to_numpy()
    assert dup.sum() == 32 and s[dup].nunique() == 16, (dup.sum(), s[dup].nunique()); return dup


def runs():
    """Per fold: PanDerm-L probe (their linear_eval.py, nb_classes 6) and both DermLIP probes (e7.their); test predictions saved."""
    import common as C, e7
    d, y, g, fo, spl, sha = folds(); print("folds verified", sha, flush=True)
    for k, (tr, va, te) in enumerate(spl):
        split = np.array(["train"] * len(d), object); split[va] = "val"; split[te] = "test"
        out = W / f"panderm_fold{k}.csv"
        if not out.exists():
            od = W / f"pd_fold{k}"; od.mkdir(exist_ok=True); cv = od / f"padfold{k}.csv"
            pd.DataFrame({"image": d.image, "label": y, "binary_label": y, "split": split}).to_csv(cv, index=False)
            cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "6", "--percent_data", "1.0", "--num_workers", "4",
                   "--csv_filename", "res.csv", "--output_dir", str(od), "--csv_path", str(cv), "--root_path", str(PADIMG) + "/",
                   "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
            r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(od / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
            if r.returncode != 0: sys.exit("PD_FOLD_FAILED " + r.stderr[-1500:])
            _save(pd.read_csv(od / f"{cv.stem}.csv"), d.image.to_numpy()[te], out); print("panderm fold", k, flush=True)
        for model in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B"):
            out = W / f"{model}_fold{k}.csv"
            if out.exists(): continue
            cv = W / f"dl_fold{k}.csv"; pd.DataFrame({"image_path": d.image_path, "label": y, "split": split}).to_csv(cv, index=False)
            _, pred = e7.their(model, str(cv), f"final_padgroup_{model}_fold{k}"); _save(pred, d.image.to_numpy()[te], out); print(model, "fold", k, flush=True)
    print("PADGROUP_RUNS_DONE", flush=True)


def _save(pred, names, out):
    p = pred.assign(image=pred.filename.astype(str).str.split("/").str[-1]).set_index("image").loc[list(names)]
    pd.DataFrame({"image": names, **{f"p{c}": p[f"probability_class_{c}"].to_numpy() for c in range(6)}}).to_csv(out, index=False)


def _pooled_boot(y, P, g, fo, keep, B=10000):
    import boot
    rng = np.random.default_rng(SEED); Ws, ys, Ps = [], [], []
    for k in range(5):
        m = (fo == k) & keep; Ws.append(boot.lesion_weights(g[m], B, rng)); ys.append(y[m]); Ps.append(P[m])
    import torch
    Wt = torch.cat([torch.as_tensor(w) for w in Ws], 1) if not hasattr(Ws[0], "device") else torch.cat(Ws, 1)
    return boot.metrics_w(np.concatenate(ys), np.concatenate(Ps), Wt, which=("wf1", "bacc"))


def score():
    import vfpd as _
    from sklearn.metrics import f1_score
    stamp = RES / "scored" / "padgroup.started"
    if stamp.exists(): sys.exit("padgroup already scored once")
    stamp.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + "\n")
    d, y, g, fo, spl, sha = folds(); keys = list(d.image); B = vfpd.blocks("pad", "pad_e7", keys); dup = dup32(d)
    P = {"vF-img-PD": np.zeros((len(d), 6))}; ch = []
    for k, (tr, va, te) in enumerate(spl):
        a, c, sc = VFm.grid(lambda a, c: VFm.score("accuracy", y[va], VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr]).predict_proba([b[va] for b in B])))
        P["vF-img-PD"][te] = VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr]).predict_proba([b[te] for b in B]); ch.append({"fold": k, "alpha": a, "C": c, "val_scores": sc})
        print("fold", k, a, c, flush=True)
    for name, f in (("PanDerm-L probe", "panderm"), ("DermLIP_ViT-B-16 probe", "DermLIP_ViT-B-16"), ("DermLIP_PanDerm-B probe", "DermLIP_PanDerm-B")):
        if not all((W / f"{f}_fold{k}.csv").exists() for k in range(5)): continue
        P[name] = np.zeros((len(d), 6))
        for k, (_, _, te) in enumerate(spl): P[name][te] = pd.read_csv(W / f"{f}_fold{k}.csv").set_index("image").loc[d.image.to_numpy()[te]][[f"p{c}" for c in range(6)]].to_numpy()
    rows, recs = [], []; CLS = pad_classes(d)
    for sub, keep in (("all 2,298", np.ones(len(d), bool)), ("without the 32 byte-identical images", ~dup)):
        bm = {n: _pooled_boot(y, p, g, fo, keep) for n, p in P.items()}
        for n, p in P.items():
            pr = p[keep].argmax(1); yt = y[keep]
            recs.append({"subset": sub, "method": n, "n": int(keep.sum()), "accuracy": float((pr == yt).mean()), "w_f1": float(f1_score(yt, pr, average="weighted")),
                         "macro_f1": float(f1_score(yt, pr, average="macro")), **{f"recall_{CLS[c]}": float((pr[yt == c] == c).mean()) for c in range(6)},
                         **{f"support_{CLS[c]}": int((yt == c).sum()) for c in range(6)}})
        a = "vF-img-PD"; pa = P[a][keep].argmax(1); yt = y[keep]
        for n in [x for x in P if x != a]:
            pb = P[n][keep].argmax(1)
            for m_, key, sgn in (("accuracy", "err", -1), ("w_f1", "wf1", 1), ("bacc (macro recall)", "bacc", 1)):
                dd = (sgn * (bm[a][key] - bm[n][key])).cpu().numpy(); dd = dd[np.isfinite(dd)]
                va_ = {"accuracy": (pa == yt).mean(), "w_f1": f1_score(yt, pa, average="weighted"), "bacc (macro recall)": np.mean([(pa[yt == c] == c).mean() for c in range(6)])}[m_]
                vb_ = {"accuracy": (pb == yt).mean(), "w_f1": f1_score(yt, pb, average="weighted"), "bacc (macro recall)": np.mean([(pb[yt == c] == c).mean() for c in range(6)])}[m_]
                n0 = int((dd <= 0).sum()); n1 = int((dd >= 0).sum()); p = min(1.0, 2 * min(n0, n1) / len(dd))
                rows.append({"subset": sub, "method": a, "comparator": n, "metric": m_, "method_val": float(va_), "comparator_val": float(vb_), "diff": float(va_ - vb_),
                             "lo95": float(np.percentile(dd, 2.5)), "hi95": float(np.percentile(dd, 97.5)), "p": p, "p_text": "< 1e-4" if p == 0 else f"{p:.4g}",
                             "n_draws_usable": len(dd), "fixes": int(((pa == yt) & (pb != yt)).sum()), "breaks": int(((pa != yt) & (pb == yt)).sum()), "label": "reported"})
    meta = {"fold_assignment_sha1": sha, "n_images": len(d), "n_patients": int(len(set(g))), "choices": ch, "bootstrap": "patients within held-out folds, pooled metric, 10,000, seed 20261215"}
    pd.DataFrame(rows).to_csv(RES / "padgroup_vfimgpd.csv", index=False); pd.DataFrame(recs).to_csv(RES / "padgroup_vfimgpd_metrics.csv", index=False)
    json.dump(meta, open(RES / "padgroup_vfimgpd.json", "w"), indent=1)
    pd.DataFrame({"image": d.image, "patient": g, "fold": fo, "label": y, **{f"{n}|p{c}": P[n][:, c] for n in P for c in range(6)}}).to_csv(RES / "padgroup_vfimgpd_scores.csv.gz", index=False)
    print(pd.DataFrame(recs).round(4).to_string(), "\n", pd.DataFrame(rows).round(4).to_string(), flush=True)



def fix_metrics():
    """Engineering correction: rebuild padgroup_vfimgpd_metrics.csv from the SAVED predictions only (no fit, no score, markers untouched).
    Overall metrics and the comparison file must come out identical."""
    from sklearn.metrics import f1_score
    d, y, g, fo, spl, sha = folds(); dup = dup32(d); CLS = pad_classes(d)
    S = pd.read_csv(RES / "padgroup_vfimgpd_scores.csv.gz"); assert (S.image.to_numpy() == d.image.to_numpy()).all() and (S.label.to_numpy() == y).all()
    names = list(dict.fromkeys(c.split("|")[0] for c in S.columns if "|p" in c)); P = {n: S[[f"{n}|p{c}" for c in range(6)]].to_numpy() for n in names}
    old = pd.read_csv(RES / "padgroup_vfimgpd_metrics.csv"); C = pd.read_csv(RES / "padgroup_vfimgpd.csv"); recs = []
    for sub, keep in (("all 2,298", np.ones(len(d), bool)), ("without the 32 byte-identical images", ~dup)):
        for n, p in P.items():
            pr = p[keep].argmax(1); yt = y[keep]
            recs.append({"subset": sub, "method": n, "n": int(keep.sum()), "accuracy": float((pr == yt).mean()), "w_f1": float(f1_score(yt, pr, average="weighted")),
                         "macro_f1": float(f1_score(yt, pr, average="macro")), **{f"recall_{CLS[c]}": float((pr[yt == c] == c).mean()) for c in range(6)},
                         **{f"support_{CLS[c]}": int((yt == c).sum()) for c in range(6)}})
            bacc = np.mean([(pr[yt == c] == c).mean() for c in range(6)])
            for m_, v in (("accuracy", recs[-1]["accuracy"]), ("w_f1", recs[-1]["w_f1"]), ("bacc (macro recall)", bacc)):
                cc = C[(C.subset == sub) & (C.metric == m_)]
                got = cc.method_val if n == "vF-img-PD" else cc[cc.comparator == n].comparator_val
                assert len(got) and np.allclose(got, v, rtol=0, atol=1e-12), (sub, n, m_)
    R = pd.DataFrame(recs)
    for k in ("subset", "method", "n"): assert (R[k].to_numpy() == old[k].to_numpy()).all()
    for k in ("accuracy", "w_f1", "macro_f1"): assert np.allclose(R[k], old[k], rtol=0, atol=1e-12), k
    assert sorted(R.filter(like="recall_").sum(1).round(10)) == sorted(old.filter(like="recall_").sum(1).round(10))   # same values, relabelled
    R.to_csv(RES / "padgroup_vfimgpd_metrics.csv", index=False); print(R.round(4).to_string(), flush=True); print("PADGROUP_METRICS_FIXED", CLS, flush=True)


if __name__ == "__main__":
    {"runs": runs, "score": score, "fix_metrics": fix_metrics, "classes": lambda: print(pad_classes()), "check": lambda: print(folds()[-1], dup32(folds()[0]).sum())}[sys.argv[1]]()

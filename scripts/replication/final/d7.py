"""A73 Amendment 15 + addenda 1-2: vF-img-PD and vF-img-PD-LA on Derm7pt c (PanDerm archive split, Kaggle images), and the PAD
patient-separated rows for the tau rule (marked "*").
vF-img-PD-LA (Menon et al., ICLR 2021, post-hoc): decision = argmax_c P[c] / pi_c^tau, pi = training-split class frequencies;
probabilities unchanged.  tau rule: on the validation split only, tau in {0, 0.5, 1}; the tau with the highest balanced accuracy among
those whose accuracy is at most 1 pp below tau = 0's; ties -> smaller tau.  Same rule for every comparator, each on its own validation
predictions.
Derm7pt c: table / symlinks (prep), U-Net masks + PanDerm-L W / L features (s3prep / pdfeat, run by the queue), gate = PanDerm-L probe with
their linear_eval.py on atlas-clinical-all.csv unchanged (AUROC within 0.05 of 0.876), valrun = the same code with test = val + test
(identical training rows; its test part is asserted equal to the gate's) for the probe's validation probabilities, choose (alpha / C, tau;
pushed before any score), score once:
  Family 1: vF-img-PD vs PanDerm-L probe, AUROC, case bootstrap 10,000 seed 20261215; beaten iff Bonferroni interval (k = passed gates) > 0.
  Family 2: vF-img-PD-LA vs PanDerm-L-probe-LA on accuracy AND balanced accuracy; beaten iff both Bonferroni intervals (k = 2 x passed
  gates) > 0.  Per-class recall / precision, confusion matrices, chosen tau.
PAD "*": per fold k, every method's validation-fold probabilities (vF-img-PD refit at its recorded alpha / C; the probes rerun with their
code with test = validation + test fold, test part asserted equal to the saved predictions), tau by the rule, LA decisions on the test fold.
    python d7.py prep | gate | valrun | choose | score | pad_val | pad_star"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v16"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
RES = ROOT / "results/final"; DS = "Derm7ptC"; S3 = Path("/workspace/data/final/step3"); D = S3 / DS
SRC_CSV = Path("/workspace/data/derm7pt/panderm_split/Derm7pt__atlas-clinical-all.csv"); KIMG = Path("/workspace/data/derm7pt/kaggle/x/release_v0/images")
RUNS = S3 / "runs"; TARGET = ("auroc", 0.876); TAUS = (0.0, 0.5, 1.0); SEED = 20261215; B = 10000
PADW = Path("/workspace/data/final/padgroup"); STAR = "*"


# ---------------------------------------------------------------- tau rule
def la_decide(P, prior, tau): return np.argmax(np.log(np.clip(P, 1e-300, None)) - tau * np.log(prior)[None, :], 1)


def la_scores(P, prior, tau):
    """Row-normalised adjusted scores: argmax = LA decision (for the bootstrap of accuracy / balanced accuracy)."""
    s = np.log(np.clip(P, 1e-300, None)) - tau * np.log(prior)[None, :]; s = np.exp(s - s.max(1, keepdims=True)); return s / s.sum(1, keepdims=True)


def acc_bacc(y, pr, K):
    rec = [(pr[y == c] == c).mean() for c in range(K) if (y == c).any()]; return float((pr == y).mean()), float(np.mean(rec))


def choose_tau(y, P, prior):
    K = P.shape[1]; sc = {t: acc_bacc(y, la_decide(P, prior, t), K) for t in TAUS}; a0 = sc[0.0][0]
    ok = [t for t in TAUS if sc[t][0] >= a0 - 0.01 - 1e-12]; best = max(sc[t][1] for t in ok); tau = min(t for t in ok if sc[t][1] == best)
    return tau, {str(t): {"accuracy": sc[t][0], "bacc": sc[t][1]} for t in TAUS}


def per_class(y, pr, names):
    from sklearn.metrics import confusion_matrix
    K = len(names); cm = confusion_matrix(y, pr, labels=range(K))
    rec = {f"recall_{names[c]}": float(cm[c, c] / cm[c].sum()) if cm[c].sum() else float("nan") for c in range(K)}
    pre = {f"precision_{names[c]}": float(cm[c, c] / cm[:, c].sum()) if cm[:, c].sum() else float("nan") for c in range(K)}
    return rec, pre, cm


# ---------------------------------------------------------------- Derm7pt c data
def prep():
    import shutil
    D.mkdir(parents=True, exist_ok=True); (D / "images").mkdir(exist_ok=True); shutil.copy(SRC_CSV, D / "atlas-clinical-all.csv")
    d = pd.read_csv(D / "atlas-clinical-all.csv"); kmap = {p.name.lower(): p for p in KIMG.rglob("*") if p.suffix.lower() == ".jpg"}
    assert len(kmap) == 2013 and d.image.is_unique and d.image.str.lower().isin(kmap).all()
    for n in d.image:
        l = D / "images" / n
        if not l.exists(): l.symlink_to(kmap[n.lower()])
    t = pd.DataFrame({"image": d.image, "file": [str(D / "images" / n) for n in d.image], "y": d.binary_label.astype(int), "split": d.split, "cluster": d.case.astype(str)})
    assert (d.label == d.binary_label).all() and t.y.isin([0, 1]).all(); t.to_csv(D / "table.csv", index=False)
    print("D7_PREP", len(t), t.split.value_counts().to_dict(), t.groupby("split").y.sum().to_dict(), flush=True)


def _their(csv, tag):
    import common as C
    od = RUNS / tag; od.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "2", "--percent_data", "1.0", "--num_workers", "5",
           "--csv_filename", f"PanDerm_Large_LP_{tag}.csv", "--output_dir", str(od), "--csv_path", str(csv), "--root_path", str(D / "images") + "/",
           "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
    r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(od / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
    if r.returncode != 0: sys.exit(f"THEIR_RUN_FAILED {tag} " + r.stderr[-1500:])
    return pd.read_csv(od / f"{Path(csv).stem}.csv"), pd.read_csv(od / f"PanDerm_Large_LP_{tag}.csv").iloc[-1].to_dict()


def table(): return pd.read_csv(D / "table.csv")


def gate():
    import s3, vf as VFm
    m = RES / "scored" / "d7_gate.started"; assert not m.exists(), "gate already run"; m.parent.mkdir(exist_ok=True); m.write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
    pred, res = _their(D / "atlas-clinical-all.csv", "d7c_gate"); t = table(); te = t[t.split == "test"]; Pp = s3.probs(pred, te.file, 2)
    val = VFm.score("auroc", te.y.to_numpy(), Pp)
    g = {"dataset": "Derm7pt c", "metric": "auroc", "published": TARGET[1], "source": "Suppl. Data Table 4, PDF p. 3", "their_code": val, "diff": val - TARGET[1],
         "reproduced_0.05": bool(abs(val - TARGET[1]) <= 0.05), "their_results_csv": {k: str(v) for k, v in res.items()}}
    pd.DataFrame({"image": te.image.to_numpy(), "p0": Pp[:, 0], "p1": Pp[:, 1]}).to_csv(RUNS / "d7c_panderm_test.csv", index=False)
    json.dump(g, open(RES / "d7_gate.json", "w"), indent=1); print("D7_GATE", g, flush=True)


def valrun():
    """Their code again, same training rows, test = validation + test rows: the probe's validation probabilities."""
    import s3
    d = pd.read_csv(D / "atlas-clinical-all.csv"); d2 = d.assign(split=d.split.replace({"val": "test"}))
    d2 = pd.concat([d2, d[d.split == "val"]], ignore_index=True)        # their code also builds a val set: keep the val rows there too
    cv = RUNS / "d7c_valrun" / "atlas-clinical-valtest.csv"; cv.parent.mkdir(parents=True, exist_ok=True); d2.to_csv(cv, index=False)
    pred, _ = _their(cv, "d7c_valrun"); t = table()
    for s, out in (("val", "d7c_panderm_val.csv"), ("test", "d7c_panderm_test_valrun.csv")):
        r = t[t.split == s]; P = s3.probs(pred, r.file, 2); pd.DataFrame({"image": r.image.to_numpy(), "p0": P[:, 0], "p1": P[:, 1]}).to_csv(RUNS / out, index=False)
    a = pd.read_csv(RUNS / "d7c_panderm_test.csv"); b = pd.read_csv(RUNS / "d7c_panderm_test_valrun.csv")
    dmax = float(np.abs(a.p1.to_numpy() - b.p1.to_numpy()).max()); assert (a.image == b.image).all() and dmax < 1e-4, ("valrun test part differs from the gate", dmax)
    print("D7_VALRUN_OK max |diff| on test rows", f"{dmax:.2e}", flush=True)


def data():
    import vfpd
    t = table(); y = t.y.to_numpy(); idx = {s: np.flatnonzero((t.split == s).to_numpy()) for s in ("train", "val", "test")}
    return t, y, idx, vfpd.blocks(f"s3_{DS}", f"s3_{DS}", list(t.image))


def choose():
    import vf as VFm, s3
    t, y, idx, Bk = data(); tr, va = idx["train"], idx["val"]; prior = np.bincount(y[tr], minlength=2) / len(tr)
    a, c, sc = VFm.grid(lambda a, c: VFm.score("auroc", y[va], VFm.VF(a, c, True).fit([b[tr] for b in Bk], y[tr]).predict_proba([b[va] for b in Bk])))
    m = VFm.VF(a, c, True).fit([b[tr] for b in Bk], y[tr]); Pv = m.predict_proba([b[va] for b in Bk])
    pv = pd.read_csv(RUNS / "d7c_panderm_val.csv"); assert (pv.image.to_numpy() == t.image.to_numpy()[va]).all(); Pp = pv[["p0", "p1"]].to_numpy()
    ta, sa = choose_tau(y[va], Pv, prior); tb, sb = choose_tau(y[va], Pp, prior)
    out = {"Derm7pt c|vF-img-PD": {"alpha": a, "C": c, "val_auroc": sc, "flags": "none (no eligible flags; LEACE inactive)", "leace_flags_used": len(m.used or [])},
           "Derm7pt c|vF-img-PD-LA": {"tau": ta, "val": sa}, "Derm7pt c|PanDerm-L-probe-LA": {"tau": tb, "val": sb},
           "_meta": {"prior_train": prior.tolist(), "tau_rule": "val only; tau in {0, 0.5, 1}; max BACC among tau with ACC >= ACC(tau=0) - 0.01; ties -> smaller tau",
                     "alpha_C_rule": "val AUROC (headline, binary); ties -> smaller alpha, then smaller C", "utc": time.strftime("%F %H:%M", time.gmtime())}}
    json.dump(out, open(RES / "d7_choices.json", "w"), indent=1); print("D7_CHOICES", a, c, ta, tb, flush=True)


def _boot(y, cl, Pa, Pb, key):
    import boot
    rng = np.random.default_rng(SEED); W = boot.lesion_weights(cl, B, rng); which = ("auroc_w",) if key == "auroc" else (); d = []; sgn = -1 if key == "err" else 1
    for i in range(0, B, 1000):
        Wi = W[i:i + 1000]; d.append((sgn * (boot.metrics_w(y, Pa, Wi, which=which)[key] - boot.metrics_w(y, Pb, Wi, which=which)[key])).cpu().numpy())
    d = np.concatenate(d); nf = int((~np.isfinite(d)).sum()); return d[np.isfinite(d)], nf


def _row(fam, name, metric, va, vb, d, k, gate_ok, extra=None):
    lo, hi = (np.percentile(d, 2.5 / k), np.percentile(d, 100 - 2.5 / k)) if k else (np.nan, np.nan)
    n0, n1 = int((d <= 0).sum()), int((d >= 0).sum()); p = min(1.0, 2 * min(n0, n1) / len(d))
    r = {"family": fam, "dataset": "Derm7pt c (PanDerm archive split; Kaggle images)", "comparison": name, "metric": metric, "method_val": va, "comparator_val": vb, "diff": va - vb,
         "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)), "k_bonferroni": k, "lo_bonferroni_adj": float(lo), "hi_bonferroni_adj": float(hi),
         "p": p, "p_text": "< 1e-4" if p == 0 else f"{p:.4g}", "n_draws_usable": len(d), "n_draws_le0": n0, "n_draws_ge0": n1, "gate_passed": gate_ok}
    r.update(extra or {}); return r


def score():
    import vf as VFm
    m = RES / "scored" / "d7_score.started"; assert not m.exists(), "Derm7pt already scored once"; m.write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
    g = json.load(open(RES / "d7_gate.json")); ch = json.load(open(RES / "d7_choices.json")); ok = bool(g["reproduced_0.05"]); k1 = 1 if ok else 0
    t, y, idx, Bk = data(); tr, te = idx["train"], idx["test"]; prior = np.array(ch["_meta"]["prior_train"]); c = ch["Derm7pt c|vF-img-PD"]
    Pa = VFm.VF(c["alpha"], c["C"], True).fit([b[tr] for b in Bk], y[tr]).predict_proba([b[te] for b in Bk])
    pb = pd.read_csv(RUNS / "d7c_panderm_test.csv"); assert (pb.image.to_numpy() == t.image.to_numpy()[te]).all(); Pb = pb[["p0", "p1"]].to_numpy()
    yt = y[te]; cl = t.cluster.astype(str).to_numpy()[te]; ta = ch["Derm7pt c|vF-img-PD-LA"]["tau"]; tb = ch["Derm7pt c|PanDerm-L-probe-LA"]["tau"]
    rows = []
    d, nf = _boot(yt, cl, Pa, Pb, "auroc"); r = _row("Family 1", "vF-img-PD vs PanDerm-L probe", "auroc", VFm.score("auroc", yt, Pa), VFm.score("auroc", yt, Pb), d, k1, ok, {"n_draws_nonfinite": nf})
    r["verdict"] = ("beaten" if r["lo_bonferroni_adj"] > 0 else "not beaten") if ok else "gate not reproduced (descriptive)"; rows.append(r)
    Sa, Sb = la_scores(Pa, prior, ta), la_scores(Pb, prior, tb); k2 = 2 * k1; f2 = []
    for metric, key in (("accuracy", "err"), ("balanced accuracy", "bacc")):
        d, nf = _boot(yt, cl, Sa, Sb, key); va, vb = acc_bacc(yt, Sa.argmax(1), 2), acc_bacc(yt, Sb.argmax(1), 2); j = 0 if metric == "accuracy" else 1
        f2.append(_row("Family 2", "vF-img-PD-LA vs PanDerm-L-probe-LA", metric, va[j], vb[j], d, k2, ok, {"n_draws_nonfinite": nf, "tau_method": ta, "tau_comparator": tb}))
    v2 = ("beaten" if all(r["lo_bonferroni_adj"] > 0 for r in f2) else "not beaten") if ok else "gate not reproduced (descriptive)"
    for r in f2: r["verdict"] = v2 + " (both metrics required)"
    rows += f2; R = pd.DataFrame(rows); R.to_csv(RES / "d7_results.csv", index=False)
    names = ["other", "melanoma"]; det = []; cms = {}
    for n, P, tau in (("vF-img-PD", Pa, 0.0), ("PanDerm-L probe", Pb, 0.0), ("vF-img-PD-LA", Pa, ta), ("PanDerm-L-probe-LA", Pb, tb)):
        pr = la_decide(P, prior, tau); rec, pre, cm = per_class(yt, pr, names); a_, b_ = acc_bacc(yt, pr, 2)
        det.append({"method": n, "tau": tau, "accuracy": a_, "bacc": b_, "auroc": VFm.score("auroc", yt, P), **rec, **pre}); cms[n] = cm.tolist()
    pd.DataFrame(det).to_csv(RES / "d7_perclass.csv", index=False); json.dump({"labels (rows true, cols predicted)": names, **cms}, open(RES / "d7_confusion.json", "w"), indent=1)
    pd.DataFrame({"image": t.image.to_numpy()[te], "case": cl, "label": yt, "vfimgpd_p1": Pa[:, 1], "probe_p1": Pb[:, 1]}).to_csv(RES / "d7_scores.csv.gz", index=False)
    print(R.round(4).to_string(), "\n", pd.DataFrame(det).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- PAD "*"
PROBES = (("PanDerm-L probe", "panderm"), ("DermLIP_ViT-B-16 probe", "DermLIP_ViT-B-16"), ("DermLIP_PanDerm-B probe", "DermLIP_PanDerm-B"))


def pad_val():
    """Validation-fold probabilities of the three probes: their code, same training rows, test = validation + test fold."""
    import padgroup as PG, common as C, e7
    d, y, g, fo, spl, sha = PG.folds()
    for k, (tr, va, te) in enumerate(spl):
        split = np.array(["train"] * len(d), object); split[va] = "test"; split[te] = "test"
        out = PADW / f"panderm_fold{k}_valtest.csv"
        if not out.exists():
            od = PADW / f"pd_fold{k}_valtest"; od.mkdir(exist_ok=True); cv = od / f"padfold{k}vt.csv"
            df = pd.DataFrame({"image": d.image, "label": y, "binary_label": y, "split": split})
            pd.concat([df, df.iloc[va].assign(split="val")], ignore_index=True).to_csv(cv, index=False)
            cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "6", "--percent_data", "1.0", "--num_workers", "4",
                   "--csv_filename", "res.csv", "--output_dir", str(od), "--csv_path", str(cv), "--root_path", str(PG.PADIMG) + "/",
                   "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
            r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(od / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
            if r.returncode != 0: sys.exit("PD_FOLD_VT_FAILED " + r.stderr[-1500:])
            PG._save(pd.read_csv(od / f"{cv.stem}.csv"), d.image.to_numpy()[np.r_[va, te]], out); print("panderm valtest fold", k, flush=True)
        for model in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B"):
            out = PADW / f"{model}_fold{k}_valtest.csv"
            if out.exists(): continue
            cv = PADW / f"dl_fold{k}_valtest.csv"; df = pd.DataFrame({"image_path": d.image_path, "label": y, "split": split})
            pd.concat([df, df.iloc[va].assign(split="val")], ignore_index=True).to_csv(cv, index=False)
            _, pred = e7.their(model, str(cv), f"final_padgroup_{model}_fold{k}_valtest"); PG._save(pred, d.image.to_numpy()[np.r_[va, te]], out); print(model, "valtest fold", k, flush=True)
    for k, (tr, va, te) in enumerate(spl):                                                # test parts must equal the saved fold predictions
        for _, f in PROBES:
            a = pd.read_csv(PADW / f"{f}_fold{k}.csv").set_index("image"); b = pd.read_csv(PADW / f"{f}_fold{k}_valtest.csv").set_index("image").loc[a.index]
            dm = float(np.abs(a.to_numpy() - b.to_numpy()).max()); assert dm < 1e-4, (f, k, dm)
    print("PAD_VAL_OK", flush=True)


def pad_star():
    import padgroup as PG, vf as VFm, vfpd
    from sklearn.metrics import f1_score
    d, y, g, fo, spl, sha = PG.folds(); CLS = PG.pad_classes(d); K = 6; Bk = vfpd.blocks("pad", "pad_e7", list(d.image))
    S = pd.read_csv(RES / "padgroup_vfimgpd_scores.csv.gz"); ch = json.load(open(RES / "padgroup_vfimgpd.json"))["choices"]
    P = {"vF-img-PD": S[[f"vF-img-PD|p{c}" for c in range(K)]].to_numpy()}; Pv = {"vF-img-PD": np.zeros((len(d), K))}; taus = []
    for n, _ in PROBES: P[n] = S[[f"{n}|p{c}" for c in range(K)]].to_numpy(); Pv[n] = np.zeros((len(d), K))
    dec = {n + "-LA": np.zeros(len(d), int) for n in P}
    for k, (tr, va, te) in enumerate(spl):
        c = ch[k]; m = VFm.VF(c["alpha"], c["C"], True).fit([b[tr] for b in Bk], y[tr]); Pt = m.predict_proba([b[te] for b in Bk])
        assert np.abs(Pt - P["vF-img-PD"][te]).max() < 1e-8, ("refit differs from saved", k); vv = {"vF-img-PD": m.predict_proba([b[va] for b in Bk])}
        for n, f in PROBES: vv[n] = pd.read_csv(PADW / f"{f}_fold{k}_valtest.csv").set_index("image").loc[d.image.to_numpy()[va]][[f"p{c}" for c in range(K)]].to_numpy()
        prior = np.bincount(y[tr], minlength=K) / len(tr)
        for n in P:
            tau, sc = choose_tau(y[va], vv[n], prior); dec[n + "-LA"][te] = la_decide(P[n][te], prior, tau); taus.append({"fold": k, "method": n + "-LA", "tau": tau, "val": sc})
    dup = PG.dup32(d); rows = []
    for sub, keep in (("all 2,298", np.ones(len(d), bool)), ("without the 32 byte-identical images", ~dup)):
        for n in P:
            for nm, pr in ((n, P[n].argmax(1)), (n + "-LA", dec[n + "-LA"])):
                pr = pr[keep]; yt = y[keep]; rec, pre, cm = per_class(yt, pr, CLS); a_, b_ = acc_bacc(yt, pr, K)
                rows.append({"mark": STAR, "subset": sub, "method": nm, "n": int(keep.sum()), "accuracy": a_, "bacc": b_, "macro_f1": float(f1_score(yt, pr, average="macro")), **rec, **pre,
                             "confusion (rows true, cols predicted; " + "/".join(CLS) + ")": json.dumps(cm.tolist())})
    pd.DataFrame(rows).to_csv(RES / "padgroup_la_star.csv", index=False); json.dump(taus, open(RES / "padgroup_la_star_tau.json", "w"), indent=1)
    print(pd.DataFrame(rows).drop(columns=[c for c in rows[0] if c.startswith("confusion")]).round(3).to_string(), flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()

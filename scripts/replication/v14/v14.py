"""v14 runner (docs/PREREGISTRATION_V14.md).  Main venv; reuses the v13 loaders and the frozen v13 G+L tuned base.
    python v14.py prepare    cross-fitting on training rows (5 grouped folds, seed 14), strengths for the matched rule and the two
                             controls, validation feasibility screen; freezes only if the screen passes on both datasets
    python v14.py score      one-time (marker scored/T2T3.started before any v14 test prediction)
Reference banks, features and models stay in /workspace/data/v14."""
import hashlib, json, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "v13")]
import v14core as K
import v13 as V
import boot

W = Path("/workspace/data/v14"); W.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/v14"; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
BASE = "G+L tuned"; MODES = ("matched", "unmatched", "average")
ARMNAME = {"matched": "v14", "unmatched": "v14 control: unmatched retrieval", "average": "v14 control: matched, views averaged"}


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def setup(test):
    d, b, y, idx = V.task_data(test)
    groups = d.cluster.astype(str).to_numpy()
    tr = idx["train"]; tr = tr[np.argsort(d.image.to_numpy()[tr], kind="stable")]
    X = K.views(b["G"], b["L"]); fz = json.load(open(V.RES / "frozen.json"))["choices"][f"{test}|{BASE}"]
    return d, b, y, idx, groups, tr, X, fz


class _Unpickler(pickle.Unpickler):
    """v13 pickled its models from `python v13.py` (module __main__); map that class to v13.V13Probe (same code)."""
    def find_class(self, module, name):
        if module == "__main__" and name == "V13Probe": return V.V13Probe
        return super().find_class(module, name)


def base_model(test): return _Unpickler(open(V.MOD / f"{test}_{BASE}.pkl", "rb")).load()


def prepare():
    if (RES / "frozen.json").exists(): sys.exit("refusing: frozen.json exists")
    screen, params_all, verdict = [], {}, {}
    for test in V.TASKS:
        d, b, y, idx, groups, tr, X, fz = setup(test); a, Cc = fz["alpha"], fz["C"]; t0 = time.time()
        def predict_fold(i, j):
            m = V.fit(BASE, b, y, tr[i], a, Cc); return V.proba(m, BASE, b, tr[j])
        params, p_oof, raw, fold_of = K.crossfit([x[tr] for x in X], y[tr], groups[tr], predict_fold, modes=MODES)
        np.savez(W / f"{test}_crossfit.npz", rows=tr, p=p_oof, fold=fold_of, **{f"raw_{m}": raw[m] for m in MODES})
        cov = {int(k): {int(c): int(n) for c, n in pd.Series(y[tr][fold_of == k]).value_counts().sort_index().items()} for k in range(5)}
        params_all[test] = {"params": params, "reference_keys_sha1": hashlib.sha1("\n".join(d.image.to_numpy()[tr]).encode()).hexdigest(),
                            "groups_sha1": hashlib.sha1("\n".join(groups[tr]).encode()).hexdigest(), "crossfit_seconds": round(time.time() - t0), "fold_class_counts": cov,
                            "oof_base_acc": float((p_oof.argmax(1) == y[tr]).mean()),
                            "oof_active": {m: float((raw[m] != 0).mean()) for m in MODES}}
        print("CROSSFIT", test, json.dumps(params_all[test]), flush=True)
        # validation: frozen base (parity), bank on all training rows, query group excluded inside Bank.evidence
        m0 = base_model(test); va = idx["val"]; pv = V.proba(m0, BASE, b, va)
        par = float((pv.argmax(1) == y[va]).mean()); assert abs(par - fz["val_acc"]) < 1e-12, (par, fz["val_acc"])
        bank = K.Bank([x[tr] for x in X], y[tr], groups[tr])
        for mo in MODES:
            e = bank.evidence([x[va] for x in X], groups[va], pv, mode=mo); pc = K.adjust(pv, e["raw"], **params[mo])
            b0, b1 = pv.argmax(1) == y[va], pc.argmax(1) == y[va]
            screen.append({"test": test, "mode": mo, "beta": params[mo]["beta"], "scale": params[mo]["scale"], "val_base_acc": par,
                           "val_acc": float(b1.mean()), "helped": int((b1 & ~b0).sum()), "hurt": int((~b1 & b0).sum()),
                           "changed": int((pc.argmax(1) != pv.argmax(1)).sum()), "inactive": int((e["raw"] == 0).sum()),
                           "fewer_than_3_pairs": int((e["pairs"] < 3).sum()), "n": len(va),
                           **{f"val_acc_class_{c}": float(b1[y[va] == c].mean()) for c in np.unique(y[va])}})
            print("SCREEN", screen[-1], flush=True)
        s = [r for r in screen if r["test"] == test and r["mode"] == "matched"][0]
        verdict[test] = bool(s["beta"] > 0 and s["changed"] > 0)
    pd.DataFrame(screen).to_csv(RES / "screen.csv", index=False)
    json.dump({"params": params_all, "screen_pass": verdict}, open(RES / "crossfit.json", "w"), indent=1, default=float)
    if not all(verdict.values()):
        print("V14_SCREEN_FAILED", verdict, "- v14 is not test-scored (registered stop rule)", flush=True); return
    reg = subprocess.run(["git", "log", "-1", "--format=%H", "--", "docs/PREREGISTRATION_V14.md"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    fr = {"frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "registration_commit": reg,
          "params": {t: params_all[t]["params"] for t in V.TASKS},
          "base": {t: {"choice": json.load(open(V.RES / "frozen.json"))["choices"][f"{t}|{BASE}"], "model_sha256": sha(V.MOD / f"{t}_{BASE}.pkl")} for t in V.TASKS},
          "crossfit_sha256": {t: sha(W / f"{t}_crossfit.npz") for t in V.TASKS},
          "reference_keys_sha1": {t: params_all[t]["reference_keys_sha1"] for t in V.TASKS},
          "groups_sha1": {t: params_all[t]["groups_sha1"] for t in V.TASKS},
          "code_sha256": {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}, "v13_frozen_sha256": sha(V.RES / "frozen.json")}
    json.dump(fr, open(RES / "frozen.json", "w"), indent=1, default=float); print("V14_FROZEN", flush=True)


def score():
    import e7
    st = MARK / "T2T3.started"
    if st.exists(): sys.exit(f"refusing: {st} exists")
    fr = json.load(open(RES / "frozen.json")); st.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    S13 = pd.read_csv(V.RES / "confirmation_scores.csv.gz"); rows, sc, ctx = [], [], []
    for test, ds in V.TASKS.items():
        d, b, y, idx, groups, tr, X, fz = setup(test); te = idx["test"]; tn = d.image.to_numpy()[te]; yt = y[te]; cl = d.cluster.to_numpy()[te]
        Kc = int(y.max()) + 1; pt = V.proba(base_model(test), BASE, b, te)
        sv = S13[(S13.test == test) & (S13.arm == BASE)].set_index("image").loc[tn][[f"p{c}" for c in range(Kc)]].to_numpy()
        assert np.abs(sv - pt).max() < 1e-9, "base parity with the saved v13 G+L tuned predictions"
        bank = K.Bank([x[tr] for x in X], y[tr], groups[tr]); Pr = {}
        for mo in MODES:
            e = bank.evidence([x[te] for x in X], groups[te], pt, mode=mo); Pr[ARMNAME[mo]] = K.adjust(pt, e["raw"], **fr["params"][test][mo])
            if mo == "matched": ev = e
        comp = {mo: e7.probs_of(pd.read_csv(e7.OUT / f"gate_{ds}_{mo}_pred.csv"), tn) for mo in e7.MODELS}
        comp["DermFM-Zero-Open"] = e7.probs_of(pd.read_csv(V.W / f"open/open_{ds}_pred.csv"), tn)
        comp[BASE] = pt
        comp["G"] = S13[(S13.test == test) & (S13.arm == "G")].set_index("image").loc[tn][[f"p{c}" for c in range(Kc)]].to_numpy()
        for a, P_ in Pr.items():
            sc.append(pd.DataFrame({"test": test, "arm": a, "image": tn, "cluster": cl, "label": yt, **{f"p{c}": P_[:, c] for c in range(Kc)}}))
        pd.concat(sc).to_csv(RES / "confirmation_scores.csv.gz", index=False)            # predictions saved before analysis
        for a, P_ in {**Pr, **comp}.items():
            c_, _ = V.context(yt, P_, Kc); ctx.append({"test": test, "arm": a, **c_})
        ctx.append({"test": test, "arm": "v14 evidence", "active": float((ev["raw"] != 0).mean()), "fewer_than_3_pairs": float((ev["pairs"] < 3).mean()),
                    "changed_vs_base": int((Pr["v14"].argmax(1) != pt.argmax(1)).sum())})
        FB = boot.FoldBoot([(yt, cl)])
        for a in Pr:
            for bb, Pb in comp.items():
                r = FB.contrast([Pr[a]], [Pb], alpha=0.05); ca, cb = Pr[a].argmax(1) == yt, Pb.argmax(1) == yt
                rows.append({"test": test, "dataset": ds, "arm": a, "comparator": bb, "metric": "accuracy",
                             "only_a_correct": int((ca & ~cb).sum()), "only_b_correct": int((~ca & cb).sum()), **V.acc_row(r)})
    R = pd.DataFrame(rows); R["family"] = ""; R["p_holm"] = np.nan; R["verdict"] = "reported"
    v = R.arm == "v14"
    fams = {"primary: vs DermFM-Zero-Open": v & (R.comparator == "DermFM-Zero-Open"),
            "thesis rule: vs DermLIP probes": v & R.comparator.isin(list(e7.MODELS)),
            "attribution: vs G+L tuned": v & (R.comparator == BASE)}
    for f, sel in fams.items():
        R.loc[sel, "family"] = f; R.loc[sel, "p_holm"] = V.V11_holm(R.loc[sel, "p"])
        R.loc[sel, "verdict"] = np.where((R.loc[sel, "diff"] > 0) & (R.loc[sel, "p_holm"] < 0.05), "beaten", "not beaten")
    R.to_csv(RES / "confirmation.csv", index=False); pd.DataFrame(ctx).to_csv(RES / "context_metrics.csv", index=False)
    ok = {f: bool((R.loc[sel, "verdict"] == "beaten").all()) for f, sel in fams.items()}
    print(R[R.family != ""][["test", "comparator", "val_a", "val_b", "diff", "lo95", "hi95", "p", "p_holm", "verdict"]].round(4).to_string(), flush=True)
    print("V14_PRIMARY_SUCCESS" if ok["primary: vs DermFM-Zero-Open"] else "V14_PRIMARY_NOT_BEATEN",
          "| thesis rule:", "BEATEN" if ok["thesis rule: vs DermLIP probes"] else "NOT_ALL_BEATEN",
          "| attribution:", "BEATEN" if ok["attribution: vs G+L tuned"] else "NOT_BEATEN", flush=True)
    (MARK / "T2T3.done").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()

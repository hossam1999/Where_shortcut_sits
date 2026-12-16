"""v13 head, selection and T2 / T3 scoring (docs/PREREGISTRATION_V13.md).  Main venv.
    python v13.py select     every candidate fitted on training rows, judged on validation rows only; models + frozen.json
    python v13.py score      one-time (marker scored/T2T3.started before any test prediction): T2 / T3 for every arm,
                             primary Holm (A vs both DermLIP probes on HAM and PAD), attribution Holm (A vs Open, A vs G+L tuned)
Features, models and images stay in /workspace/data/v13."""
import hashlib, json, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "v11"), str(HERE.parent / "v8"), str(HERE.parent / "v7l_p1")]
from probe import BlockProbe
import v11 as V11
import common as C, boot

W = Path("/workspace/data/v13"); MOD = W / "models"; MOD.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/v13"; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.25, 0.5, 1.0, 2.0); CS = (0.1, 1.0, 10.0, 100.0); RW = 0.25
# arm: (blocks, uses alpha, R block index or None, fixed at A's choice)
ARMS = {"A": (("G", "L", "R"), True, 2, False), "G": (("G",), False, None, False), "L": (("L",), False, None, False),
        "G+L tuned": (("G", "L"), True, None, False), "G+R": (("G", "R"), False, 1, False),
        "G+L @A": (("G", "L"), True, None, True), "A-shuffled": (("G", "L", "Rs"), True, 2, True)}
TASKS = {"T2": "HAM", "T3": "PAD"}


class V13Probe(BlockProbe):
    """BlockProbe with R statistics from valid training rows only; invalid R rows are zeroed after normalisation (q = valid on R)."""
    def __init__(self, weights, C, r_block=None, **kw):
        super().__init__(weights, C, q_blocks=() if r_block is None else (r_block,), **kw); self.rb = r_block

    def fit(self, blocks, y, q=None):
        self._q = None if q is None else np.asarray(q, float); return super().fit(blocks, y, q)

    def fit_stats(self, blocks):
        super().fit_stats(blocks)
        if self.rb is not None:
            v = self._q.astype(bool)
            if not v.any(): raise ValueError("R unevaluable: no valid training R")
            a = np.asarray(blocks[self.rb], np.float64)[v]; self.stats[self.rb] = (a.mean(0), np.maximum(a.std(0), 1e-6))
        return self


def weights(arm, alpha):
    bl, ua, rb, _ = ARMS[arm]; w = []
    for b in bl: w.append(RW if b in ("R", "Rs") else (alpha if (b == "L" and ua) else 1.0))
    return w


# ------------------------------------------------------------------ data
def e7_meta(ds):
    import e7
    d = pd.read_csv(e7.DATA[ds]); d["image"] = d.image_path.str.split("/").str[-1]
    if ds == "HAM":
        m, _ = e7.ham_frame(); assert list(m.image) == list(d.image); d["cluster"] = m.lesion_id.to_numpy()
    else:
        d["cluster"] = d.image.str.split("_").str[1].to_numpy()
    return d


def gr(name, keys):
    z = np.load(W / f"{name}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}; ix = np.array([pos[k] for k in keys])
    return {"G": z["G"][ix].astype(np.float64), "R": z["R"][ix].astype(np.float64), "Rs": z["Rs"][ix].astype(np.float64),
            "valid": z["valid"][ix], "fallback": z["fallback"][ix], "n_les": z["n_les"][ix], "n_ref": z["n_ref"][ix]}


def task_data(test):
    ds = TASKS[test]; d = e7_meta(ds); keys = list(d.image)
    b = gr("ham" if ds == "HAM" else "pad", keys); b["L"] = V11.L("ham" if ds == "HAM" else "pad_e7", keys)
    idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}
    return d, b, d.label.to_numpy(), idx


def blocks(arm, b, rows): return [b[x][rows] for x in ARMS[arm][0]]


def fit(arm, b, y, rows, alpha, Cc):
    m = V13Probe(weights(arm, alpha), Cc, r_block=ARMS[arm][2])
    return m.fit(blocks(arm, b, rows), y[rows], q=b["valid"][rows].astype(float) if ARMS[arm][2] is not None else None)


def proba(m, arm, b, rows):
    return m.predict_proba(blocks(arm, b, rows), q=b["valid"][rows].astype(float) if ARMS[arm][2] is not None else None)


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------ select (validation only)
def select():
    fz = RES / "frozen.json"
    if fz.exists(): sys.exit("refusing: frozen.json exists")
    log, choice, cov = [], {}, []
    for test, ds in TASKS.items():
        d, b, y, idx = task_data(test); tr, va = idx["train"], idx["val"]
        for s, r in idx.items():
            for c in sorted(np.unique(y)):
                rr = r[y[r] == c]
                cov.append({"test": test, "split": s, "class": int(c), "n": len(rr), "R_valid": int(b["valid"][rr].sum()),
                            "fallback": int(b["fallback"][rr].sum()), "mask_source": "manual (Tschandl)" if ds == "HAM" else "U-Net on E7 pixels"})
        if not b["valid"][tr].any(): print("R unevaluable on", test, flush=True)
        for arm, (bl, ua, rb, fixed) in ARMS.items():
            if fixed: continue
            best = None
            for a in (ALPHAS if ua else (None,)):
                for Cc in CS:
                    t0 = time.time(); m = fit(arm, b, y, tr, 1.0 if a is None else a, Cc)
                    v = float((proba(m, arm, b, va).argmax(1) == y[va]).mean())
                    log.append({"test": test, "arm": arm, "alpha": a, "C": Cc, "val_acc": v, "converged": m.converged, "n_iter": m.n_iter,
                                "message": m.message, "seconds": round(time.time() - t0, 1)})
                    print("CAND", log[-1], flush=True)
                    if best is None or v > best[0]: best = (v, a, Cc, m)
            choice[f"{test}|{arm}"] = {"alpha": best[1], "C": best[2], "val_acc": best[0]}
            pickle.dump(best[3], open(MOD / f"{test}_{arm}.pkl", "wb"))
        a, Cc = choice[f"{test}|A"]["alpha"], choice[f"{test}|A"]["C"]
        for arm in ("G+L @A", "A-shuffled"):
            m = fit(arm, b, y, tr, a, Cc); v = float((proba(m, arm, b, va).argmax(1) == y[va]).mean())
            log.append({"test": test, "arm": arm, "alpha": a, "C": Cc, "val_acc": v, "converged": m.converged, "n_iter": m.n_iter, "message": m.message})
            choice[f"{test}|{arm}"] = {"alpha": a, "C": Cc, "val_acc": v}; pickle.dump(m, open(MOD / f"{test}_{arm}.pkl", "wb"))
        pd.DataFrame(log).to_csv(RES / "candidates.csv", index=False)
    pd.DataFrame(cov).to_csv(RES / "coverage.csv", index=False)
    reg = subprocess.run(["git", "log", "-1", "--format=%H", "--", "docs/PREREGISTRATION_V13.md"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    code = {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}
    fr = {"frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "choices": choice, "registration_commit": reg,
          "weights": {"hf_revision": "0bad5bb3b090327cf3868425f6582551255f68f5",
                      "sha256": "83f498e3ee5e0963a14356b2d0facde640a2f108972d12437705a805f30d2918"},
          "code_sha256": code, "candidates_sha256": sha(RES / "candidates.csv"),
          "models_sha256": {p.name: sha(p) for p in sorted(MOD.glob("T*.pkl"))},
          "inputs": {n: json.load(open(W / f"{n}.json")) for n in ("ham", "pad")},
          "packages": {m: __import__(m).__version__ for m in ("numpy", "scipy", "torch", "sklearn")}}
    json.dump(fr, open(fz, "w"), indent=1); print("V13_FROZEN", json.dumps(choice), flush=True)


# ------------------------------------------------------------------ score (test, once)
def V11_holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o]))
    r = np.empty_like(p); r[o] = adj; return r


def acc_row(r):
    e = r["err"]; return {"val_a": 1 - e["val_a"], "val_b": 1 - e["val_b"], "diff": -e["diff"], "lo": -e["hi"], "hi": -e["lo"],
                          "lo95": -e["hi95"], "hi95": -e["lo95"], "p": e["p"]}


def ece(y, P, bins=15):
    c = P.max(1); ok = (P.argmax(1) == y).astype(float); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        s = (c > lo) & (c <= lo + 1 / bins)
        if s.any(): e += s.mean() * abs(ok[s].mean() - c[s].mean())
    return float(e)


def context(y, P, K):
    from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix, recall_score
    pr = P.argmax(1); oh = np.eye(K)[y]
    return {"acc": float((pr == y).mean()), "bacc": float(balanced_accuracy_score(y, pr)), "macro_f1": float(f1_score(y, pr, average="macro")),
            "w_f1": float(f1_score(y, pr, average="weighted")), "ece15": ece(y, P), "brier": float(((P - oh) ** 2).sum(1).mean()),
            **{f"recall_{c}": float(v) for c, v in enumerate(recall_score(y, pr, average=None, labels=range(K), zero_division=0))}}, \
        confusion_matrix(y, pr, labels=range(K))


def score():
    import e7
    st = MARK / "T2T3.started"
    if st.exists(): sys.exit(f"refusing: {st} exists")
    fr = json.load(open(RES / "frozen.json")); st.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    G7 = pd.read_csv(C.RES / "e7_gate.csv"); OG = pd.read_csv(RES / "open_gate.csv")
    rows, sc, ctx, cm = [], [], [], []
    for test, ds in TASKS.items():
        d, b, y, idx = task_data(test); te = idx["test"]; tn = np.array(d.image)[te]; yt = y[te]; K = int(y.max()) + 1; cl = d.cluster.to_numpy()[te]
        Pr = {a: proba(pickle.load(open(MOD / f"{test}_{a}.pkl", "rb")), a, b, te) for a in ARMS}
        comp = {mo: e7.probs_of(pd.read_csv(e7.OUT / f"gate_{ds}_{mo}_pred.csv"), tn) for mo in e7.MODELS}
        comp["DermFM-Zero-Open"] = e7.probs_of(pd.read_csv(W / f"open/open_{ds}_pred.csv"), tn)
        for a, P_ in {**Pr, **comp}.items():
            sc.append(pd.DataFrame({"test": test, "arm": a, "image": tn, "cluster": cl, "label": yt, **{f"p{c}": P_[:, c] for c in range(K)}}))
            c_, m_ = context(yt, P_, K); ctx.append({"test": test, "arm": a, **c_})
            cm.append(pd.DataFrame(m_, columns=[f"pred_{c}" for c in range(K)]).assign(test=test, arm=a, true=range(K)))
        pd.concat(sc).to_csv(RES / "confirmation_scores.csv.gz", index=False)          # predictions saved before any analysis
        FB = boot.FoldBoot([(yt, cl)])
        rep = {mo: bool(G7[(G7.dataset == ds) & (G7.model == mo)]["reproduced_0.05"].iloc[0]) for mo in e7.MODELS}
        rep["DermFM-Zero-Open"] = bool(OG[OG.dataset == ds]["reproduced_0.05"].iloc[0])
        pairs = [(a, mo) for a in ARMS for mo in comp] + [("A", x) for x in ("G+L tuned", "G+L @A", "A-shuffled", "G", "L", "G+R")]
        for a, bb in pairs:
            Pb = comp[bb] if bb in comp else Pr[bb]; r = FB.contrast([Pr[a]], [Pb], alpha=0.05)
            ca, cb = Pr[a].argmax(1) == yt, Pb.argmax(1) == yt
            rows.append({"test": test, "dataset": ds, "arm": a, "comparator": bb, "metric": "accuracy",
                         "gate_reproduced": rep.get(bb), "only_a_correct": int((ca & ~cb).sum()), "only_b_correct": int((~ca & cb).sum()), **acc_row(r)})
    R = pd.DataFrame(rows); R["family"] = ""; R["p_holm"] = np.nan; R["verdict"] = "reported"
    prim = (R.arm == "A") & R.comparator.isin(list(e7.MODELS)) & (R.gate_reproduced == True)
    att = (R.arm == "A") & (((R.comparator == "DermFM-Zero-Open") & (R.gate_reproduced == True)) | (R.comparator == "G+L tuned"))
    for fam, sel in (("primary", prim), ("attribution", att)):
        R.loc[sel, "family"] = fam; R.loc[sel, "p_holm"] = V11_holm(R.loc[sel, "p"])
        R.loc[sel, "verdict"] = np.where((R.loc[sel, "diff"] > 0) & (R.loc[sel, "p_holm"] < 0.05), "beaten", "not beaten")
    R.loc[(R.arm == "A") & (R.comparator == "DermFM-Zero-Open") & (R.gate_reproduced == False), "verdict"] = "descriptive (Open gate not reproduced)"
    R.to_csv(RES / "confirmation.csv", index=False); pd.DataFrame(ctx).to_csv(RES / "context_metrics.csv", index=False)
    pd.concat(cm).to_csv(RES / "confusion.csv", index=False)
    ok = int(prim.sum()) == 4 and bool((R.loc[prim, "verdict"] == "beaten").all())
    print(R[R.family != ""][["test", "comparator", "val_a", "val_b", "diff", "lo95", "hi95", "p_holm", "verdict", "family"]].to_string(), flush=True)
    print("V13_SUCCESS" if ok else "V13_NOT_ALL_BEATEN", flush=True)
    (MARK / "T2T3.done").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


if __name__ == "__main__":
    {"select": select, "score": score}[sys.argv[1]]()

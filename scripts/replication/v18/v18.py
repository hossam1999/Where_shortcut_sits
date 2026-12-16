"""v18 (docs/PREREGISTRATION_V18.md), image only: v17 + an exemplar k-NN vote (k 20, temperature 0.07, blend weight 0.4) on the probe's
normalised block features of the training rows.  Base: v17 multi-layer DermFM-Zero features (blocks 15, 18, 21 + G), 8-view mean, + E7 L.
    python v18.py freeze   settings, code / feature hashes -> results/v18/frozen.json (no test row touched)
    python v18.py score    one-time (marker scored/all.started): fit on E7 training rows, predict HAM T2 / PAD T3; grouped PAD refit
                           (reported only); v14-rule families against the saved paper-probe predictions (results/v16/scores.csv.gz)"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v16"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1")]
import v13 as V
import compare_v16 as CV
import v16 as P16
from probe import BlockProbe
W = Path("/workspace/data/v17"); RES = ROOT / "results/v18"; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
LAYERS = (6, 9, 12, 15, 18, 21, "G"); USE = (15, 18, 21, "G")
SETTINGS = {"HAM": {"alpha": 1.0, "C": 10.0}, "PAD": {"alpha": 0.5, "C": 3.0}}; KNN, TAU, KW = 20, 0.07, 0.4
PAPERS = ("Open", "DermLIP_ViT", "DermLIP_PanDerm")
TEST = {"HAM": "T2", "PAD": "T3"}


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def blocks(ds, keys):
    z = np.load(W / f"{'pad' if ds == 'PAD' else 'ham'}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}
    F = z["F"][[pos[k] for k in keys]].astype(np.float32).mean(1)            # 8-view feature average
    return [F[:, LAYERS.index(l)].astype(np.float64) for l in USE] + [V.V11.L("pad_e7" if ds == "PAD" else "ham", keys)]


def fit(B, y, rows, ds):
    s = SETTINGS[ds]; m = BlockProbe([1.0] * len(USE) + [s["alpha"]], s["C"], maxiter=500); m.fit([b[rows] for b in B], y[rows]); return m


def predict(m, B, tr, te, y):
    p = m.predict_proba([b[te] for b in B]); a = m.features([b[tr] for b in B]); q_ = m.features([b[te] for b in B])
    a /= np.linalg.norm(a, axis=1, keepdims=True); q_ /= np.linalg.norm(q_, axis=1, keepdims=True); S = q_ @ a.T
    nn = np.argsort(-S, 1)[:, :KNN]; w = np.exp(np.take_along_axis(S, nn, 1) / TAU); q = np.zeros_like(p)
    np.add.at(q, (np.repeat(np.arange(len(te)), KNN), y[tr][nn].ravel()), w.ravel()); q /= q.sum(1, keepdims=True)
    return (1 - KW) * p + KW * q


def freeze():
    fz = RES / "frozen.json"
    if fz.exists(): sys.exit("refusing: frozen.json exists")
    reg = __import__("subprocess").run(["git", "log", "-1", "--format=%H", "--", "docs/PREREGISTRATION_V18.md"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    json.dump({"frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "registration_commit": reg, "settings": SETTINGS, "blocks": list(map(str, USE)) + ["L"], "knn": {"k": KNN, "tau": TAU, "weight": KW},
               "code_sha256": {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}, "features_sha256": {s: sha(W / f"{s}.npz") for s in ("pad", "ham")},
               "paper_predictions_sha256": sha(ROOT / "results/v16/scores.csv.gz"), "dev_log_sha256": sha(W / "dev_log.csv")}, open(fz, "w"), indent=1)
    print("V18_FROZEN", flush=True)


def holm(p):
    o = np.argsort(p, kind="stable"); out = np.empty(len(p)); run = 0.0
    for i, ix in enumerate(o): run = max(run, min(1.0, p[ix] * (len(p) - i))); out[ix] = run
    return out


def score():
    st = MARK / "all.started"
    if st.exists(): sys.exit(f"refusing: {st} exists")
    assert (RES / "frozen.json").exists(); st.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    S = pd.read_csv(ROOT / "results/v16/scores.csv.gz"); rows, out, info = [], [], {}
    for ds in ("HAM", "PAD"):
        d, _, y, idx = V.task_data(TEST[ds]); keys = list(d.image); B = blocks(ds, keys); te = idx["test"]; m = fit(B, y, idx["train"], ds)
        p = predict(m, B, idx["train"], te, y); info[ds] = {"converged": m.converged, "n_iter": m.n_iter}; names = d.image.to_numpy()[te]
        s = S[S.protocol == ds]; K = p.shape[1]; Pd = {"V16": p}                     # compare_v16 names its candidate "V16"
        for a in PAPERS:
            t = s[s.arm == a].set_index("image").loc[names]; assert (t.label.to_numpy() == y[te]).all(); Pd[a] = t[[f"p{c}" for c in range(K)]].to_numpy()
        for r in CV.compare(y[te], d.cluster.astype(str).to_numpy()[te], Pd): rows.append(dict(r, protocol=ds))
        out.append(pd.DataFrame({"protocol": ds, "arm": "v18", "image": names, "label": y[te], "fold": 0, **{f"p{c}": p[:, c] for c in range(K)}}))
    # grouped PAD (reported only): refit in each of v16's five patient-disjoint folds on that fold's training rows, fixed PAD settings
    d = V.e7_meta("PAD"); keys = list(d.image); y = d.label.to_numpy(); cl = d.cluster.astype(str).to_numpy(); B = blocks("PAD", keys)
    oof = np.full((len(d), 6), np.nan); fold = np.full(len(d), -1)
    for k, (tr, va, te) in enumerate(P16.patient_folds(y, cl)):
        oof[te] = predict(fit(B, y, tr, "PAD"), B, tr, te, y); fold[te] = k
    s = S[S.protocol == "PAD_grouped"]; Pd = {"V16": oof}
    for a in PAPERS:
        t = s[s.arm == a].set_index("image").loc[d.image]; assert (t.label.to_numpy() == y).all() and (t.fold.to_numpy() == fold).all(); Pd[a] = t[[f"p{c}" for c in range(6)]].to_numpy()
    for r in CV.compare(y, cl, Pd, folds=fold): rows.append(dict(r, protocol="PAD_grouped"))
    out.append(pd.DataFrame({"protocol": "PAD_grouped", "arm": "v18", "image": d.image, "label": y, "fold": fold, **{f"p{c}": oof[:, c] for c in range(6)}}))
    pd.concat(out).to_csv(RES / "scores.csv.gz", index=False); (MARK / "all.predictions_saved").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    J = pd.DataFrame(rows).rename(columns={"v16_acc": "v18_acc"})
    J["family"] = np.where(J.protocol == "PAD_grouped", "unseen patients (reported)", np.where(J.comparator == "Open", "primary: Open", "thesis: DermLIP"))
    J["p_holm"] = np.nan
    for fam, g in J.groupby("family"): J.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    J["beaten"] = (J.delta > 0) & (J.p_holm < 0.05); J.to_csv(RES / "confirmation.csv", index=False); json.dump(info, open(RES / "fit_info.json", "w"), indent=1)
    req = J[J.family != "unseen patients (reported)"]; ok = len(req) == 6 and bool(req.beaten.all())
    print(J[["family", "protocol", "comparator", "v18_acc", "reference_acc", "fixes", "breaks", "delta", "low", "high", "p", "p_holm", "beaten"]].round(4).to_string(), flush=True)
    print("V18_SUCCESS" if ok else "V18_NOT_MET", f"required {int(req.beaten.sum())}/6", flush=True)
    (MARK / "all.done").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()

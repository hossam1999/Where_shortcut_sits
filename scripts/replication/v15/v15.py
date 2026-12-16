"""v15 development pilot (docs/PREREGISTRATION_V15.md §4).  Main venv.  No test row enters any fit or prediction here.
    python v15.py pilot_pad    4 settings on PAD validation vs the frozen v13 G+L base; screen; then 3 grouped folds of PAD training
    python v15.py pilot_ham    4 settings on HAM validation; screen
Freeze / score commands are added only after both pilots pass (registered stop rule)."""
import json, math, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "v13"), str(HERE.parent / "v11")]
import v15core as P
import v13 as V
from probe import BlockProbe
from sklearn.metrics import f1_score

W = Path("/workspace/data/v15"); RES = ROOT / "results/v15"; RES.mkdir(parents=True, exist_ok=True)
GAMMAS = (0.5, 1.0); CS = (1.0, 10.0); BASE = "G+L tuned"
SET = {"T2": "ham", "T3": "pad"}; NEED = {"T3": 279, "T2": 465}; BASE_COUNT = {"T3": 275, "T2": 467}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name == "V13Probe": return V.V13Probe
        return super().find_class(module, name)


def data(test):
    d, b, y, idx = V.task_data(test); keys = list(d.image)
    z = np.load(W / f"{SET[test]}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}; ix = np.array([pos[k] for k in keys])
    for v in ("F", "Z", "Fb", "Zb", "F224"): b[v] = z[v][ix].astype(np.float64)
    P.verify_keys(keys, list(z["keys"][ix]))
    return d, b, y, idx


def blocks(b, rows, paired):
    out = {n: b[n][rows] for n in ("G", "L", "F", "Z")}
    if paired: out.update({"Fb": b["Fb"][rows], "Zb": b["Zb"][rows]})
    return out


def evals(y, p):
    return {"correct": int((p.argmax(1) == y).sum()), "acc": float((p.argmax(1) == y).mean()),
            "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-300, None)).mean()), "macro_f1": float(f1_score(y, p.argmax(1), average="macro"))}


def fit_v15(b, y, rows, gamma, C, paired=True):
    return P.fit_repo(BlockProbe, blocks(b, rows, paired), y[rows], C=C, gamma=gamma, paired=paired, device="cuda")


def candidates(test):
    d, b, y, idx = data(test); tr, va = idx["train"], idx["val"]
    base = _Unpickler(open(V.MOD / f"{test}_{BASE}.pkl", "rb")).load(); pb = V.proba(base, BASE, b, va); eb = evals(y[va], pb)
    assert eb["correct"] == BASE_COUNT[test], (eb, BASE_COUNT[test])
    rows = []
    for g in GAMMAS:
        for C in CS:
            t0 = time.time(); m = fit_v15(b, y, tr, g, C); e = evals(y[va], P.predict_repo(m, blocks(b, va, False)))
            rows.append({"test": test, "gamma": g, "C": C, **e, "converged": m.converged, "n_iter": m.n_iter, "seconds": round(time.time() - t0)})
            print("CAND", rows[-1], flush=True)
    R = pd.DataFrame(rows); R["rank"] = R.sort_values(["acc", "nll", "gamma", "C"], ascending=[False, True, True, True]).index.argsort() + 1
    sel = R.sort_values(["acc", "nll", "gamma", "C"], ascending=[False, True, True, True]).iloc[0].to_dict()
    ok = sel["correct"] >= NEED[test] and sel["macro_f1"] >= eb["macro_f1"] - 0.01
    return d, b, y, idx, R, sel, eb, ok


def pilot_pad():
    out = RES / "pilot_pad.json"
    if out.exists(): sys.exit("refusing: pilot_pad.json exists")
    d, b, y, idx, R, sel, eb, ok = candidates("T3"); R.to_csv(RES / "pilot_pad_candidates.csv", index=False)
    res = {"base_val": eb, "selected": sel, "screen1_pass": bool(ok), "need_correct": NEED["T3"]}
    print("SCREEN1", json.dumps(res, default=float), flush=True)
    if ok:
        from sklearn.model_selection import StratifiedGroupKFold
        tr = idx["train"]; grp = d.cluster.astype(str).to_numpy()[tr]; yt = y[tr]; per = []
        oof = {k: np.zeros((len(tr), int(y.max()) + 1)) for k in ("v15", "G+L", "v15 no penalty")}
        for k, (i, j) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=15).split(np.zeros(len(tr)), yt, grp)):
            assert not set(grp[i]) & set(grp[j])
            ri, rj = tr[i], tr[j]
            oof["v15"][j] = P.predict_repo(fit_v15(b, y, ri, sel["gamma"], sel["C"]), blocks(b, rj, False))
            oof["v15 no penalty"][j] = P.predict_repo(fit_v15(b, y, ri, sel["gamma"], sel["C"], paired=False), blocks(b, rj, False))
            oof["G+L"][j] = V.proba(V.fit(BASE, b, y, ri, 1.0, 1.0), BASE, b, rj)
            per.append({"fold": k, **{f"{a}_{m}": v for a, P_ in oof.items() for m, v in evals(y[rj], P_[j]).items()}}); print("FOLD", per[-1], flush=True)
        pooled = {a: evals(yt, P_) for a, P_ in oof.items()}; F = pd.DataFrame(per); F.to_csv(RES / "pilot_pad_folds.csv", index=False)
        pos = int(((F["v15_correct"] - F["G+L_correct"]) > 0).sum())
        res.update({"cv_pooled": pooled, "cv_positive_folds": pos, "screen2_pass": bool(pooled["v15"]["acc"] > pooled["G+L"]["acc"] and pos >= 2)})
    res["pass"] = bool(res["screen1_pass"] and res.get("screen2_pass", False))
    json.dump(res, open(out, "w"), indent=1, default=float); print("V15_PAD_PILOT_" + ("PASS" if res["pass"] else "FAIL"), flush=True)


def pilot_ham():
    out = RES / "pilot_ham.json"
    if out.exists(): sys.exit("refusing: pilot_ham.json exists")
    if not json.load(open(RES / "pilot_pad.json"))["pass"]: sys.exit("PAD pilot did not pass; HAM development not run")
    d, b, y, idx, R, sel, eb, ok = candidates("T2"); R.to_csv(RES / "pilot_ham_candidates.csv", index=False)
    res = {"base_val": eb, "selected": sel, "pass": bool(ok), "need_correct": NEED["T2"]}
    json.dump(res, open(out, "w"), indent=1, default=float); print("V15_HAM_PILOT_" + ("PASS" if ok else "FAIL"), json.dumps(res, default=float), flush=True)


if __name__ == "__main__":
    {"pilot_pad": pilot_pad, "pilot_ham": pilot_ham}[sys.argv[1]]()

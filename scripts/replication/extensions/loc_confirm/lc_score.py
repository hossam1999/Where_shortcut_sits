"""A74 Step 4: one scoring run per dataset behind a start marker.   python lc_score.py HIBA
Order: choices.json equals the pushed copy -> inputs match its hashes -> every chosen classifier is refitted on its training folds and must equal the
one selected (weights) -> start marker -> test predictions, saved privately in one step.  No metric is computed or printed here (lc_report.py does)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import lc


def marker(ds, root=None): return Path(root or lc.RES / "scored") / f"{ds}.started"


def start(ds, root=None):
    """Write the one-time marker; refuses if it exists (exclusive create)."""
    p = marker(ds, root); p.parent.mkdir(parents=True, exist_ok=True)
    try: f = open(p, "x")
    except FileExistsError: raise SystemExit(f"{ds} was already started once ({p}); refusing to score again")
    with f: f.write(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()) + "\n")
    return p


def frozen_choices():
    """Local choices.json, after checking that the remote branch holds the identical file and the code and protocol are the frozen ones."""
    rel = (lc.RES / "choices.json").relative_to(lc.ROOT); g = lambda *a: subprocess.run(["git", *a], cwd=lc.ROOT, capture_output=True, check=True).stdout
    g("fetch", "-q", "origin", lc.BRANCH); assert g("show", f"FETCH_HEAD:{rel}") == (lc.ROOT / rel).read_bytes(), "choices.json is not the pushed copy"
    ch = json.load(open(lc.ROOT / rel)); assert ch["protocol_sha256"] == lc.sha_file(lc.DOC / "PROTOCOL.md"), "the protocol changed"
    for c, h in ch["code_sha256"].items(): assert lc.sha_file(lc.ROOT / c) == h, f"{c} changed after the freeze"
    return ch


def fit_fold(m, F, k, ch):
    """The four frozen classifiers of a fold; each must have the weights recorded at selection."""
    H = {}
    for name, v in (("A1-in", "inside"), ("A1-out", "outside")): H[name] = lc.fit_a1(m, F, k, v, ch[name]["alpha"], ch[name]["C"]); assert lc.sha_array(H[name].m.weights) == ch[name]["weights_sha1"], f"{name} fold {k}: refit differs"
    for arm in ("T0", "T4"): S, h, tf, _ = lc.fit_t(m, F, k, arm, ch[arm]["C"], ch[arm]["lambda"]); assert lc.sha_array(h.W) == ch[arm]["weights_sha1"], f"{arm} fold {k}: refit differs"; H[arm] = (h, tf)
    return H


def predict_fold(m, F, k, H):
    """Long table of test predictions of fold k (same images in the same order for every classifier and version)."""
    te = lc.split_rows(F.fold, k)["test"]; pres = F.rev[te]; out = []
    def add(name, v, P): out.append(pd.DataFrame({"fold": k, "classifier": name, "version": v, "image": F.ids[te], "group": F.group[te], "label": F.y[te], "marked": pres, "p0": P[:, 0], "p1": P[:, 1]}))
    for name in ("A1-in", "A1-out"):
        for v in ("outside", "inside", "clean") + (("neutral_inside", "neutral_outside") if name == "A1-in" else ()): add(name, v, H[name].predict_proba(F.masked(v, te, pres)))
    S = m.St.a8_sets("loc_confirm", raw=[lc.raw_split(F, k, True)])[0]
    for v in ("outside", "inside", "clean"):
        B, y, g, ids, iv = S["test"][v]; assert (ids == F.ids[te]).all() and (y == F.y[te]).all() and (iv == (pres if v != "clean" else np.zeros(len(te), bool))).all()
        for arm in ("T4", "T0"): h, tf = H[arm]; add(arm, v, h.predict_proba(tf(B)))
    return pd.concat(out)


def score(ds):
    if marker(ds).exists(): raise SystemExit(f"{ds} was already started once; refusing to score again")
    ch = frozen_choices()["datasets"][ds]
    if ch["status"] != "ok": raise SystemExit(f"{ds} stopped by rule: {ch['status']}")
    assert ch["features_sha256"] == lc.feature_hashes(ds) and ch["table_sha256"] == lc.sha_file(lc.PRIV / ds / "table.csv"), "inputs changed after the freeze"
    m = lc.cpu_mods(); m.torch.set_num_threads(4); F = lc.load_feats(ds, neutral=True); H = {}
    for f in ch["folds"]: H[f["fold"]] = fit_fold(m, F, f["fold"], f["choices"]); print("refit equals the frozen classifier: fold", f["fold"], flush=True)
    start(ds); P = pd.concat([predict_fold(m, F, k, H[k]) for k in range(lc.K_FOLDS)])
    assert np.isfinite(P[["p0", "p1"]]).all(axis=None); o = lc.PRIV / ds / "predictions.csv.gz"; assert not o.exists(); tmp = o.with_name("tmp_predictions.csv.gz"); P.to_csv(tmp, index=False); os.replace(tmp, o)
    print("SCORED", ds, len(P), "rows; predictions sha256", lc.sha_file(o), flush=True)


if __name__ == "__main__": score(sys.argv[1])

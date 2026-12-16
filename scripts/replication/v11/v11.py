"""v11 (docs/PREREGISTRATION_V11.md): G (DermLIP ViT-B/16 whole image, gfeat.py) + alpha * L (v8 frozen local features) -> one softmax
head (probe.BlockProbe). Commands:
    dev       BCN rs0-rs4 train / validation only: A for alpha in {0.5, 1, 2} x C in {0.1, 1, 10, 100} (60 fits), then the controls at
              the selected alpha; every fit logged to results/v11/dev_log.csv (resumable).
    select    alpha by the registered rule -> results/v11/selection.json
    freeze    results/v11/frozen.json (code + registration commits, alpha, rules, sources, key hashes); refuses if it exists
    score     T1-T5 (each once)          loc   E2 / E5 location tests (once)          (see score.py)"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "v8"), str(HERE.parent / "v7l_p1")]
import probe as PR

ROOT = HERE.parents[2]; RES = ROOT / "results/v11"; RES.mkdir(parents=True, exist_ok=True)
GD = Path("/workspace/data/v11/G"); DATA = Path("/workspace/data/v11"); LOG = RES / "dev_log.csv"
ALPHAS = (1.0, 0.5, 2.0)                       # tie order of the registration
CS = (0.1, 1.0, 10.0, 100.0)
SPLITS = [f"rs{k}" for k in range(5)]
L_COLS = {"pd_masked": slice(0, 2048), "pd_ring": slice(2048, 4096), "dl_masked": slice(4096, 5632), "dl_ring": slice(5632, 7168)}


def _v8():
    import v8conf as V8                         # side effects: results/v8/scored exists already; read-only use
    return V8


# ------------------------------------------------------------------ blocks, joined by explicit keys
def G(gset, names):
    keys = list(pd.read_csv(GD / f"{gset}_keys.csv").key); pos = {k: i for i, k in enumerate(keys)}
    if len(pos) != len(keys): raise ValueError(f"duplicate keys in G {gset}")
    miss = [n for n in names if n not in pos]
    if miss: raise KeyError(f"G {gset}: {len(miss)} missing, e.g. {miss[:3]}")
    if len(set(names)) != len(names): raise ValueError("duplicate requested names")
    return np.load(GD / f"{gset}.npy", mmap_mode="r")[[pos[n] for n in names]].astype(np.float64)


def L(tag, names):
    V8 = _v8(); cfg = V8.frozen(); assert cfg["views"] == "V2" and cfg["encoders"] == "pd+dl", cfg
    a = V8.X(tag, cfg, list(names)).astype(np.float64); assert a.shape[1] == 7168, a.shape; return a


def P(tag, names):
    V8 = _v8(); a, order = V8._source(tag, "pd", "whole"); pos = {n: i for i, n in enumerate(order)}
    return np.asarray(a[[pos[n] for n in names]], np.float64)


def lsub(Lb, parts): return np.concatenate([Lb[:, L_COLS[p]] for p in parts], 1)


ARMS = {  # name -> (block builder from {"G", "L", "P"}, uses alpha, q block index)
    "A": (lambda b: [b["G"], b["L"]], True),
    "G": (lambda b: [b["G"]], False),
    "L": (lambda b: [b["L"]], False),
    "P+L": (lambda b: [b["P"], b["L"]], True),
    "A-small": (lambda b: [b["G"], lsub(b["L"], ["pd_masked", "pd_ring"])], True),
    "G+Lm": (lambda b: [b["G"], lsub(b["L"], ["pd_masked", "dl_masked"])], True),
    "G+Lz": (lambda b: [b["G"], lsub(b["L"], ["pd_ring", "dl_ring"])], True),
}


def weights(arm, alpha): return [1.0, alpha] if ARMS[arm][1] else [1.0]


def metric(name, y, P_):
    if name == "wf1": return float(f1_score(y, P_.argmax(1), average="weighted"))
    if name == "acc": return float((P_.argmax(1) == y).mean())
    if name == "auroc": return float(roc_auc_score(y, P_[:, 1]))
    raise ValueError(name)


def fit_select(blocks, y, idx, alpha, arm, metric_name, q=None, log=None, tag=""):
    """Fit C in CS on idx['train']; choose C by the validation metric (exact ties -> smaller C, CS ascending). Returns (model, C, score)."""
    tr, va = idx["train"], idx["val"]; best = None
    for Cc in CS:
        t0 = time.time(); m = PR.BlockProbe(weights(arm, alpha), C=Cc, q_blocks=[1] if q is not None else []).fit([b[tr] for b in blocks], y[tr], None if q is None else q[tr])
        s = metric(metric_name, y[va], m.predict_proba([b[va] for b in blocks], None if q is None else q[va]))
        if log is not None:
            log.append({"tag": tag, "arm": arm, "alpha": alpha if ARMS[arm][1] else "", "C": Cc, "metric": metric_name, "val": round(s, 6),
                        "converged": m.converged, "n_iter": m.n_iter, "message": m.message, "seconds": round(time.time() - t0, 1)})
        if best is None or s > best[2]: best = (m, Cc, s)
    return best


# ------------------------------------------------------------------ development
def bcn():
    import common as C
    df = C.load_df(); fo = C.fold_ids(df); names = list(df.image)
    b = {"G": G("bcn", names), "L": L("bcn", names), "P": P("bcn", names)}
    for sp in SPLITS:                                                  # lesion separation of each development split
        ix = C.split_idx(df, fo, sp); les = df.lesion_id.to_numpy()
        assert not set(les[ix["train"]]) & set(les[ix["val"]]), sp
    return df, fo, b, df.label.to_numpy()


def _dev_rows(arm, alpha, b, df, fo, y, done):
    import common as C
    rows = []
    for sp in SPLITS:
        key = (arm, alpha if ARMS[arm][1] else "", sp)
        if key in done: continue
        ix = C.split_idx(df, fo, sp); log = []
        _, Cc, s = fit_select(ARMS[arm][0](b), y, ix, alpha, arm, "wf1", log=log, tag=sp)
        for r in log: r.update({"split": sp, "selected": r["C"] == Cc, "logged_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
        pd.DataFrame(log).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
        print("DEV", arm, alpha, sp, "C", Cc, "val_wf1", round(s, 4), [r["converged"] for r in log], flush=True)


def dev(part="all", arg=None):
    """part: 'all' (serial, as registered), 'A' with arg = alpha (one alpha), or 'controls' (after `select`): engineering-only split
    of the same fits across processes; rows and selection are identical."""
    df, fo, b, y = bcn()
    done = set()
    if LOG.exists():
        d = pd.read_csv(LOG, keep_default_na=False)
        for (a, al, sp), g in d.groupby(["arm", "alpha", "split"]):
            if len(g) == len(CS): done.add((a, float(al) if al != "" else "", sp))
    if part in ("all", "A"):
        for al in (ALPHAS if part == "all" else (float(arg),)): _dev_rows("A", al, b, df, fo, y, done)
    if part in ("all", "controls"):
        al = select(write=True)["alpha"]
        for arm in ((arg,) if (part == "controls" and arg) else ("G", "L", "P+L", "A-small", "G+Lm", "G+Lz")): _dev_rows(arm, al, b, df, fo, y, done)
    print("V11_DEV_DONE", part, arg, flush=True)


def select(write=True):
    d = pd.read_csv(LOG, keep_default_na=False); a = d[(d.arm == "A") & (d.selected.astype(str) == "True")].copy(); a["alpha"] = a.alpha.astype(float)
    m = a.groupby("alpha").val.agg(["mean", "count"]); assert (m["count"] == 5).all() and len(m) == 3, m
    top = m["mean"].max(); pick = next(al for al in ALPHAS if m.loc[al, "mean"] >= top - 0.002)
    out = {"alpha": pick, "mean_val_wf1": m["mean"].to_dict(), "top": top, "rule": "first of (1, 0.5, 2) within 0.002 of the best mean",
           "per_split_C": a.set_index(["alpha", "split"]).C.unstack().to_dict()}
    if write: json.dump(out, open(RES / "selection.json", "w"), indent=1, default=str)
    print("V11_SELECT", out["alpha"], out["mean_val_wf1"], flush=True); return out


def _sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()


def freeze():
    f = RES / "frozen.json"
    if f.exists(): raise SystemExit("REFUSED: already frozen")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sel = json.load(open(RES / "selection.json")); gm = {p.stem: json.load(open(p)) for p in GD.glob("*.json") if p.stem != "verify"}
    fr = {"method": "v11", "alpha": sel["alpha"], "selection": sel, "C_grid": CS, "C_rule": "per task, designated validation partition; "
          "W-F1 (T1, T4, T5), accuracy (T2, T3; W-F1-selection sensitivity reported), AUROC on training-environment validation (E2, E5); "
          "exact ties -> smaller C", "head": "probe.BlockProbe: per-block training mean / population SD (floor 1e-6), per-block L2 "
          "normalisation (floor 1e-12), weights [1, alpha], softmax CE + ||W||^2 / (2C), unpenalised intercept, zero init, L-BFGS-B "
          "maxiter 500 ftol 1e-10, float64", "seed": 0, "blocks": {"G": "DermLIP ViT-B/16 encode_image (Derm1M reference pipeline), 512-d",
          "L": "v8 frozen V2|pd+dl features, 7168-d [pd_masked 2048 | pd_ring 2048 | dl_masked 1536 | dl_ring 1536]",
          "P": "v8feats pd whole, 2048-d (P+L control)"}, "G_sources": {k: {kk: v[kk] for kk in ("n", "keys_sha1", "transform", "model")} for k, v in gm.items()},
          "T3_G_source": "pad_e7 (primary), pad_p27 (sensitivity)", "arms": {"primary": "A", "controls": ["G", "L", "P+L", "A-small", "G+Lm", "G+Lz"],
          "secondary": ["B", "C"]}, "holm_family": "every gate-reproduced T1-T3 comparison for A", "bootstrap": "boot.FoldBoot 10000 seed 20261215",
          "registration_sha256": _sha(ROOT / "docs/PREREGISTRATION_V11.md"), "registration_commit": git("log", "-1", "--format=%H", "--", "docs/PREREGISTRATION_V11.md"),
          "code_commit": git("rev-parse", "HEAD"), "code_sha256": {p.name: _sha(p) for p in sorted(HERE.glob("*.py"))},
          "dev_log_sha256": _sha(LOG), "frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "confirmation_scores_existing_at_freeze": "none"}
    tmp = f.with_suffix(".tmp"); json.dump(fr, open(tmp, "w"), indent=1, default=str); os.replace(tmp, f); print("V11_FROZEN", fr["alpha"], fr["code_commit"], flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("score", "loc", "ablate"):
        import score; getattr(score, cmd)()
    else:
        {"dev": dev, "select": select, "freeze": freeze}[cmd](*sys.argv[2:])

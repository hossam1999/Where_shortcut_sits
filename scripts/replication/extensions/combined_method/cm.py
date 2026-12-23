"""A84 (docs/extensions/combined_method_20261223/PROTOCOL.md): shared code.  New here: the weights for any number of classes, the weighted objective, the balanced validation score, the choice of the one version.
Reused unchanged: A83's raking (fc.rake), core.PairHead (standardisation, features, prediction, failure rule), core.leace_dxd, core.env_blocks, stages.a8_raw_splits, n19 / hl / lc raw splits.

All settings of one grid are fitted side by side: every setting has its own L-BFGS-B run (scipy, start 0, 500 iterations + the registered retry, ftol 1e-10, CPU, float64), and the matrix products
that all runs need are computed together in one pass over the data.  The objective, the solver and its limits are PairHead's (two classes) and bench.fit's (nine classes)."""
import json, os, sys, threading
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path.insert(0, str(EXT / "final_checks")); import fc
assert Path(fc.__file__).resolve() == EXT / "final_checks/fc.py"
lc, H, N, el, fo = fc.lc, fc.H, fc.N, fc.el, fc.fo; ROOT = lc.ROOT; BRANCH = lc.BRANCH; POS = lc.POS; VIEWS = ("clean",) + POS
DOC = ROOT / "docs/extensions/combined_method_20261223"; RES = ROOT / "results/extensions/combined_method_20261223"; PRED = ROOT / "results/predictions/A84_combined_method"; PRIV = Path(os.environ.get("CM_PRIV", "/workspace/data/combined_method"))
CS = (0.3, 1.0, 3.0, 10.0, 30.0); LAMS = (0.01, 0.1, 1.0); GRID = tuple((l, c) for l in LAMS for c in CS); GRID9 = tuple((l, c) for l in (0.01, 0.1) for c in (0.3, 3.0, 30.0)); MARGIN = 0.002
#          weights, erasure, lesion crop
VERSIONS = {"V1": (True, False, False), "V2": (True, True, False), "V3": (True, False, True)}; ARMS = {**VERSIONS, "T3": (False, False, False), "T4": (False, True, False)}
SETS = ("ISIC2018", "ISIC2019", "BCN20000", "PAD", "HAM10000", "HIBA"); LEVEL = 98.75; MIN_VALID = 9_900; LOSS = -0.01


# ------------------------------------------------------------------ weights
def rake_labels(m, A, y):
    """fc.rw_all for any number of classes (two classes: the same numbers): inside each diagnosis every eligible artifact label gets the share it has in the whole set; totals of the diagnoses
    unchanged; cut at 20 times the mean; at most 200 rounds.  No eligible label: weights of 1."""
    A = np.asarray(A); y = np.asarray(y); w = np.ones(len(y)); used = m.VF.eligible(A, y) if A.ndim == 2 and A.shape[1] else []; info = {"artifacts": list(map(int, used))}
    if not used: return w, info
    for c in np.unique(y):
        i = np.flatnonzero(y == c); w[i], r, e = fc.rake([(A[i, j], [1 - A[:, j].mean(), A[:, j].mean()]) for j in used], 0.0, 20.0)
        info[f"label {c}"] = {"rounds": r, "largest_difference": e, "largest_weight": float(w[i].max()), "effective_share": float(fc.ess(w[i]) / len(i))}
    return w, info


def auc(y, s, w=None):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s, sample_weight=w))


# ------------------------------------------------------------------ weighted objective
def evaluate(x, y, rw, trip, u, K, P, C, lam):
    """N times the loss and its gradient for B settings at once.  x (n, d); y (n,); rw: weight of each row (weight of its original / number of its views); trip (t, 3): rows clean, inside, outside of the
    originals that have copies; u (t,): weights of these originals; P (B, (d+1) K); C, lam (B,).
    N loss = sum_i u_i (mean_v CE_iv + lam D_i) + ||W||^2 / (2 C);  D_i = sum over the two copies of ||centred logit difference||^2 / (K - 1), for two classes ((z_c - z_in)^2 + (z_c - z_out)^2) / 2."""
    n, d = x.shape; B = len(P); Q = P.reshape(B, d + 1, K); W, b = Q[:, :-1], Q[:, -1]; Z = (x @ W.transpose(1, 0, 2).reshape(d, B * K)).reshape(n, B, K) + b
    mx = Z.max(2, keepdims=True); lse = mx[..., 0] + np.log(np.exp(Z - mx).sum(2)); j = np.arange(n); v = rw @ (lse - Z[j, :, y]) + (W ** 2).sum((1, 2)) / (2 * C)
    R = np.exp(Z - lse[..., None]); R[j, :, y] -= 1.0; R *= rw[:, None, None]; gb = R.sum(0)
    if len(trip) and lam.any():
        a = trip[:, 0]; k = lam / (K - 1)
        for o in (trip[:, 1], trip[:, 2]): D = Z[a] - Z[o]; D -= D.mean(2, keepdims=True); D2 = u[:, None, None] * D; v = v + k * (D2 * D).sum((0, 2)); D2 *= 2 * k[None, :, None]; R[a] += D2; R[o] -= D2     # every row occurs once per column of trip
    G = (R.reshape(n, B * K).T @ x).reshape(B, K, d).transpose(0, 2, 1) + W / C[:, None, None]; return v, np.concatenate([G, gb[:, None, :]], 1).reshape(B, -1)


class Together:
    """Runs one solver per setting in its own thread; when every running solver waits for a value, all of them are computed in one call."""
    def __init__(self, fun, n): self.fun, self.alive, self.cv, self.ask, self.ans, self.err, self.calls = fun, n, threading.Condition(), {}, {}, None, 0
    def __call__(self, i, p):
        with self.cv:
            self.ask[i] = p.copy(); self.cv.notify_all()
            while i not in self.ans and self.err is None: self.cv.wait()
            if self.err is not None: raise RuntimeError("batch evaluation failed") from self.err
            return self.ans.pop(i)
    def leave(self):
        with self.cv: self.alive -= 1; self.cv.notify_all()
    def serve(self):
        while True:
            with self.cv:
                while self.alive and len(self.ask) < self.alive: self.cv.wait()
                if not self.alive: return
                q, self.ask = self.ask, {}
            k = sorted(q)
            try: v, g = self.fun(np.stack([q[i] for i in k]), k); self.calls += 1; e = None
            except BaseException as ex: e = ex
            with self.cv:
                if e is not None: self.err = e; self.cv.notify_all(); return
                self.ans.update({i: (float(v[a]), g[a].copy()) for a, i in enumerate(k)}); self.cv.notify_all()


def fit_grid(m, x, y, orig, trip, u, settings, K=2, maxiter=500, ftol=1e-10):
    """One classifier per (lambda, C).  x: standardised features of all rows; orig: original of each row; trip: rows (clean, inside, outside) of each original with copies; u: weight per original, mean 1.
    Returns {(lambda, C): dict(W, converged, n_iter, message, components)}."""
    from scipy.optimize import minimize
    y, orig, trip, u = np.asarray(y), np.asarray(orig), np.asarray(trip, int).reshape(-1, 3), np.asarray(u, float); No = len(u); cnt = np.bincount(orig, minlength=No); assert cnt.min() > 0 and np.isclose(u.mean(), 1) and (u >= 0).all() and set(np.unique(y)) == set(range(K)) and np.isfinite(x).all()
    assert len(trip) == 0 or ((orig[trip] == orig[trip[:, :1]]).all() and len(np.unique(trip)) == trip.size); rw = u[orig] / cnt[orig]; ut = u[orig[trip[:, 0]]] if len(trip) else np.zeros(0); L, C = (np.array([s[i] for s in settings], float) for i in (0, 1)); out = {}
    T = Together(lambda P, k: evaluate(x, y, rw, trip, ut, K, P, C[k], L[k]), len(settings))
    def run(i):
        try:
            f = lambda p: T(i, p); r = minimize(f, np.zeros((x.shape[1] + 1) * K), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=ftol)); n, msg, ok = int(r.nit), str(r.message), bool(r.success)
            if not ok and "ITERATIONS" in msg.upper(): r = minimize(f, r.x, jac=True, method="L-BFGS-B", options=dict(maxiter=4 * maxiter, ftol=ftol)); n, msg, ok = n + int(r.nit), "retry: " + str(r.message), bool(r.success)
            out[settings[i]] = dict(W=r.x.reshape(-1, K), converged=ok, n_iter=n, message=msg, components={"objective": float(r.fun) / No})
        except BaseException as e: out[settings[i]] = e
        finally: T.leave()
    th = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(settings))]; [t.start() for t in th]; T.serve(); [t.join() for t in th]
    for s, r in out.items():
        if isinstance(r, BaseException): raise RuntimeError(f"setting {s}") from (T.err or r)
    return out


def head(m, stats, r):
    """A PairHead that holds one result of fit_grid."""
    h = m.X.PairHead(1.0); h.stats, h.W, h.converged, h.n_iter, h.message, h.components = stats, r["W"], r["converged"], r["n_iter"], r["message"], r["components"]; return h


# ------------------------------------------------------------------ erasure and packed classifiers
def erasure(m, B, y, A):
    """T4's erasure map fitted on the rows B (unweighted) with the eligible columns of A; returns (parts or None, used)."""
    used = m.VF.eligible(A, y)
    if not used: return None, []
    e = N._leace_parts(m.X.leace_dxd(np.concatenate(B, 1), y, A[:, used])); assert e is not None; return e, list(map(int, used))


def apply(e, B):
    B = [np.asarray(b, np.float64) for b in B]
    if e is None: return B
    Z = np.concatenate(B, 1); Z = Z - ((Z - e[0]) @ e[1]) @ e[2]; cut = np.cumsum([0] + [b.shape[1] for b in B]); return [Z[:, i:j] for i, j in zip(cut, cut[1:])]


def pack(stats, W, e, used):
    o = {"W": W, "mu_std": np.stack([s[0] for s in stats]), "sd_std": np.stack([s[1] for s in stats]), "used": np.array(used, int)}
    if e is not None: o.update(e_mu=e[0], e_L=e[1], e_R=e[2])
    return o


def predict(m, P, B):
    """Probabilities (n, K) of a packed classifier."""
    B = apply((P["e_mu"], P["e_L"], P["e_R"]) if "e_L" in P else None, B); assert len(B) == len(P["mu_std"]); h = m.X.PairHead(1.0); h.stats = list(zip(P["mu_std"], P["sd_std"])); h.W = P["W"]; return h.predict_proba(B)


# ------------------------------------------------------------------ one split: training triplets and the validation set in three versions
def with_crop(R, crop):
    """The raw split R with the two crop blocks (class token, mean patch token of the lesion crop) added.  crop(version, ids) -> (n, 2048)."""
    ids = np.asarray(R["ids"])
    def add(B, v, q): Z = np.asarray(crop(v, ids[np.asarray(q, int)]), np.float64); return list(B) + [Z[:, :1024], Z[:, 1024:]]
    return {**R, "clean": lambda q: add(R["clean"](q), "clean", q), "disc": lambda q, v: add(R["disc"](q, v), v, q)}


def triplets(R):
    tr = R["tr"]; n = len(tr); B = [R["clean"](tr), R["disc"](tr, "inside"), R["disc"](tr, "outside")]; nat = np.asarray(R["nat"])[tr]
    return [np.concatenate(z) for z in zip(*B)], np.tile(R["y"][tr], 3), np.tile(np.arange(n), 3), np.arange(3 * n).reshape(3, n).T, np.c_[np.repeat([0, 1, 1], n), np.tile(nat, (3, 1))] if nat.shape[1] else np.repeat([0, 1, 1], n)[:, None]


def val_sets(m, R):
    """The validation images unmarked, and with the disc inside / outside on the images that carry it in the training environment (T4's own validation sets)."""
    va = R["va"]; return {"clean": R["clean"](va), **{v: m.X.env_blocks(R["clean"], R["disc"], va, np.asarray(R["pres_va"], bool), v) for v in POS}}


def balanced(y, S, w):
    """S {version: score}: weighted AUROC per version and their mean (the balanced validation AUROC)."""
    a = {v: auc(y, s, w) for v, s in S.items()}; return float(np.mean([a[v] for v in VIEWS])), a


def fit_arm(m, R, arm, nat_va, settings=GRID):
    """All settings of one arm on one split.  R: raw split without test rows; nat_va: artifact labels of the validation images (used by the balanced score only).  Returns (scores, grid report, get) with get(setting) -> packed classifier."""
    assert len(R["te"]) == 0, "test rows were handed over"; weighted, erase, crop = ARMS[arm]; yt, yv = R["y"][R["tr"]], R["y"][R["va"]]; B, y, orig, trip, A = triplets(R); assert len(B) == (6 if crop else 4)
    u, wi = rake_labels(m, np.asarray(R["nat"])[R["tr"]], yt) if weighted else (np.ones(len(yt)), None); wv, vi = rake_labels(m, nat_va, yv); e, used = erasure(m, B, y, A) if erase else (None, [])
    B = apply(e, B); h = m.X.PairHead(1.0).fit_stats(B); x = h.features(B); del B; F = fit_grid(m, x, y, orig, trip, u, list(settings)); del x; V = {v: h.features(apply(e, b)) for v, b in val_sets(m, R).items()}; sc, plain, rep, fails = {}, {}, {}, {}
    for s, r in F.items():
        S = {v: (lambda z: z[:, 1] - z[:, 0])(q @ r["W"][:-1] + r["W"][-1]) for v, q in V.items()}; sc[s], a = balanced(yv, S, wv); p = {v: auc(yv, q) for v, q in S.items()}; plain[s] = (p["inside"] + p["outside"]) / 2; mf = m.X.material_failure(head(m, h.stats, r))
        rep[f"{s[0]}|{s[1]}"] = {"balanced": sc[s], "balanced_by_version": a, "plain_by_version": p, "plain_two_positions": plain[s], "converged": r["converged"], "n_iter": r["n_iter"], "message": r["message"], "material_failure": mf, **r["components"]}
        if mf: fails[s] = mf
    info = {"erased": used, "training_weights": wi, "validation_weights": vi, "originals": {"train": len(yt), "train_melanoma": int(yt.sum()), "val": len(yv), "val_melanoma": int(yv.sum())}}
    return {"balanced": sc, "plain": plain, "fails": fails, "info": info}, rep, lambda s: pack(h.stats, F[s]["W"], e, used)


def choose(m, scores, fails):
    """The existing rule: highest score, ties to the smaller lambda, then the smaller C; a failed setting is never chosen; the arm stops if more than half of the settings failed."""
    k, status, guard = m.X.guarded_select(scores, fails); return {"lambda": None if k is None else k[0], "C": None if k is None else k[1], "score": None if k is None else scores[k], "status": status, "guard_fired": guard, "n_tried": len(scores), "failed": [{"lambda": a, "C": c, "reason": r} for (a, c), r in fails.items()]}


def choose_version(T):
    """T {version: {set: mean balanced validation AUROC over its splits}} -> (version, {version: mean over the sets}).  V1 if within 0.002 of the highest, else V2 if within 0.002, else the highest."""
    assert set(T) == set(VERSIONS) and all(set(q) == set(SETS) for q in T.values()); M = {v: float(np.mean([q[s] for s in SETS])) for v, q in T.items()}; top = max(M.values())
    return next((v for v in ("V1", "V2") if M[v] >= top - MARGIN - 1e-12), "V3"), M

"""A73 am. 17 extension core (pure functions; no I/O, no directory creation, no GPU).  See docs/extensions/a7_a8_pad/PROTOCOL.md.
  B2 / B3   constrained class-specific decision adjustment (PAD six-class)
  A8        paired counterfactual consistency head (two-logit, BlockProbe convention)
  A7        masked-only arm with within-class LEACE (ablate.Arm convention (False, "masked", True))
  boot      paired-bootstrap helpers (finite-draw p, per-draw worse position)"""
import hashlib, itertools, json
import numpy as np
from scipy.optimize import minimize

# ======================================================================== PAD B0-B3
TAUS = (0.0, 0.5, 1.0); DELTAS = (-0.25, 0.0, 0.25); RHOS = (0.01, 0.05, 0.20); FLOOR = 0.010; EPS = 1e-12; SEED = 20261215


def center(v): v = np.asarray(v, float); return v - v.mean(-1, keepdims=True)


def decide(P, b):
    """argmax_c log(max(p_c, 1e-12)) + b_c; numpy argmax returns the lowest index on ties."""
    P = np.asarray(P, float)
    if P.ndim != 2 or not np.isfinite(P).all() or (P < 0).any() or np.abs(P.sum(1) - 1).max() > 1e-6: raise ValueError("invalid probabilities")
    return np.argmax(np.log(np.maximum(P, 1e-12)) + np.asarray(b, float)[None, :], 1)


def acc_bacc(y, pr, K):
    rec = [(pr[y == c] == c).mean() for c in range(K) if (y == c).any()]; return float((pr == y).mean()), float(np.mean(rec))


def candidates(prior):
    """All (tau, delta, b) in deterministic order: tau ascending, delta lexicographic over DELTAS^K.  b = center(-tau log pi + delta)."""
    prior = np.asarray(prior, float); K = len(prior)
    if (prior <= 0).any(): raise ValueError("every class must be present in training")
    for tau in TAUS:
        for d in itertools.product(DELTAS, repeat=K):
            d = np.array(d); yield tau, d, center(-tau * np.log(prior) + d)


def b1_choose(y, P, prior):
    """Am. 15 rule (d7.choose_tau): max BACC s.t. acc >= acc(tau=0) - 0.01; ties -> smaller tau."""
    K = P.shape[1]; sc = {t: acc_bacc(y, decide(P, center(-t * np.log(prior))), K) for t in TAUS}; a0 = sc[0.0][0]
    ok = [t for t in TAUS if sc[t][0] >= a0 - FLOOR - EPS]; best = max(sc[t][1] for t in ok); return min(t for t in ok if sc[t][1] == best), sc


def fit_offsets(y, P, prior, rho):
    """Best candidate on (y, P) for objective macro_recall - rho * mean(center(delta)^2), s.t. accuracy >= B0 accuracy - 0.010.
    Ties (1e-12): higher accuracy, smaller ||b||, smaller tau, lexicographically smaller delta.  Returns dict (always feasible: the zero
    adjustment tau = 0, delta = 0 satisfies the constraint)."""
    K = P.shape[1]; L = np.log(np.maximum(np.asarray(P, float), 1e-12)); y = np.asarray(y)
    a0 = float((L.argmax(1) == y).mean()); present = [c for c in range(K) if (y == c).any()]; best = None; n = nf = 0
    for tau, d, b in candidates(prior):
        n += 1; pr = np.argmax(L + b[None, :], 1); acc = float((pr == y).mean())
        if acc < a0 - FLOOR - EPS: continue
        nf += 1; mr = float(np.mean([(pr[y == c] == c).mean() for c in present])); obj = mr - rho * float(np.mean(center(d) ** 2))
        key = (obj, acc, -float(np.linalg.norm(b)), -tau, tuple(-x for x in d))
        if best is None or _better(key, best[0]): best = (key, {"tau": tau, "delta": d.tolist(), "b": b.tolist(), "objective": obj, "accuracy": acc, "macro_recall": mr})
    out = best[1]; out.update(n_candidates=n, n_feasible=nf, b0_accuracy=a0); return out


def _better(k, ref):
    if k[0] > ref[0] + EPS: return True
    if k[0] < ref[0] - EPS: return False
    return k[1:] > ref[1:]


def inner_parts(y, g, seed=SEED):
    """Inner patient-grouped stratified 3-way (else 2-way) split of the outer validation rows; None if neither supports every class in
    each fitting pair.  Returns (n_parts, list of held-out index arrays)."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y); classes = set(np.unique(y))
    for k in (3, 2):
        try:
            parts = [te for _, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g)]
        except ValueError:
            continue
        if all(set(y[np.setdiff1d(np.arange(len(y)), te)]) == classes for te in parts): return k, parts
    return None, None


def b2_fit(y, P, g, prior, K=6):
    """Full B2 selection on one outer validation fold.  Returns dict with the frozen (tau, delta, b) and the selection log."""
    y = np.asarray(y); log = {"prior": np.asarray(prior).tolist()}
    if set(np.unique(y)) != set(range(K)):
        return {"rule": "B0 (class absent from validation)", "tau": 0.0, "delta": [0.0] * K, "b": [0.0] * K, "fallback": "absent_class", **log}
    k, parts = inner_parts(y, g)
    if k is None:
        f = fit_offsets(y, P, prior, 0.20); return {"rule": "B2", "rho": 0.20, "fallback": "small_sample_fixed_rho", **f, **log}
    pooled = {}
    for rho in RHOS:
        dec = np.full(len(y), -1)
        for te in parts:
            tr = np.setdiff1d(np.arange(len(y)), te); f = fit_offsets(y[tr], P[tr], prior, rho); dec[te] = decide(P[te], f["b"])
        pooled[rho] = acc_bacc(y, dec, K)
    a0 = acc_bacc(y, decide(P, np.zeros(K)), K)[0]; ok = [r for r in RHOS if pooled[r][0] >= a0 - FLOOR - EPS]
    log.update(inner_parts=k, inner_pooled={str(r): {"accuracy": pooled[r][0], "bacc": pooled[r][1]} for r in RHOS}, inner_b0_accuracy=a0)
    if not ok: return {"rule": "B0 (no rho met the floor)", "tau": 0.0, "delta": [0.0] * K, "b": [0.0] * K, "fallback": "no_feasible_rho", **log}
    rho = max(ok, key=lambda r: (pooled[r][1], pooled[r][0], r)); f = fit_offsets(y, P, prior, rho)
    return {"rule": "B2", "rho": rho, "fallback": None, **f, **log}


def b3_fit(y, P, prior): return {"rule": "B3", "rho": 0.0, **fit_offsets(y, P, prior, 0.0)}


# ======================================================================== A8 head
class PairHead:
    """Two-logit linear head on BlockProbe features (training standardisation + unit norm per block, block weights 1).
    rows: features of every training row; orig: original index per row (0..N-1); var: 0 clean, 1 inside, 2 outside, -1 single (T0).
    loss = mean_i( mean_v CE + lam * D_i ) + ||W||^2 / (2 C N),  D_i = ((z_c - z_in)^2 + (z_c - z_out)^2) / 2,  z = logit1 - logit0."""
    def __init__(self, C, lam=0.0, maxiter=500, ftol=1e-10): self.C, self.lam, self.maxiter, self.ftol = float(C), float(lam), maxiter, ftol

    def fit_stats(self, blocks):
        self.stats = [(b.mean(0), np.maximum(b.std(0), 1e-6)) for b in map(lambda a: np.asarray(a, np.float64), blocks)]; return self

    def features(self, blocks):
        out = []
        for a, (mu, sd) in zip(blocks, self.stats):
            z = (np.asarray(a, np.float64) - mu) / sd; out.append(z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12))
        return np.concatenate(out, 1)

    def objective(self, flat, x, y, w, pairs, N):
        d = x.shape[1]; P = flat.reshape(d + 1, 2); W, b = P[:-1], P[-1]; Z = x @ W + b; lse = np.logaddexp(Z[:, 0], Z[:, 1])
        ce = lse - Z[np.arange(len(y)), y]; loss = float((w * ce).sum()) / N + float((W * W).sum()) / (2 * self.C * N)
        R = np.exp(Z - lse[:, None]); R[np.arange(len(y)), y] -= 1.0; R *= (w / N)[:, None]
        # Engineering (2026-12-18, bitwise-identical; tests/extensions/a7_a8_pad/test_a8_speed.py): x.T @ R and x.T @ gZ come from ONE pass,
        # (stack(R, gZ).T @ x).T, which streams x in row order (about 3-5x faster than x.T @ R); every addition keeps its original order.
        pen_on = bool(self.lam and len(pairs)); pen = 0.0
        if pen_on:
            m = Z[:, 1] - Z[:, 0]; c, i, o = pairs[:, 0], pairs[:, 1], pairs[:, 2]; di, do = m[c] - m[i], m[c] - m[o]
            pen = float((di ** 2 + do ** 2).sum()) / 2 / N; loss += self.lam * pen
            gm = np.zeros(len(m)); np.add.at(gm, c, di + do); np.add.at(gm, i, -di); np.add.at(gm, o, -do); gm *= self.lam / N
            gZ = np.c_[-gm, gm]; XtRG = (np.concatenate([R, gZ], 1).T @ x).T; XtR, XtG = XtRG[:, :2], XtRG[:, 2:]
        else:
            XtR = (R.T @ x).T
        G = np.vstack([XtR + W / (self.C * N), R.sum(0)[None]])
        if pen_on: G = G + np.vstack([XtG, gZ.sum(0)[None]])
        self._last = {"ce": float((w * ce).sum()) / N, "pen": pen, "reg": float((W * W).sum()) / (2 * self.C * N)}
        return loss, G.ravel()

    def fit(self, blocks, y, orig, var, prep=None):
        """prep: optional (stats, x) = (fit_stats(blocks).stats, features(blocks)) computed once for these exact blocks (identical for every C / lambda)."""
        y = np.asarray(y); orig = np.asarray(orig); var = np.asarray(var)
        if not np.issubdtype(y.dtype, np.integer) or set(np.unique(y)) != {0, 1}: raise ValueError("binary integer labels required")
        N = len(np.unique(orig)); cnt = np.bincount(orig); w = 1.0 / cnt[orig]                 # each original: equal total weight 1
        if prep is None: self.fit_stats(blocks); x = self.features(blocks)
        else: self.stats, x = prep
        pairs = _triplets(orig, var) if self.lam else np.zeros((0, 3), int)
        if self.lam and len(pairs) != N: raise ValueError("pair penalty needs a complete triplet for every original")
        def f(p):                                   # solver sees N x loss (same minimiser; BlockProbe's scale, so ftol / gtol act as in BlockProbe)
            v, g = self.objective(p, x, y, w, pairs, N); return v * N, g * N
        r = minimize(f, np.zeros((x.shape[1] + 1) * 2), jac=True, method="L-BFGS-B", options=dict(maxiter=self.maxiter, ftol=self.ftol))
        self.converged, self.n_iter, self.message = bool(r.success), int(r.nit), str(r.message)
        if not r.success and "ITERATIONS" in self.message.upper():
            r = minimize(f, r.x, jac=True, method="L-BFGS-B", options=dict(maxiter=4 * self.maxiter, ftol=self.ftol))
            self.converged, self.n_iter, self.message = bool(r.success), self.n_iter + int(r.nit), "retry: " + str(r.message)
        self.W = r.x.reshape(x.shape[1] + 1, 2); f(r.x); self.components = dict(self._last)
        m = x @ (self.W[:-1, 1] - self.W[:-1, 0]); self.components["train_margin_sd"] = float(m.std()); return self

    def predict_proba(self, blocks):
        Z = self.features(blocks) @ self.W[:-1] + self.W[-1]; Z -= Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)


def _triplets(orig, var):
    """(N x 3) row indices (clean, inside, outside) per original; raises unless each original has exactly one of each."""
    T = np.full((orig.max() + 1, 3), -1)
    for r, (o, v) in enumerate(zip(orig, var)):
        if v not in (0, 1, 2) or T[o, v] != -1: raise ValueError("duplicate or invalid variant")
        T[o, v] = r
    if (T < 0).any(): raise ValueError("incomplete triplet")
    return T


def t0_position(image_id):
    """Fixed label-independent position for a disc-present original in the shared-head T0: sha1 first byte even -> inside."""
    return "inside" if hashlib.sha1(str(image_id).encode()).digest()[0] % 2 == 0 else "outside"


# ======================================================================== A7 arm
class A7:
    """Masked-only (first 2,048 columns of block 5) + within-class LEACE over the eligible training flags; single block weight alpha.
    erase=False gives exactly ablate.Arm('A1')."""
    MASKED = 2048

    def __init__(self, alpha, C, erase=True, eligible=None, leace=None, probe=None):
        self.alpha, self.C, self.erase = alpha, C, erase; self._elig, self._leace, self._probe = eligible, leace, probe

    def _sel(self, B):
        if len(B) != 5 or B[4].shape[1] != 2 * self.MASKED: raise ValueError("expected [L15, L18, L21, G, lesion(masked||ring)]")
        return [B[4][:, :self.MASKED]]

    def fit(self, B, y, A=None):
        S = self._sel(B); self.used = (self._elig(A, y) if (self.erase and A is not None) else []); self.f = None
        if self.used: self.f = self._leace(S[0], y, np.asarray(A)[:, self.used])
        self.m = self._probe([self.alpha], self.C, maxiter=500, device="cpu"); self.m.fit(self._t(S), y); return self

    def _t(self, S): return list(S) if self.f is None else [self.f(S[0]).astype(np.float64)]

    def predict_proba(self, B): return self.m.predict_proba(self._t(self._sel(B)))


# ======================================================================== bootstrap helpers
def p_two_sided(d):
    """Finite-draw two-sided p for a bootstrap difference distribution: (1 + #tail) / (B + 1), both tails, never 0."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]; B = len(d)
    if B == 0: return float("nan")
    return float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (B + 1)))


def interval(d, k=1):
    d = np.asarray(d, float); u = d[np.isfinite(d)]
    lo, hi = (100 * 0.025 / k, 100 * (1 - 0.025 / k))
    return {"lo": float(np.percentile(u, lo)) if len(u) else np.nan, "hi": float(np.percentile(u, hi)) if len(u) else np.nan,
            "lo95": float(np.percentile(u, 2.5)) if len(u) else np.nan, "hi95": float(np.percentile(u, 97.5)) if len(u) else np.nan,
            "p": p_two_sided(u), "n_usable": int(len(u)), "n_undefined": int(len(d) - len(u)), "k": k}


def worse_position_contrast(Da_in, Da_out, Db_in, Db_out, k=1):
    """Per-draw min over positions, computed separately per arm, then the difference."""
    return interval(np.minimum(Da_in, Da_out) - np.minimum(Db_in, Db_out), k)


def paired(Pa, Pb):
    """A paired contrast needs per-image predictions of both arms; a missing one returns None (never rebuilt from aggregates)."""
    return None if Pa is None or Pb is None else (Pa, Pb)


# ======================================================================== d x d within-class LEACE (CPU, numpy) for n > d
def leace_dxd(Xtr, y, A, shrink=0.1):
    """armv4.leace (within-class LEACE, shrinkage 0.1) with the d x d covariance, float64 on the CPU: the same map as v8dev.leace (which
    uses the n x n Gram form); used where n_train_rows > d (A8 triplets)."""
    X = np.asarray(Xtr, np.float64); A = np.asarray(A, np.float64); y = np.asarray(y); Xr = X.copy(); Ar = A.copy()
    for c in np.unique(y): m = y == c; Xr[m] -= X[m].mean(0); Ar[m] -= A[m].mean(0)
    mu = X.mean(0); n, d = Xr.shape; S = Xr.T @ Xr / n; S = (1 - shrink) * S + shrink * np.trace(S) / d * np.eye(d)
    l, V = np.linalg.eigh(S); l = np.clip(l, 1e-12, None); Wh = (V / np.sqrt(l)) @ V.T; Wi = (V * np.sqrt(l)) @ V.T
    U, s, _ = np.linalg.svd(Wh @ (Xr.T @ Ar / n), full_matrices=False); U = U[:, s > 1e-10 * max(s.max(), 1e-30)]; L, Rm = Wh @ U, U.T @ Wi
    return lambda Z: np.asarray(Z, np.float64) - ((np.asarray(Z, np.float64) - mu) @ L) @ Rm


# ======================================================================== reference refits (A73 am. 17 engineering correction, before any real-data fit)
REF_TOL = 0.005


def ref_accept(published, refit, tol=REF_TOL):
    """published / refit: {(position, test): AUROC} for one reference arm (inside/outside x reversed/clean).  The CPU float64 refit is
    accepted as the paired reference only if every |refit - published| <= tol; otherwise the reference is 'unavailable'.  Returns
    (accepted, rows with published, refit and delta for each cell)."""
    if set(published) != set(refit) or not published: raise ValueError("refit and published cells differ")
    rows = [{"position": k[0], "test": k[1], "published": float(published[k]), "refit": float(refit[k]), "delta": float(refit[k] - published[k])} for k in sorted(published)]
    return all(abs(r["delta"]) <= tol + 1e-12 for r in rows), rows        # 1e-12: float rounding at the boundary


def assert_cpu():
    """A7, A7@A1 and every A1-A6 / A8 / transfer reference refit run on the same device: CPU, float64, CUDA hidden."""
    import os, torch
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "" or torch.cuda.is_available(): raise RuntimeError("CUDA must be hidden for extension fits")


# ======================================================================== A8 evaluation helpers (engineering findings, 2026-12-18)
def env_blocks(clean_fn, disc_fn, rows, pres, v):
    """Blocks of an environment set: clean features for every row, the disc version at v ONLY for rows[pres] (disc_fn is never called
    for an absent row, so no artifact twin is needed or generated for validation / test rows without a disc)."""
    rows = np.asarray(rows); pres = np.asarray(pres, bool)
    if pres.shape != rows.shape: raise ValueError("presence vector misaligned with rows")
    B = [np.array(b, np.float64, copy=True) for b in clean_fn(rows)]
    if pres.any():
        D = disc_fn(rows[pres], v)
        if any(len(d) != int(pres.sum()) for d in D): raise ValueError("disc features misaligned")
        for j in range(len(B)): B[j][pres] = D[j]
    return B


def sensitivity_rows(pc, pv, y, intervened, **key):
    """Clean -> position change per class: on the actually intervened images (primary), and on the full population (separate summary).
    pc / pv: P(class 1) clean / at the position, same images in the same order."""
    pc, pv, y, iv = map(np.asarray, (pc, pv, y, intervened)); iv = iv.astype(bool); out = []
    if not (pc.shape == pv.shape == y.shape == iv.shape): raise ValueError("misaligned sensitivity inputs")
    lg = lambda p: np.log(np.clip(p, 1e-12, 1 - 1e-12) / (1 - np.clip(p, 1e-12, 1 - 1e-12)))
    for pop, m0 in (("intervened", iv), ("full population", np.ones_like(iv))):
        for cls in (0, 1):
            m = m0 & (y == cls); n = int(m.sum())
            out.append({**key, "population": pop, "class": cls, "n": n, "n_intervened": int((iv & (y == cls)).sum()), "n_class_total": int((y == cls).sum()),
                        "mean_abs_dp": float(np.abs(pv[m] - pc[m]).mean()) if n else np.nan, "flip_rate": float(((pv[m] > 0.5) != (pc[m] > 0.5)).mean()) if n else np.nan,
                        "margin_shift": float((lg(pv[m]) - lg(pc[m])).mean()) if n else np.nan})
    return out


def check_aligned(frames, keys=("split", "image", "group")):
    """Identical row order across a list of frames that all belong to ONE dataset and ONE split (see check_aligned_by_split)."""
    ref = None
    for f in frames:
        k = f[list(keys)].astype(str).to_numpy()
        if ref is None: ref = k
        elif k.shape != ref.shape or not (k == ref).all(): raise ValueError("prediction rows are not identically ordered")
    return True


def check_aligned_by_split(df, unit=("dataset", "split"), across=("arm", "position", "test"), keys=("image", "group", "label")):
    """Per-image prediction table (long format): within every (dataset, split), every (arm, position, test) block must list the same
    images, groups and labels in the same order, with no repeated image.  Different splits are never compared with each other.
    Returns {(dataset, split): n_images}."""
    unit = [c for c in unit if c in df.columns]; across = [c for c in across if c in df.columns]; out = {}
    for u, g in df.groupby(unit, sort=False):
        ref = None
        for a, h in g.groupby(across, sort=False):
            k = h[list(keys)].astype(str).to_numpy()
            if len(set(h["image"].astype(str))) != len(h): raise ValueError(f"repeated image within {u} {a}")
            if ref is None: ref, ra = k, a
            elif k.shape != ref.shape or not (k == ref).all(): raise ValueError(f"prediction rows not identically ordered within {u}: {a} vs {ra}")
        out[u if isinstance(u, tuple) else (u,)] = len(ref)
    return out


# ======================================================================== optimizer convergence (A8; registered retry, then the material-failure rule)
def material_failure(h):
    """None if the fit is usable, else the reason.  The registered retry (x4 iterations when the iteration limit was hit, as BlockProbe)
    has already run inside the head's fit; a fit that still did not converge, or has non-finite weights / objective, is a material failure:
    it cannot be selected, and at scoring time it stops that arm.  Works for PairHead (A8) and for A7 (its BlockProbe, .m)."""
    h = getattr(h, "m", h)
    W = getattr(h, "W", getattr(h, "weights", None))
    if W is None or not np.isfinite(np.asarray(W)).all(): return "non-finite weights"
    if not all(np.isfinite(v) for v in getattr(h, "components", {}).values()): return "non-finite objective"
    if not getattr(h, "converged", False): return f"not converged after the registered retry ({getattr(h, 'message', '')})"
    return None


def fit_message(h):
    h = getattr(h, "m", h); return {"converged": bool(getattr(h, "converged", False)), "n_iter": int(getattr(h, "n_iter", -1)), "message": str(getattr(h, "message", ""))}


def guarded_select(scores, failures):
    """Author's grid-failure rule (2026-12-18, before any extension fit).  scores {key: validation score}; failures {key: reason} for
    the settings that failed the material-failure check.  A failed setting is never chosen; the arm stops if no usable setting is left,
    or (guard) if more than half of its grid settings failed (5-setting grids: > 2; 15: > 7; 10: > 5).
    Returns (key or None, status, guard_fired)."""
    n, nf = len(scores), len(failures); guard = 2 * nf > n
    if guard: return None, f"stopped: guard fired ({nf} of {n} grid settings failed the material-failure check)", True
    k = select_valid(scores, list(failures))
    if k is None: return None, f"stopped: material optimizer failure in every grid setting ({nf} of {n})", False
    return k, "ok", False


def select_valid(scores, failed=()):
    """scores {(lam, C): mean validation AUROC}; failed: keys with a material failure (never selected).  Highest score; ties -> smaller
    lambda, then smaller C.  None if no candidate is usable."""
    ok = {k: v for k, v in scores.items() if k not in set(failed) and np.isfinite(v)}
    if not ok: return None
    best = max(ok.values()); return min(k for k, v in ok.items() if v == best)


# ======================================================================== hashes for checkpoint verification
def hash_arrays(*objs):
    """sha1 over shapes, dtypes and bytes of arrays (lists / tuples / dicts of arrays are walked in order; other objects via repr)."""
    h = hashlib.sha1()
    def walk(o):
        if isinstance(o, dict):
            for k in sorted(o, key=str): h.update(str(k).encode()); walk(o[k])
        elif isinstance(o, (list, tuple)):
            h.update(b"[%d" % len(o)); [walk(x) for x in o]; h.update(b"]")
        elif isinstance(o, np.ndarray) or hasattr(o, "__array__"):
            a = np.ascontiguousarray(np.asarray(o))
            if a.dtype == object: a = np.array([str(x) for x in a.ravel()]).reshape(a.shape)
            h.update(f"{a.dtype.str}{a.shape}".encode()); h.update(a.tobytes())
        else: h.update(repr(o).encode())
    for o in objs: walk(o)
    return h.hexdigest()


# ======================================================================== PAD six-class reporting (B0-B3)
def mc_metrics(y, pr, classes, g=None, ref=None):
    """Decision metrics: accuracy, BACC, weighted / macro F1, per class support, patients, recall, precision, FP, FN; SCC -> BCC/ACK and MEL
    errors; absent predicted classes; confusion; fixes / breaks vs ref (B0 decisions on the same rows)."""
    y = np.asarray(y); pr = np.asarray(pr); K = len(classes); cm = np.zeros((K, K), int); np.add.at(cm, (y, pr), 1)
    sup = cm.sum(1); pp = cm.sum(0); tp = np.diag(cm); rec = np.where(sup > 0, tp / np.maximum(sup, 1), np.nan); pre = np.where(pp > 0, tp / np.maximum(pp, 1), np.nan)
    f1 = np.where(sup + pp > 0, 2 * tp / np.maximum(sup + pp, 1), 0.0); present = sup > 0
    out = {"n": int(len(y)), "accuracy": float((pr == y).mean()), "bacc": float(np.nanmean(rec[present])), "weighted_f1": float((f1 * sup).sum() / sup.sum()),
           "macro_f1": float(f1[present].mean())}
    for c, n in enumerate(classes):
        out.update({f"support_{n}": int(sup[c]), f"recall_{n}": float(rec[c]), f"precision_{n}": float(pre[c]), f"fp_{n}": int(pp[c] - tp[c]), f"fn_{n}": int(sup[c] - tp[c]), f"f1_{n}": float(f1[c])})
        if g is not None: out[f"patients_{n}"] = int(len(set(np.asarray(g)[y == c])))
    if "SCC" in classes and "BCC" in classes and "ACK" in classes:
        i = classes.index; out["scc_to_bcc_ack"] = int(cm[i("SCC"), i("BCC")] + cm[i("SCC"), i("ACK")])
    if "MEL" in classes: out["mel_errors"] = int(sup[classes.index("MEL")] - tp[classes.index("MEL")])
    out["absent_predicted"] = ";".join(classes[c] for c in range(K) if pp[c] == 0); out["confusion"] = json.dumps(cm.tolist())
    if ref is not None:
        ref = np.asarray(ref); out["fixes_vs_B0"] = int(((ref != y) & (pr == y)).sum()); out["breaks_vs_B0"] = int(((ref == y) & (pr != y)).sum())
    return out


def prob_metrics(y, P, classes, bins=15):
    """From the ORIGINAL probabilities (unchanged by B1-B3): one-vs-rest AUROC / AP per class, macro and support-weighted; log loss;
    multi-class Brier; top-label ECE (equal-width bins).  Descriptive; no calibration claim."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(y); P = np.asarray(P, float); K = len(classes); out = {"n": int(len(y))}; au, ap, w = [], [], []
    for c, n in enumerate(classes):
        t = (y == c).astype(int)
        if 0 < t.sum() < len(t):
            a, p = float(roc_auc_score(t, P[:, c])), float(average_precision_score(t, P[:, c])); au.append(a); ap.append(p); w.append(t.sum())
        else: a = p = float("nan")
        out[f"auroc_ovr_{n}"] = a; out[f"ap_ovr_{n}"] = p
    w = np.asarray(w, float)
    out.update(auroc_ovr_macro=float(np.mean(au)), auroc_ovr_weighted=float(np.dot(au, w) / w.sum()), ap_ovr_macro=float(np.mean(ap)), ap_ovr_weighted=float(np.dot(ap, w) / w.sum()))
    Pc = np.clip(P, 1e-15, 1); out["log_loss"] = float(-np.log(Pc[np.arange(len(y)), y]).mean())
    out["brier"] = float(((P - np.eye(K)[y]) ** 2).sum(1).mean())
    conf = P.max(1); hit = (P.argmax(1) == y).astype(float); e = np.minimum((conf * bins).astype(int), bins - 1)
    out["ece_top_label"] = float(sum(abs(hit[e == b].mean() - conf[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any()))
    return out


# ======================================================================== binary location metrics (A7 / A8 reporting)
BIN_METRICS = {"auroc": "auroc", "bacc": "bacc", "sensitivity": "recall_1", "specificity": "recall_0"}


def binary_point(folds, probs):
    """Equal split means of AUROC, BACC, sensitivity and specificity at the registered threshold (argmax = P(class 1) > 0.5); folds: [(y, groups)]."""
    import boot
    pts = [boot.point(f[0], p) for f, p in zip(folds, probs)]
    return {k: float(np.mean([q[m] for q in pts])) for k, m in BIN_METRICS.items()}

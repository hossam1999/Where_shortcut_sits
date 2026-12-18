"""A73 am. 17 extension core (pure functions; no I/O, no directory creation, no GPU).  See docs/extensions/a7_a8_pad/PROTOCOL.md.
  B2 / B3   constrained class-specific decision adjustment (PAD six-class)
  A8        paired counterfactual consistency head (two-logit, BlockProbe convention)
  A7        masked-only arm with within-class LEACE (ablate.Arm convention (False, "masked", True))
  boot      paired-bootstrap helpers (finite-draw p, per-draw worse position)"""
import hashlib, itertools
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
        G = np.vstack([x.T @ R + W / (self.C * N), R.sum(0)[None]]); pen = 0.0
        if self.lam and len(pairs):
            m = Z[:, 1] - Z[:, 0]; c, i, o = pairs[:, 0], pairs[:, 1], pairs[:, 2]; di, do = m[c] - m[i], m[c] - m[o]
            pen = float((di ** 2 + do ** 2).sum()) / 2 / N; loss += self.lam * pen
            gm = np.zeros(len(m)); np.add.at(gm, c, di + do); np.add.at(gm, i, -di); np.add.at(gm, o, -do); gm *= self.lam / N
            gZ = np.c_[-gm, gm]; G = G + np.vstack([x.T @ gZ, gZ.sum(0)[None]])
        self._last = {"ce": float((w * ce).sum()) / N, "pen": pen, "reg": float((W * W).sum()) / (2 * self.C * N)}
        return loss, G.ravel()

    def fit(self, blocks, y, orig, var):
        y = np.asarray(y); orig = np.asarray(orig); var = np.asarray(var)
        if not np.issubdtype(y.dtype, np.integer) or set(np.unique(y)) != {0, 1}: raise ValueError("binary integer labels required")
        N = len(np.unique(orig)); cnt = np.bincount(orig); w = 1.0 / cnt[orig]                 # each original: equal total weight 1
        self.fit_stats(blocks); x = self.features(blocks); pairs = _triplets(orig, var) if self.lam else np.zeros((0, 3), int)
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
    """Identical row order (split, image, group) across every arm / position before any paired analysis."""
    ref = None
    for f in frames:
        k = f[list(keys)].astype(str).to_numpy()
        if ref is None: ref = k
        elif k.shape != ref.shape or not (k == ref).all(): raise ValueError("prediction rows are not identically ordered")
    return True

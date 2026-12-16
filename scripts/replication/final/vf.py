"""A73 Step 2: the final method vF (docs/PREREGISTRATION_VF.md, Step 2; fixed composition, no new search).
  vF     = DermFM-Zero blocks 15 / 18 / 21 + G (8 dihedral views, mean) + the v19 lesion block L (v8 pd + dl masked / ring views)
           + metadata block M (v19 encoding), with within-class LEACE always on over the image blocks (15 / 18 / 21 / G / L,
           concatenated), erasing the eligible artifact flags (C.eligible: every class >= 3 training images with and without the flag);
           no eligible flag -> no erasure.  LEACE = armv4.leace with shrinkage 0.1, computed by v8dev.leace (the same map without the
           d x d matrix; engineering only, checked equal below).
  vF-img = vF without M.
  Head: v13 BlockProbe (training-only per-block standardisation + unit norm), block weights 1 for the DermFM-Zero blocks and M,
        alpha for L.  alpha in {0.5, 1}, C in {0.3, 1, 3, 10, 30}, chosen on non-test rows by v19's rule (best development score on the
        comparison metric; ties -> smaller alpha, then smaller C):
          PAD: pooled accuracy of the 5-fold patient-grouped development CV over E7 train + val (StratifiedGroupKFold, seed 17)
          HAM: E7 validation accuracy (fit on E7 train)
          location test (Step 1b): training-environment validation accuracy (E5 protocol), disc flag erased
          Step 3 datasets: the archive's validation split (fit on its training split), the paper's headline metric (AUROC for binary,
          weighted F1 for multi-class), as the paper's comparison metric replaces accuracy.
    python vf.py leacecheck | select | freeze | loc"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import v13 as V, v19
from probe import BlockProbe
from sklearn.model_selection import StratifiedGroupKFold
RES = ROOT / "results/final"; RES.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.5, 1.0); CS = (0.3, 1.0, 3.0, 10.0, 30.0); TEST = {"HAM": "T2", "PAD": "T3"}; NIMG = 5      # 4 DermFM-Zero blocks + L


def eligible(A, y):
    import common as C
    return [] if A is None or np.asarray(A).shape[1] == 0 else C.eligible(A, y)


def leace_map(Xtr, y, A):
    import v8dev as D
    return D.leace(Xtr, y, A)


class VF:
    """Blocks: list of arrays [15, 18, 21, G, L] (+ [M] unless img).  A: training flags (n_train x j) or None."""
    def __init__(self, alpha, C, img=False):
        self.alpha, self.C, self.img = alpha, C, img

    def fit(self, B, y, A=None):
        self.used = eligible(A, y); self.f = None; self.dims = [b.shape[1] for b in B[:NIMG]]
        if self.used:
            self.f = leace_map(np.concatenate(B[:NIMG], 1), y, np.asarray(A)[:, self.used])
        w = [1.0] * 4 + [self.alpha] + ([] if self.img else [1.0])
        self.m = BlockProbe(w, self.C, maxiter=500); self.m.fit(self._t(B), y); return self

    def _t(self, B):
        if self.f is None: return list(B)
        Z = self.f(np.concatenate(B[:NIMG], 1)).astype(np.float64); cut = np.cumsum([0] + self.dims)
        return [Z[:, cut[i]:cut[i + 1]] for i in range(NIMG)] + list(B[NIMG:])

    def predict_proba(self, B): return self.m.predict_proba(self._t(B))


def score(metric, y, P):
    if metric == "accuracy": return float((P.argmax(1) == y).mean())
    if metric == "auroc":
        from sklearn.metrics import roc_auc_score; return float(roc_auc_score(y, P[:, 1]))
    from sklearn.metrics import f1_score; return float(f1_score(y, P.argmax(1), average="weighted"))


def grid(evalf):
    """evalf(alpha, C) -> score; returns (alpha, C, all scores) with ties -> smaller alpha, then smaller C."""
    sc = {(a, c): evalf(a, c) for a in ALPHAS for c in CS}; best = max(sc.values())
    a, c = min(k for k, v in sc.items() if v == best); return a, c, {f"{k[0]}|{k[1]}": round(v, 6) for k, v in sc.items()}


def blocks(ds, keys, img):
    B = v19.blocks(ds, keys); return B[:NIMG] if img else B                                   # [15, 18, 21, G, L, M]


def select():
    out = {}
    for ds in ("PAD", "HAM"):
        d, _, y, idx = V.task_data(TEST[ds]); keys = list(d.image); sp = d.split.to_numpy()
        for img in (False, True):
            B = blocks(ds, keys, img); name = "vF-img" if img else "vF"
            if ds == "HAM":
                tr, va = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val")
                ev = lambda a, c: score("accuracy", y[va], VF(a, c, img).fit([b[tr] for b in B], y[tr]).predict_proba([b[va] for b in B]))
            else:
                dev = np.flatnonzero(sp != "test"); g = d.cluster.astype(str).to_numpy()
                folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=17).split(np.zeros(len(dev)), y[dev], g[dev]))
                def ev(a, c):
                    ok = 0
                    for i, j in folds:
                        ok += int((VF(a, c, img).fit([b[dev[i]] for b in B], y[dev[i]]).predict_proba([b[dev[j]] for b in B]).argmax(1) == y[dev[j]]).sum())
                    return ok / len(dev)
            a, c, sc = grid(ev); out[f"{ds}|{name}"] = {"alpha": a, "C": c, "dev_scores": sc}; print(ds, name, a, c, flush=True)
    json.dump(out, open(RES / "vf_selection.json", "w"), indent=1); return out


def leacecheck():
    """armv4.leace and v8dev.leace give the same map (engineering-only equivalence), on the Step 1b inside-disc training data."""
    import s1b, armv4
    d, idx, y, blk, A = s1b.inputs("inside"); X = np.concatenate([blk(b)["train"] for b in (15, 18, 21, "G")], 1)
    Z = np.concatenate([blk(b)["test"] for b in (15, 18, 21, "G")], 1)
    f1 = armv4.leace(X, y["train"], A[:, None]); f2 = leace_map(X, y["train"], A[:, None])
    a, b = f1(Z), f2(Z); r = float(np.abs(a - b).max() / np.abs(a).max()); print("LEACE_CHECK max rel diff", r, flush=True)
    json.dump({"max_relative_difference": r, "d": int(X.shape[1])}, open(RES / "vf_leace_check.json", "w")); assert r < 1e-4


def freeze():
    sel = json.load(open(RES / "vf_selection.json")); commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    fz = {"method": "vF / vF-img (docs/PREREGISTRATION_VF.md Step 2, Amendment 1)", "frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
          "code": "scripts/replication/final/vf.py", "code_commit_at_freeze": commit,
          "composition": {"image_blocks": ["DermFM-Zero block 15", "block 18", "block 21", "G (block 24, normed)", "L (v8 pd + dl, masked + ring views)"],
                          "views": "8 dihedral, mean", "metadata_block": "M (v19 encoding; vF only)", "leace": "within-class, shrinkage 0.1, over the concatenated image blocks; eligible flags only",
                          "head": "v13 BlockProbe, weights 1 (DermFM-Zero blocks, M) and alpha (L)"},
          "grid": {"alpha": list(ALPHAS), "C": list(CS), "ties": "smaller alpha, then smaller C"},
          "settings": sel,
          "selection_rules": {"PAD": "5-fold patient-grouped dev CV over E7 train + val, seed 17, accuracy", "HAM": "E7 val accuracy",
                              "location": "E5 training-environment validation accuracy; disc flag erased",
                              "step3": "archive validation split (fit on training split); headline metric: AUROC (binary) / weighted F1 (multi-class); flags: none unless the dataset ships artifact flags; recorded in results/final/step3_choices.json before any Step 3 score"},
          "step3_primary": "vF-img vs image-only probes (Amendment 1); vF secondary vs probe + M on datasets with metadata"}
    json.dump(fz, open(RES / "frozen.json", "w"), indent=1); print("VF_FROZEN", flush=True)


def loc():
    """Step 1b location test with vF and vF-img added (reported).  Disc flag erased by LEACE when eligible."""
    import s1b

    def extra(v, blk, y, A):
        P, ch = {}, {}
        for img in (False, True):
            B = [blk(b) for b in (15, 18, 21, "G", "L")] + ([] if img else [blk("M")]); name = "vF-img" if img else "vF"
            def ev(a, c, B=B, img=img):
                m = VF(a, c, img).fit([b["train"] for b in B], y["train"], A[:, None]); return score("accuracy", y["val"], m.predict_proba([b["val"] for b in B]))
            a, c, sc = grid(ev); m = VF(a, c, img).fit([b["train"] for b in B], y["train"], A[:, None])
            P[name] = {s: m.predict_proba([b[s] for b in B]) for s in ("test", "clean")}; ch[name] = {"alpha": a, "C": c, "flags_used": "disc" if m.used else "", "val_acc": max(sc.values())}
        return P, ch
    s1b.run(extra=extra, methods=("vF", "vF-img", "v19", "v23", "v8L"), tag="step2_loc_vf")


if __name__ == "__main__":
    {"select": select, "freeze": freeze, "loc": loc, "leacecheck": leacecheck}[sys.argv[1]]()

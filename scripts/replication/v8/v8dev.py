"""v8 development (docs/PREREGISTRATION_V8.md, A72): BCN20000, the five lesion-disjoint re-splits of P1 (lesion_split.py: rs0-rs4),
TRAINING AND VALIDATION FOLDS ONLY - the test folds' rows are never scored, compared or read for any choice.
Every configuration is fitted on each re-split's training fold, C (or the MLP's stopping epoch) is chosen on that validation fold,
and its selection score is the mean validation weighted F1 over rs0-rs4. Every configuration is logged in results/v8/dev_log.csv.

Search (55 configurations, cap 60; fixed before any fit):
  stage A (48): views {V2 masked+ring, V3 +whole, V3w +wide, V4 +whole+wide} x encoders {pd, pd+dl, pd+dino, pd+dl+dino}
                x head {LR unweighted (tau 0), LR + post-hoc logit adjustment tau 0.5, tau 1 (Menon et al. 2021)}, no eraser.
                LR = FastLR (sklearn's multinomial objective), wpow 0 (unweighted), C in armv3.CS, features standardised on train;
                logit adjustment: argmax of log p - tau * log(train class prior), C chosen per tau.
  stage B (3):  MLP head (one hidden layer, width 512, ReLU, dropout 0.2, AdamW lr 1e-3, weight decay 1e-4, batch 256, <= 100 epochs,
                early stopping on validation W-F1 with patience 10, seed 0) on the top-3 (views, encoders) of stage A.
  stage C (4):  within-class LEACE (armv4.leace, eligible flags as v7L) before the head, on the 4 best configurations of A + B.
Selection: the highest mean validation W-F1; every configuration within 0.002 of it is a tie, broken by simplicity in this order:
fewer encoders, linear head (LR before MLP; smaller tau first), fewer views, no eraser."""
import json, sys, time, itertools
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "v7l_p1"))
import common as C
import armv3, armv4, fastlr
FE8 = Path("/workspace/data/v8/feats"); RES = C.ROOT / "results/v8"; RES.mkdir(parents=True, exist_ok=True); LOG = RES / "dev_log.csv"
VIEWSETS = {"V2": ["masked", "ring"], "V3": ["masked", "ring", "whole"], "V3w": ["masked", "ring", "wide"], "V4": ["masked", "ring", "whole", "wide"]}
ENCSETS = {"pd": ["pd"], "pd+dl": ["pd", "dl"], "pd+dino": ["pd", "dino"], "pd+dl+dino": ["pd", "dl", "dino"]}
TAUS = (0.0, 0.5, 1.0); SPLITS = [f"rs{k}" for k in range(5)]


def feat(tag, enc, view):
    if tag == "bcn" and enc == "pd" and view in ("masked", "ring"):
        v7 = np.load(C.FE / "v7.npy", mmap_mode="r"); return v7[:, :2048] if view == "masked" else v7[:, 2048:]
    return np.load(FE8 / f"{tag}_{enc}_{view}.npy", mmap_mode="r")


def assemble(tag, views, encs, idx=None):
    cols = [feat(tag, e, v) for e in encs for v in views]
    return np.concatenate([np.asarray(c[idx] if idx is not None else c, np.float32) for c in cols], 1)


def wf1(y, pr): return float(f1_score(y, pr, average="weighted"))


def lr_fit(Z, y, taus, dev):
    """Z: {'train','val'} standardised. Returns {tau: (best val W-F1, C, clf)}."""
    K = int(y["train"].max()) + 1; prior = np.bincount(y["train"], minlength=K) / len(y["train"]); best = {}
    for Cc in armv3.CS:
        clf = fastlr.FastLR(Cc, wpow=0.0).fit(Z["train"], y["train"]); lp = np.log(np.clip(clf.predict_proba(Z["val"]), 1e-30, None))
        for t in taus:
            s = wf1(y["val"], (lp - t * np.log(prior)).argmax(1))
            if t not in best or s > best[t][0]: best[t] = (s, Cc, clf)
    return best


def mlp_fit(Z, y, seed=0, dev="cuda"):
    torch.manual_seed(seed); np.random.seed(seed)
    K = int(y["train"].max()) + 1; D = Z["train"].shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(D, 512), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(512, K)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.as_tensor(Z["train"], device=dev); yt = torch.as_tensor(y["train"], device=dev); Xv = torch.as_tensor(Z["val"], device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed); best = (-1, 0, None); bad = 0
    for ep in range(100):
        net.train()
        for b in torch.randperm(len(yt), generator=g).split(256):
            opt.zero_grad(); torch.nn.functional.cross_entropy(net(Xt[b.to(dev)]), yt[b.to(dev)]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): s = wf1(y["val"], net(Xv).argmax(1).cpu().numpy())
        if s > best[0]: best = (s, ep + 1, {k: v.clone() for k, v in net.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= 10: break
    net.load_state_dict(best[2]); net.eval(); return best[0], best[1], net


def leace(Xtr, y, A, shrink=0.1, dev="cuda"):
    """armv4.leace (within-class LEACE, shrinkage 0.1), the same map computed without any d x d matrix (engineering only). With Xr the
    within-class-centred training features (n x d), Xr = P diag(sqrt(e)) Q' (from the n x n Gram matrix), the shrunk covariance is
    S = Q diag(lam) Q' + c (I - QQ'), lam = (1 - shrink) e / n + c, c = shrink tr(S0) / d, so S^p = c^p I + Q diag(lam^p - c^p) Q'.
    Wh = S^-1/2, Wi = S^1/2, U = left singular vectors of Wh Xr'Ar / n, and Pm = Wh U U' Wi is applied as (Wh U)(U' Wi).
    Falls back to the CPU if the GPU is full."""
    cpu = lambda v: v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
    Xtr, y, A = cpu(Xtr), cpu(y), cpu(A)
    try:
        X = torch.as_tensor(Xtr, dtype=torch.float64, device=dev); Am = torch.as_tensor(A, dtype=torch.float64, device=dev)
        yy = torch.as_tensor(y, device=dev); Xr = X.clone(); Ar = Am.clone()
        for k in torch.unique(yy):
            m = yy == k; Xr[m] -= X[m].mean(0); Ar[m] -= Am[m].mean(0)
        mu = X.mean(0); n, d = Xr.shape; del X
        G = Xr @ Xr.T; c = shrink * torch.trace(G) / n / d
        e, P = torch.linalg.eigh(G); del G
        keep = e > 1e-9 * e.max(); e, P = e[keep], P[:, keep]
        Q = Xr.T @ (P * e.rsqrt()[None, :]); del P
        lam = (1 - shrink) * e / n + c
        M = Xr.T @ Ar / n; del Xr
        def Sp(B, p): return Q @ ((lam ** p - c ** p)[:, None] * (Q.T @ B)) + c ** p * B
        U, s, _ = torch.linalg.svd(Sp(M, -0.5), full_matrices=False); U = U[:, s > 1e-10 * s.max().clamp(min=1e-30)]
        Lf = Sp(U, -0.5); Rf = Sp(U, 0.5).T; del Q
    except torch.OutOfMemoryError:
        if dev == "cpu": raise
        torch.cuda.empty_cache(); print("leace: GPU full -> CPU", flush=True); return leace(Xtr, y, A, shrink, "cpu")
    def f(Z):
        Zt = torch.as_tensor(cpu(Z), dtype=torch.float64, device=dev); return (Zt - ((Zt - mu) @ Lf) @ Rf).float().cpu().numpy()
    return f


def prep(X, y, A, tr, va, eraser):
    Z = {"train": X[tr], "val": X[va]}
    used = C.eligible(A[tr], y["train"]) if eraser == "leace" else []
    if used:
        f = leace(Z["train"], y["train"], A[tr][:, used]); Z = {s: f(v) for s, v in Z.items()}
    mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6
    return {s: ((v - mu) / sd).astype(np.float32) for s, v in Z.items()}, used


def evaluate(cfgs, df, fold_of, A, stage):
    """cfgs: list of dicts (views, encs, head in {'lr','mlp'}, taus (lr), eraser). Appends one dev_log row per configuration."""
    Y = df.label.to_numpy(); done = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["config"])
    for cfg in cfgs:
        names = [cid(cfg, t) for t in (cfg["taus"] if cfg["head"] == "lr" else [None])]
        if all(n in set(done.config) for n in names): print("done", names, flush=True); continue
        X = assemble("bcn", VIEWSETS[cfg["views"]], ENCSETS[cfg["encs"]]); t0 = time.time()
        per = {n: {"wf1": [], "choice": []} for n in names}; used_all = []
        for sp in SPLITS:
            ix = C.split_idx(df, fold_of, sp); tr, va = ix["train"], ix["val"]   # ix['test'] is never used here
            y = {"train": Y[tr], "val": Y[va]}
            Z, used = prep(X, y, A, tr, va, cfg["eraser"]); used_all.append(used)
            if cfg["head"] == "lr":
                b = lr_fit(Z, y, cfg["taus"], "cuda")
                for t, n in zip(cfg["taus"], names): per[n]["wf1"].append(b[t][0]); per[n]["choice"].append(f"C={b[t][1]}")
            else:
                s, ep, _ = mlp_fit(Z, y); per[names[0]]["wf1"].append(s); per[names[0]]["choice"].append(f"epochs={ep}")
            print(stage, names[0], sp, [round(per[n]["wf1"][-1], 4) for n in names], f"{time.time() - t0:.0f}s", flush=True)
        rows = []
        for t, n in zip(cfg["taus"] if cfg["head"] == "lr" else [None], names):
            rows.append({"config": n, "stage": stage, "views": cfg["views"], "encoders": cfg["encs"], "head": cfg["head"],
                         "tau": t if t is not None else "", "eraser": cfg["eraser"], "dims": X.shape[1],
                         **{f"val_wf1_{sp}": round(v, 6) for sp, v in zip(SPLITS, per[n]["wf1"])},
                         "mean_val_wf1": round(float(np.mean(per[n]["wf1"])), 6), "choices": ";".join(per[n]["choice"]),
                         "flags_used": ";".join(",".join(map(str, u)) for u in used_all), "seconds": round(time.time() - t0),
                         "logged_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
        pd.DataFrame(rows).to_csv(LOG, mode="a", header=not LOG.exists(), index=False); done = pd.read_csv(LOG)


def cid(cfg, tau=None):
    h = f"lr_tau{tau:g}" if cfg["head"] == "lr" else "mlp"
    return f"{cfg['views']}|{cfg['encs']}|{h}|{cfg['eraser']}"


def simplicity(r):
    return (len(r.encoders.split("+")), 0 if r["head"] == "lr" else 1, float(r.tau) if r["head"] == "lr" else 9,
            len(VIEWSETS[r.views]), 0 if r.eraser == "none" else 1)


def main(stage):
    df = C.load_df(); fold_of = C.fold_ids(df); A, _ = C.flags(df)
    if stage == "A":
        evaluate([{"views": v, "encs": e, "head": "lr", "taus": TAUS, "eraser": "none"} for e in ENCSETS for v in VIEWSETS], df, fold_of, A, "A")
    elif stage == "B":
        d = pd.read_csv(LOG); a = d[d.stage == "A"].groupby(["views", "encoders"]).mean_val_wf1.max().sort_values(ascending=False)
        evaluate([{"views": v, "encs": e, "head": "mlp", "eraser": "none"} for v, e in a.index[:3]], df, fold_of, A, "B")
    elif stage == "C":
        d = pd.read_csv(LOG); d = d[d.stage.isin(["A", "B"])].sort_values("mean_val_wf1", ascending=False).head(4)
        cf = [{"views": r.views, "encs": r.encoders, "head": r["head"], "taus": [float(r.tau)] if r["head"] == "lr" else None, "eraser": "leace"}
              for _, r in d.iterrows()]
        evaluate(cf, df, fold_of, A, "C")
    elif stage == "select":
        d = pd.read_csv(LOG); assert len(d) <= 60, len(d)
        top = d.mean_val_wf1.max(); tie = d[d.mean_val_wf1 >= top - 0.002].copy()
        pick = min(tie.itertuples(index=False), key=lambda r: simplicity(pd.Series(r._asdict())))
        print("SELECTED", pick, "| ties:", list(tie.config), flush=True)
        json.dump({"selected": pd.Series(pick._asdict()).to_dict(), "top_mean_val_wf1": top, "ties_within_0.002": list(tie.config),
                   "n_configurations": len(d)}, open(RES / "selection.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    for s in sys.argv[1:]: main(s)

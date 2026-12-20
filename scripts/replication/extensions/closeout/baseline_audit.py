"""A73 closeout task 2: published-baseline compatibility audit (CBDebug, P16).  Evaluation of saved predictions only; no fit.

Separates the published CBDebug AUROC (0.580 +/- 0.116), the qualified reproduction (0.498 +/- 0.110, 618-image tests, 3 seeds) and the
thesis location test (P16 location.py: the same disc renders and presence vectors as the am. 17 / X-series CBDebug environment).
The X-series rows (565-570 per split) are a subset of P16's 618 test images; an INTERSECTION-ONLY paired comparison is reported
separately and does not replace the original benchmark.  Bootstrap: 10,000 shared image draws per split (groups = image ids), seed
20261215; baseline AUROC = mean over its 3 seeds within each split; equal split weights; reversed = worst of inside / outside per draw.

    python baseline_audit.py   -> results/extensions/closeout/baseline_audit.csv, baseline_audit.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[4]; OUT = ROOT / "results/extensions/closeout"; CB = ROOT / "results/replication/cbdebug"
X2P = Path("/workspace/data/extensions/x2"); X2F = Path("/workspace/data/extensions/x2_final"); X3P = Path("/workspace/data/extensions/x3")
D = 10000; SEED = 20261215


def load(root, name):
    idx = json.load(open(root / f"preds_{name}.json")); n = idx["n_folds"]
    with np.load(root / f"preds_{name}.npz", allow_pickle=False) as z:
        return [(z[f"f{j}|y"], z[f"f{j}|g"].astype(str)) for j in range(n)], {tuple(k): [z[f"k{q}|f{j}"] for j in range(n)] for q, k in enumerate(idx["keys"])}, {v: [z[f"iv|{v}|f{j}"] for j in range(n)] for v in idx.get("iv", [])}


def wauc(s, y, W):
    """Weighted AUROC for every row of W (draws x n), ties counted 1/2."""
    u, inv = np.unique(s, return_inverse=True); G = np.zeros((len(s), len(u))); G[np.arange(len(s)), inv] = 1.0
    pos, neg = (y == 1).astype(float), (y == 0).astype(float)
    Pg = (W * pos) @ G; Ng = (W * neg) @ G; below = np.cumsum(Ng, axis=1) - Ng
    return (Pg * (below + 0.5 * Ng)).sum(1) / ((W * pos).sum(1) * (W * neg).sum(1))


def main():
    folds, P, IV = load(X2P, "disc_cbd"); arms = {}
    for k, v in P.items(): arms[k] = v
    for root, name in ((X2F, "X2-C_disc_cbd"), (X2F, "X2-D_disc_cbd"), (X3P, "disc_cbd")):
        if (root / f"preds_{name}.json").exists():
            f2, P2, IV2 = load(root, name); assert all((f2[j][1] == folds[j][1]).all() and (f2[j][0] == folds[j][0]).all() for j in range(5)), name
            arms.update({k: v for k, v in P2.items() if k[0] not in ("C2", "T2", "T4", "presence") or root != X3P})
    cb = pd.read_csv(CB / "cbdebug_scores.csv.gz"); loc = pd.read_csv(CB / "location/cbdebug_location_scores.csv.gz")
    pres = pd.read_pickle(Path("/workspace/data/p16_cbdebug/location/presence.pkl")) if Path("/workspace/data/p16_cbdebug/location/presence.pkl").exists() else None
    checks, base, keep = [], {}, []
    for j in range(5):                                                               # intersection of X rows, P16 own test and P16 location test (all seeds / variants)
        g = folds[j][1]; m = np.ones(len(g), bool)
        for sd in (1, 2, 3):
            m &= np.isin(g, cb[(cb.split == j + 1) & (cb.seed == sd) & (cb.method == "CBDebug")].image.str.replace(".png", "", regex=False).to_numpy())
            for v in ("inside", "outside"): m &= np.isin(g, loc[(loc.split == j + 1) & (loc.seed == sd) & (loc.method == "CBDebug") & (loc.variant == v) & (loc.test == "test")].image.astype(str).to_numpy())
        keep.append(m); checks.append({"split": j + 1, "test": "intersection", "n_x": len(g), "n_intersection": int(m.sum()), "n_x_not_in_p16_location": int((~m).sum())})
    folds = [(folds[j][0][keep[j]], folds[j][1][keep[j]]) for j in range(5)]; IV = {v: [IV[v][j][keep[j]] for j in range(5)] for v in IV}
    arms = {k: [a[keep[j]] for j, a in enumerate(v)] for k, v in arms.items()}
    for j in range(5):
        y, g = folds[j]
        for m in ("CBDebug", "Original", "Reweight"):
            for sd in (1, 2, 3):
                t = cb[(cb.split == j + 1) & (cb.seed == sd) & (cb.method == m)]; ids = t.image.str.replace(".png", "", regex=False).to_numpy(); s = pd.Series(t.score.to_numpy(), index=ids)
                lab = pd.Series(t.label.to_numpy(), index=ids)
                ok = bool(set(g) <= set(ids) and (lab.loc[g].to_numpy() == y).all()); checks.append({"split": j + 1, "seed": sd, "method": m, "test": "P16 own test (clean)", "n_p16": len(ids), "n_x": len(g), "x_subset_of_p16": ok})
                base[(m, "clean", sd, j)] = s.loc[g].to_numpy()
                for v in ("inside", "outside"):
                    q = loc[(loc.split == j + 1) & (loc.seed == sd) & (loc.method == m) & (loc.variant == v) & (loc.test == "test")]; qs = pd.Series(q.score.to_numpy(), index=q.image.astype(str).to_numpy())
                    ql = pd.Series(q.label.to_numpy(), index=q.image.astype(str).to_numpy()); ok2 = bool(set(g) <= set(qs.index) and (ql.loc[g].to_numpy() == y).all())
                    pv = None
                    if pres is not None:
                        ii, yy, pp = pres[(j + 1, "test")]; pv = bool((pd.Series(np.asarray(pp, bool), index=[str(x) for x in ii]).loc[g].to_numpy() == IV[v][j]).all())
                    checks.append({"split": j + 1, "seed": sd, "method": m, "test": f"P16 location test, disc {v}", "n_p16": len(qs), "n_x": len(g), "x_subset_of_p16": ok2, "presence_equal_x": pv})
                    base[(m, v, sd, j)] = qs.loc[g].to_numpy()
    C = pd.DataFrame(checks)
    rng = np.random.default_rng(SEED); Wd = [rng.multinomial(len(folds[j][0]), np.full(len(folds[j][0]), 1 / len(folds[j][0])), size=D).astype(float) for j in range(5)]
    def series(name):
        """(point, draws) for clean and worst reversed; name = P16 method (3-seed mean) or an X-series arm."""
        out = {}
        for test in ("clean", "reversed"):
            pts, drs = [], []
            for pos in (("clean",) if test == "clean" else ("inside", "outside")):
                pj, dj = [], []
                for j in range(5):
                    y = folds[j][0]; one = np.ones((1, len(y)))
                    if name in ("CBDebug", "Original", "Reweight"): ss = [base[(name, pos, sd, j)] for sd in (1, 2, 3)]
                    else: ss = [arms[(name, "inside" if pos == "clean" else pos, "clean" if pos == "clean" else "reversed")][j]]
                    pj.append(np.mean([wauc(s, y, one)[0] for s in ss])); dj.append(np.mean([wauc(s, y, Wd[j]) for s in ss], axis=0))
                pts.append(np.mean(pj)); drs.append(np.mean(dj, axis=0))
            out[test] = (float(min(pts)), np.min(drs, axis=0))
        return out
    names = ["CBDebug", "Original", "Reweight"] + [a for a in ("C2", "presence", "X2", "T2", "T4", "X2-C", "X2-D", "T4-prior", "balanced", "X3") if (a, "inside", "clean") in arms]
    S = {n: series(n) for n in names}; rows = []
    for n in names:
        for t in ("clean", "reversed"):
            p, d = S[n][t]; rows.append({"kind": "intersection-only AUROC", "method": n, "test": t, "auroc": p, "lo95": float(np.quantile(d, .025)), "hi95": float(np.quantile(d, .975))})
            if n != "CBDebug":
                dd = d - S["CBDebug"][t][1]; rows.append({"kind": "intersection-only paired difference vs reproduced CBDebug", "method": n, "test": t, "delta": p - S["CBDebug"][t][0],
                                                          "lo95": float(np.quantile(dd, .025)), "hi95": float(np.quantile(dd, .975)), "n_usable": int(np.isfinite(dd).sum())})
    OUT.mkdir(parents=True, exist_ok=True); R = pd.DataFrame(rows); R.to_csv(OUT / "baseline_audit.csv", index=False); C.to_csv(OUT / "baseline_audit_checks.csv", index=False)
    summ = pd.read_csv(CB / "cbdebug_summary.csv").set_index("method")
    meta = {"published_cbdebug_auroc": "0.580 +/- 0.116 (paper; not on these rows; not subtracted)", "reproduced_cbdebug_auroc_own_test": f"{summ.loc['CBDebug', 'mean']:.4f} +/- {summ.loc['CBDebug', 'std']:.4f} (618 per split, 5 splits x 3 seeds)",
            "feedback_list": "the ISIC LLM feedback list is unpublished; replaced by a fixed rule from the paper's prompt, decided before any run (results/replication/cbdebug/feedback_flags.json)",
            "rows": "X-series CBDebug test rows (565-570 per split) are a strict subset of P16's 618 own-test images (labels equal); a few are absent from P16's location test (580-585 feasible images); the paired comparison uses the per-split intersection of all three (n in baseline_audit_checks.csv)",
            "location": "P16 location.py: same disc renders (disc_images.npz) and presence vectors (presence.pkl, train_corr / test reversed) as the am. 17 CBDebug environment",
            "training_information": {"CBDebug (P16)": "frozen BioMedCLIP, 53 DISC texture + 8 ISIC concepts, PCBM elastic net, permutation weighting + concept Mixup; concept feedback; P16 train split rule",
                                     "X-series": "frozen PanDerm-L W blocks; artifact flags (presence, natural flags for T2 / T4 / X2-C / X2-D / X3) at training; P1B / A8 CBDebug training rows"},
            "checks_all_pass": bool(C.x_subset_of_p16.dropna().astype(bool).all() and (C.presence_equal_x.dropna().astype(bool).all() if "presence_equal_x" in C else True)), "draws": D, "seed": SEED}
    json.dump(meta, open(OUT / "baseline_audit.json", "w"), indent=1); print(json.dumps(meta, indent=1)); print(R.round(4).to_string())


if __name__ == "__main__":
    main()

"""A73 am. 17 extension figures (agent prompt §10, item 4), drawn from the aggregate result CSVs only (no data access, no fit):

  location_<study>_<dataset>.png  inside / outside reversed AUROC with 95 % intervals and the clean AUROC of every arm; paired contrasts
                                  with ordinary 95 % and (primary rows) Bonferroni-adjusted intervals
  b2_accuracy_vs_bacc.png         PAD accuracy versus balanced accuracy, rules B0-B3 for every comparator (pooled over the patient folds)
  b2_confusion_<method>.png       before (B0) / after (B2) confusion matrices, row-normalised, with counts
  b2_per_class.png                per-class recall and precision, B0 vs B2
  a8_aug_vs_consistency.png       A8 augmentation only (T1, T2) versus augmentation + consistency (T3, T4): worse-position reversed AUROC
                                  and the primary contrasts with ordinary and adjusted intervals
Every figure is marked "*" (extension rows).  A missing input gives a figure that says "not scored yet" rather than no figure.
    python scripts/replication/extensions/a7_a8_pad/figures.py [results_dir]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RESX = HERE.parents[3] / "results/extensions/a7_a8_pad"
POS = ("inside", "outside")
CLASSES = ("NEV", "BCC", "ACK", "SEK", "SCC", "MEL")         # order of b2_results' support_* columns and of its confusion matrices
COL = {"inside": "#1f77b4", "outside": "#d62728", "clean": "#7f7f7f", "B0": "#7f7f7f", "B1": "#2ca02c", "B2": "#1f77b4", "B3": "#ff7f0e"}


def _plt():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; return plt


def _placeholder(path, title, why):
    plt = _plt(); fig, ax = plt.subplots(figsize=(6, 1.6)); ax.axis("off"); ax.text(0.5, 0.5, f"{title}\n{why}", ha="center", va="center", fontsize=10)
    fig.savefig(path, dpi=110); plt.close(fig); return path


def _err(ax, x, y, lo, hi, **kw):
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi)); ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=kw.pop("fmt", "o"), capsize=2, ms=4, **kw)


def location(resx, study):
    """One figure per dataset of <study>_results.csv (A7 / A8 location studies)."""
    resx = Path(resx); f = resx / f"{study}_results.csv"; out = []
    if not f.exists(): return [_placeholder(resx / "plots" / f"location_{study}.png", f"{study} (*)", "not scored yet")]
    r = pd.read_csv(f); plt = _plt()
    if "kind" not in r or not (r.kind == "arm").any(): return [_placeholder(resx / "plots" / f"location_{study}.png", f"{study} (*)", "no scored arm rows (see the status rows)")]
    for ds, g in r.groupby("dataset"):
        a = g[g.kind == "arm"]; c = g[g.kind.isin(["contrast", "worse-position contrast"]) & (g.test.fillna("reversed") == "reversed")]
        arms = list(dict.fromkeys(a.arm)); xs = np.arange(len(arms))
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
        for j, v in enumerate(POS):
            for t, mk, off in (("reversed", "o", -0.3 + 0.3 * j), ("clean", "s", -0.15 + 0.3 * j)):
                h = a[(a.position == v) & (a.test == t)].set_index("arm").reindex(arms)
                if h.auroc.notna().any():
                    _err(ax, xs + off, h.auroc, h.auroc_lo95, h.auroc_hi95, fmt=mk, color=COL[v], alpha=1.0 if t == "reversed" else 0.45,
                         mfc=COL[v] if t == "reversed" else "white", label=f"{t} ({'disc ' + v if t == 'reversed' else v + ' split'})")
        ax.axhline(0.5, color="k", lw=0.5, ls=":"); ax.set_xticks(xs, arms, rotation=35, fontsize=8); ax.set_ylabel("AUROC (95 % interval)")
        ax.set_title(f"{study} {ds}: reversed (filled) and clean (open) AUROC (*)", fontsize=9); ax.legend(frameon=False, fontsize=7, ncol=2)
        if len(c):
            c = c.copy()
            for q, alt in (("lo95", "lo"), ("hi95", "hi")):
                if q not in c: c[q] = c[alt] if alt in c else np.nan
            for q in ("lo", "hi", "k", "primary"):
                if q not in c: c[q] = np.nan
            c["lab"] = c.arm + " | " + c.position.fillna("worse position").astype(str); c = c.iloc[::-1]; ys = np.arange(len(c))
            prim = c.primary.astype(str).str.lower().eq("true").to_numpy()
            lo95, hi95, d = c.lo95.to_numpy(float), c.hi95.to_numpy(float), c["diff"].to_numpy(float)
            bx.errorbar(d, ys, xerr=[d - lo95, hi95 - d], fmt="o", color="k", ms=4, capsize=2, label="ordinary 95 %")
            if prim.any():
                lo, hi = c.lo.to_numpy(float)[prim], c.hi.to_numpy(float)[prim]
                bx.errorbar(d[prim], ys[prim] + 0.25, xerr=[d[prim] - lo, hi - d[prim]], fmt="D", color="#9467bd", ms=4, capsize=2, label=f"primary, Bonferroni-adjusted (k = {int(c.k[prim].dropna().iloc[0]) if c.k[prim].notna().any() else '?'})")
            bx.axvline(0, color="k", lw=0.5); bx.set_yticks(ys, c.lab, fontsize=7); bx.set_xlabel("paired difference in reversed AUROC")
            bx.set_title("paired contrasts (reversed test) (*)", fontsize=9); bx.legend(frameon=False, fontsize=7, loc="lower right")
        else: bx.axis("off"); bx.text(0.5, 0.5, "no contrasts", ha="center")
        fig.tight_layout(); p = resx / "plots" / f"location_{study}_{ds}.png"; fig.savefig(p, dpi=120); plt.close(fig); out.append(p)
    return out


def _b2(resx):
    f = Path(resx) / "b2_results.csv"
    if not f.exists(): return None
    b = pd.read_csv(f); return b[b.fold.astype(str) == "pooled"]


def b2_acc_bacc(resx):
    resx = Path(resx); p = resx / "plots" / "b2_accuracy_vs_bacc.png"; b = _b2(resx)
    if b is None: return [_placeholder(p, "PAD B2 (*)", "not scored yet")]
    plt = _plt(); subsets = list(dict.fromkeys(b.subset)); fig, axs = plt.subplots(1, len(subsets), figsize=(5.2 * len(subsets), 4), squeeze=False)
    for ax, s in zip(axs[0], subsets):
        g = b[b.subset == s]
        MK = ("o", "s", "^", "D", "v", "P")
        for q, (m, gm) in enumerate(g.groupby("method", sort=False)):
            gm = gm.set_index("rule")
            for rule, rr in gm.iterrows(): ax.scatter(rr.accuracy, rr.bacc, color=COL.get(rule, "k"), marker=MK[q % len(MK)], s=34, zorder=2, edgecolor="k" if rule == "B2" else "none")
            ax.scatter([], [], color="w", edgecolor="k", marker=MK[q % len(MK)], s=34, label=m)
        for rule in ("B0", "B1", "B2", "B3"): ax.scatter([], [], color=COL[rule], s=34, label=rule + (" (registered rule)" if rule == "B2" else ""))
        ax.set_xlabel("accuracy (pooled over patient folds)"); ax.set_ylabel("balanced accuracy"); ax.set_title(f"PAD {s} (*)", fontsize=9); ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); return [p]


def _confusion(row):
    M = np.array(json.loads(str(row.confusion))); sup = [row[f"support_{c}"] for c in CLASSES]
    assert M.shape == (6, 6) and list(M.sum(1)) == [int(s) for s in sup], "confusion rows do not match the class supports"
    return M


def b2_confusion(resx, subset=None, before="B0", after="B2"):
    resx = Path(resx); b = _b2(resx)
    if b is None: return [_placeholder(resx / "plots" / "b2_confusion.png", "PAD B2 confusion (*)", "not scored yet")]
    subset = subset or b.subset.iloc[0]; g = b[b.subset == subset]; plt = _plt(); out = []
    for m, gm in g.groupby("method", sort=False):
        gm = gm.set_index("rule"); fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
        Ms = {r: _confusion(gm.loc[r]) for r in (before, after)}
        for ax, r in zip(axs[:2], (before, after)):
            M = Ms[r]; N = M / M.sum(1, keepdims=True); ax.imshow(N, vmin=0, vmax=1, cmap="Blues")
            for i in range(6):
                for j in range(6): ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=7, color="white" if N[i, j] > 0.5 else "black")
            ax.set_xticks(range(6), CLASSES, fontsize=7); ax.set_yticks(range(6), CLASSES, fontsize=7); ax.set_xlabel("predicted"); ax.set_ylabel("true")
            ax.set_title(f"{m}: {r} (acc {gm.loc[r, 'accuracy']:.3f}, BACC {gm.loc[r, 'bacc']:.3f}) (*)", fontsize=8)
        Dm = Ms[after] - Ms[before]; lim = max(1, np.abs(Dm).max()); axs[2].imshow(Dm, vmin=-lim, vmax=lim, cmap="RdBu")
        for i in range(6):
            for j in range(6): axs[2].text(j, i, f"{Dm[i, j]:+d}", ha="center", va="center", fontsize=7)
        axs[2].set_xticks(range(6), CLASSES, fontsize=7); axs[2].set_yticks(range(6), CLASSES, fontsize=7); axs[2].set_title(f"{after} - {before} (counts) (*)", fontsize=8)
        fig.suptitle(f"PAD {subset}, pooled over the patient folds", fontsize=9); fig.tight_layout()
        p = resx / "plots" / f"b2_confusion_{m.replace(' ', '_').replace('/', '_')}.png"; fig.savefig(p, dpi=120); plt.close(fig); out.append(p)
    return out


def b2_per_class(resx, subset=None, rules=("B0", "B2")):
    resx = Path(resx); p = resx / "plots" / "b2_per_class.png"; b = _b2(resx)
    if b is None: return [_placeholder(p, "PAD B2 per class (*)", "not scored yet")]
    subset = subset or b.subset.iloc[0]; g = b[b.subset == subset]; methods = list(dict.fromkeys(g.method)); plt = _plt()
    fig, axs = plt.subplots(2, len(methods), figsize=(3.6 * len(methods), 5.4), squeeze=False, sharey=True); xs = np.arange(6)
    for j, m in enumerate(methods):
        gm = g[g.method == m].set_index("rule")
        for i, met in enumerate(("recall", "precision")):
            ax = axs[i, j]
            for k, r in enumerate(rules): ax.bar(xs + (k - 0.5) * 0.38, [gm.loc[r, f"{met}_{c}"] for c in CLASSES], 0.38, color=COL[r], label=r)
            ax.set_xticks(xs, CLASSES, fontsize=7); ax.set_ylim(0, 1); ax.set_title(f"{m}: {met} (*)", fontsize=8)
            if j == 0: ax.set_ylabel(met)
    axs[0, 0].legend(frameon=False, fontsize=7); fig.suptitle(f"PAD {subset}: per-class recall / precision, {' vs '.join(rules)} (pooled)", fontsize=9); fig.tight_layout()
    fig.savefig(p, dpi=120); plt.close(fig); return [p]


def a8_aug_vs_consistency(resx, study="a8"):
    resx = Path(resx); p = resx / "plots" / f"{study}_aug_vs_consistency.png"; f = resx / f"{study}_results.csv"
    if not f.exists(): return [_placeholder(p, f"{study}: augmentation vs consistency (*)", "not scored yet")]
    r = pd.read_csv(f)
    if "kind" not in r: return [_placeholder(p, f"{study}: augmentation vs consistency (*)", "no scored arm rows (see the status rows)")]
    w = r[r.kind == "worse position (reversed)"]; c = r[r.kind == "worse-position contrast"]
    if not len(w): return [_placeholder(p, f"{study}: augmentation vs consistency (*)", "no worse-position rows")]
    plt = _plt(); ds_ = list(dict.fromkeys(w.dataset)); fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    pairs = (("T1", "T3", "W only: augmentation -> + consistency"), ("T2", "T4", "erased W: augmentation -> + consistency"))
    ax = axs[0]
    for i, ds in enumerate(ds_):
        g = w[w.dataset == ds].set_index("arm")
        for j, (a, b, lab) in enumerate(pairs):
            x = i * 3 + j
            for k, arm in enumerate((a, b)):
                if arm in g.index:
                    q = g.loc[arm]; _err(ax, [x + (k - 0.5) * 0.35], [q.auroc], [q.lo95], [q.hi95], color=("#ff7f0e" if k == 0 else "#1f77b4"), fmt="o" if k == 0 else "D")
            if a in g.index and b in g.index: ax.plot([x - 0.175, x + 0.175], [g.loc[a, "auroc"], g.loc[b, "auroc"]], color="#bbbbbb", lw=0.8)
    ax.set_xticks([i * 3 + j for i in range(len(ds_)) for j in range(2)], [f"{ds}\n{a} -> {b}" for ds in ds_ for a, b, _ in pairs], fontsize=7)
    ax.scatter([], [], color="#ff7f0e", label="augmentation only (T1 / T2)"); ax.scatter([], [], color="#1f77b4", marker="D", label="+ consistency (T3 / T4)")
    ax.set_ylabel("worse-position reversed AUROC (95 %)"); ax.legend(frameon=False, fontsize=7); ax.set_title(f"{study}: augmentation vs consistency (*)", fontsize=9)
    bx = axs[1]
    if len(c):
        c = c.iloc[::-1].copy(); ys = np.arange(len(c)); d = c["diff"].to_numpy(float)
        for q in ("lo95", "hi95", "lo", "hi", "primary"):
            if q not in c: c[q] = np.nan
        bx.errorbar(d, ys, xerr=[d - c.lo95.to_numpy(float), c.hi95.to_numpy(float) - d], fmt="o", color="k", ms=4, capsize=2, label="ordinary 95 %")
        prim = c.primary.astype(str).str.lower().eq("true").to_numpy()
        if prim.any(): bx.errorbar(d[prim], ys[prim] + 0.25, xerr=[d[prim] - c.lo.to_numpy(float)[prim], c.hi.to_numpy(float)[prim] - d[prim]], fmt="D", color="#9467bd", ms=4, capsize=2, label="primary, Bonferroni-adjusted")
        bx.axvline(0, color="k", lw=0.5); bx.set_yticks(ys, (c.dataset + " | " + c.arm).tolist(), fontsize=7); bx.set_xlabel("difference in worse-position reversed AUROC")
        bx.legend(frameon=False, fontsize=7); bx.set_title("worse-position contrasts (*)", fontsize=9)
    else: bx.axis("off")
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); return [p]


def build_all(resx=None):
    """Every §10 figure from the aggregate CSVs in resx (default: the extension results folder).  Returns the written paths."""
    resx = Path(resx or RESX); (resx / "plots").mkdir(parents=True, exist_ok=True); out = []
    for st in ("a7", "a8", "a7_p3", "a8_p3"):
        if (resx / f"{st}_results.csv").exists() or st in ("a7", "a8"): out += location(resx, st)
    out += b2_acc_bacc(resx) + b2_confusion(resx) + b2_per_class(resx)
    for st in ("a8", "a8_p3"):
        if (resx / f"{st}_results.csv").exists() or st == "a8": out += a8_aug_vs_consistency(resx, st)
    return out


if __name__ == "__main__":
    for q in build_all(sys.argv[1] if len(sys.argv) > 1 else None): print(q)

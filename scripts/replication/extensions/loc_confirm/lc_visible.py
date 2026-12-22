"""A74, descriptive analysis added by the author before any test score ("*", no verdict, no effect on H1 or H2).  Not part of the frozen code.
Test images kept: every unmarked one, and the marked ones whose disc bounding box is at least half visible after the encoder's crop at BOTH positions.
Losses, interaction and H2 contrast are recomputed from the saved predictions (no fit, no new prediction).
    python lc_visible.py subset           label-free: private visible_subset.csv + image counts (before the scores)
    python lc_visible.py analyse HIBA     after the scores: private stats_visible_HIBA.json (written once)
    python lc_visible.py verify HIBA      recompute and compare        python lc_visible.py write     results/.../visible_subset.csv + table"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import lc
RESIZE, CROP, MIN_SHARE, VERS = 256, 224, 0.5, ("outside", "inside")


def visible_share(x, y, h, w, d224=lc.D224):
    """Share of the disc's bounding box (top-left x, y on the 224 grid of an h x w image) inside torchvision's Resize(256) + CenterCrop(224)."""
    if w <= h: rw, rh = RESIZE, int(RESIZE * h / w)
    else: rw, rh = int(RESIZE * w / h), RESIZE
    def axis(p, r): o = int(round((r - CROP) / 2.0)); a, b = p * r / 224, (p + d224) * r / 224; return max(0.0, min(b, o + CROP) - max(a, o)) / (b - a)
    return axis(x, rw) * axis(y, rh)


def subset(ds):
    d = pd.read_csv(lc.PRIV / ds / "table.csv", dtype={"group": str, "image": str}); d = d[d.feasible].reset_index(drop=True); hw = [np.load(p, mmap_mode="r").shape[:2] for p in d.clean]
    d["vis_out"] = [visible_share(x, y, *s) for x, y, s in zip(d.ox, d.oy, hw)]; d["vis_in"] = [visible_share(x, y, *s) for x, y, s in zip(d.ix, d.iy, hw)]
    d["marked"] = d.pres_rev.astype(bool); d["keep"] = ~d.marked | ((d.vis_out >= MIN_SHARE) & (d.vis_in >= MIN_SHARE)); return d[["image", "group", "fold", "y", "marked", "vis_out", "vis_in", "keep"]]


def counts(s):
    k = s[s.keep]; f = lambda q: {"images": len(q), "melanoma": int(q.y.sum())}
    return {"all": f(s), "kept": f(k), "kept_groups": int(k.group.nunique()), "marked": f(s[s.marked]), "marked_kept": f(k[k.marked]), "unmarked": f(s[~s.marked]),
            "kept_per_fold": {int(j): {**f(k[k.fold == j]), "marked": int(k.marked[k.fold == j].sum())} for j in range(lc.K_FOLDS)}}


def analysis(boot, P, keep, n=lc.N_BOOT):
    """P: saved predictions; keep: set of image IDs.  Same estimate and bootstrap as the registered analysis, on the kept images only."""
    P = P[P.image.isin(keep) & P.version.isin(VERS)]; pr, folds, ref = {}, None, None
    for (c, v), g in P.groupby(["classifier", "version"], sort=False):
        L = [g[g.fold == k] for k in range(lc.K_FOLDS)]; key = [q[["image", "group", "label"]].astype(str).to_numpy() for q in L]; assert all(len(set(q.image)) == len(q) for q in L)
        if ref is None: ref = key; folds = [(q.label.to_numpy().astype(int), q.group.astype(str).to_numpy()) for q in L]
        assert all(a.shape == b.shape and (a == b).all() for a, b in zip(ref, key)), "rows differ between classifiers"; pr[(c, v)] = [q[["p0", "p1"]].to_numpy(float) for q in L]
    assert sum(len(a) for a in ref) == len(keep) and set(pr) == {(c, v) for c in lc.CLF for v in VERS}; R = lc.analyse(boot, pr, folds, n); rows = []
    add = lambda q, c, v, e, d: rows.append({"label": "*", "quantity": q, "classifier": c, "version": v, "estimate": float(e), **dict(zip(("lo95", "hi95", "n_valid"), lc.interval(d, 95)))})
    for (m, c, v), e in R["point"].items():
        if m == "auroc": add(m, c, v, e, R["draws"][(m, c, v)])
    for q, e in R["contrast"].items(): add({"I": "I = loss(A1-in) - loss(A1-out)", "H2": "loss(A1-in) - loss(T4)"}.get(q, q), "", "outside - inside", e, R["contrast_draws"][q])
    return rows


def compute(ds):
    m = lc.cpu_mods(); m.torch.set_num_threads(6); s = pd.read_csv(lc.PRIV / ds / "visible_subset.csv", dtype={"image": str, "group": str})
    return {"counts": counts(s), "rows": analysis(m.boot, pd.read_csv(lc.PRIV / ds / "predictions.csv.gz", dtype={"image": str, "group": str}), set(s.image[s.keep]))}


def write():
    out, md = [], []
    for ds in lc.DATASETS:
        S = json.load(open(lc.PRIV / f"stats_visible_{ds}.json")); c = S["counts"]; out += [{"dataset": ds, "images": c["kept"]["images"], "melanoma": c["kept"]["melanoma"], "marked_images": c["marked_kept"]["images"], **r} for r in S["rows"]]
        md += [f"**{ds}** — {c['kept']['images']:,} of {c['all']['images']:,} test images, {c['kept']['melanoma']:,} melanomas; marked images kept {c['marked_kept']['images']:,} of {c['marked']['images']:,} ({c['marked_kept']['melanoma']} melanomas).\n", "| Label | Quantity | Estimate [95 % interval] |", "|---|---|---|"]
        md += [f"| * | {r['quantity']}{' ' + r['classifier'] + ', disc ' + r['version'] if r['classifier'] else ''} | {r['estimate']:.3f} [{r['lo95']:.3f}, {r['hi95']:.3f}] |" for r in S["rows"]] + [""]
    pd.DataFrame(out).to_csv(lc.RES / "visible_subset.csv", index=False); (lc.PRIV / "visible_tables.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "subset":
        for ds in lc.DATASETS:
            assert not (lc.PRIV / ds / "predictions.csv.gz").exists(), "predictions exist"; s = subset(ds); s.to_csv(lc.PRIV / ds / "visible_subset.csv", index=False); print(ds, json.dumps(counts(s)), "sha256", lc.sha_file(lc.PRIV / ds / "visible_subset.csv"))
    elif a == "analyse":
        o = lc.PRIV / f"stats_visible_{sys.argv[2]}.json"; assert not o.exists(), f"{o} exists"; o.write_text(json.dumps(compute(sys.argv[2]), indent=1)); print("VISIBLE_DONE", sys.argv[2])
    elif a == "verify": assert json.loads(json.dumps(compute(sys.argv[2]))) == json.load(open(lc.PRIV / f"stats_visible_{sys.argv[2]}.json")), "differs"; print("VISIBLE_IDENTICAL", sys.argv[2])
    else: write()

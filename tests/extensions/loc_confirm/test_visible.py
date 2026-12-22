"""Descriptive visible-disc subset (lc_visible.py), synthetic data only."""
import numpy as np, pandas as pd, pytest
import lc, lc_visible as V


@pytest.mark.parametrize("h,w", [(576, 1024), (480, 640), (1024, 700), (500, 500)])
def test_visible_share_equals_the_real_transform(h, w):
    from PIL import Image; from torchvision import transforms as T
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224)]); full = T.Resize(256, interpolation=T.InterpolationMode.NEAREST); r = np.random.default_rng(h)
    for x, y in list(r.integers(0, 198, (25, 2))) + [(0, 0), (197, 197), (98, 98)]:
        a = np.zeros((h, w), np.uint8); a[int(round(y * h / 224)):int(round((y + 27) * h / 224)), int(round(x * w / 224)):int(round((x + 27) * w / 224))] = 255; im = Image.fromarray(a)
        assert V.visible_share(x, y, h, w) == pytest.approx((np.asarray(tf(im)) > 0).sum() / (np.asarray(full(im)) > 0).sum(), abs=.06)


def preds(n=600, seed=0):
    r = np.random.default_rng(seed); y = (r.random(n) < .4).astype(int); fold = np.arange(n) % 5; mk = r.random(n) < .6; out = []
    for c, drop in (("A1-in", 3.), ("A1-out", .2), ("T4", .5), ("T0", 1.)):
        base = y * 1.5 + r.normal(size=n)
        for v in ("outside", "inside", "clean"): s = base - (drop * mk * (2 * y - 1) if v == "inside" else 0); p = 1 / (1 + np.exp(-s)); out.append(pd.DataFrame({"fold": fold, "classifier": c, "version": v, "image": [f"i{k}" for k in range(n)], "group": [f"g{k // 5}_{k % 5}" for k in range(n)], "label": y, "marked": mk, "p0": 1 - p, "p1": p}))
    return pd.concat(out), y, fold, mk


def test_subset_analysis_uses_only_kept_images_and_equals_the_registered_one_when_all_are_kept():
    from sklearn.metrics import roc_auc_score
    m = lc.cpu_mods(); P, y, fold, mk = preds(); ids = np.array([f"i{k}" for k in range(len(y))]); keep = set(ids[~mk | (np.arange(len(y)) % 3 == 0)]); R = {(r["quantity"], r["classifier"], r["version"]): r for r in V.analysis(m.boot, P, keep, n=300)}
    q = P[P.image.isin(keep) & (P.classifier == "A1-in") & (P.version == "inside")]; assert R[("auroc", "A1-in", "inside")]["estimate"] == pytest.approx(np.mean([roc_auc_score(g.label, g.p1) for _, g in q.groupby("fold")]), abs=1e-9)
    L = lambda c: R[("auroc", c, "outside")]["estimate"] - R[("auroc", c, "inside")]["estimate"]; assert R[("I = loss(A1-in) - loss(A1-out)", "", "outside - inside")]["estimate"] == pytest.approx(L("A1-in") - L("A1-out")) and R[("loss(A1-in) - loss(T4)", "", "outside - inside")]["estimate"] == pytest.approx(L("A1-in") - L("T4"))
    assert all(r["label"] == "*" and "verdict" not in r for r in R.values())
    A = {r["quantity"]: r for r in V.analysis(m.boot, P, set(ids), n=300)}; key = next(k for k in A if k.startswith("I =")); pr = {}
    for (c, v), g in P.groupby(["classifier", "version"], sort=False): pr[(c, v)] = [g[g.fold == k][["p0", "p1"]].to_numpy(float) for k in range(5)]
    z = P[(P.classifier == "T4") & (P.version == "clean")]; full = lc.analyse(m.boot, pr, [(z.label[z.fold == k].to_numpy(), z.group[z.fold == k].to_numpy()) for k in range(5)], 300)
    assert A[key]["estimate"] == full["contrast"]["I"] and (A[key]["lo95"], A[key]["hi95"]) == lc.interval(full["contrast_draws"]["I"], 95)[:2]

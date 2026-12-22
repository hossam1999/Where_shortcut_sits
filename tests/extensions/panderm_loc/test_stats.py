"""Contrast signs, verdict rule, T4's AUROCs equal to the A74 report, and PanDerm's own code in use."""
import json
import numpy as np, pandas as pd, pytest
import pl, lc
from conftest import have


def fake(better, n=400, seed=0):
    """Long table: every classifier has the same weak score, except (classifier, version) in better, which separates the classes."""
    r = np.random.default_rng(seed); y = r.integers(0, 2, n); g = np.array([f"g{i // 2}" for i in range(n)]); k = np.array([i // 2 % 5 for i in range(n)]); weak = r.normal(size=n) + .3 * y; out = []
    for c in pl.ARMS + ("T4",):
        for v in pl.VERS: s = 1 / (1 + np.exp(-(weak + (4 * y if (c, v) in better else 0)))); out.append(pd.DataFrame({"fold": k, "classifier": c, "version": v, "image": [f"i{i}" for i in range(n)], "group": g, "label": y, "p0": 1 - s, "p1": s}))
    return pd.concat(out)


def est(R): return {r["quantity"]: r for r in R["rows"] if r["kind"] != "auroc"}


def test_signs_and_verdicts(m):
    a = est(pl.analysis(m.boot, fake({("T4", "inside")}), n=400)); p = a["T4 - P-in, disc inside"]; assert p["estimate"] > .2 and p["lo975"] > 0 and a["T4 - P-3v, disc inside"]["estimate"] > .2 and a["T4 - P-clean, disc inside"]["estimate"] > .2
    assert a["T4 - P-clean, clean images"]["estimate"] == 0 and a["T4 - P-out, disc outside"]["estimate"] == 0 and a["location loss T4 (outside - inside)"]["estimate"] < -.2
    b = est(pl.analysis(m.boot, fake({("P-in", "outside"), ("P-3v", "inside")}), n=400)); assert b["location loss P-in (outside - inside)"]["estimate"] > .2 and b["P-3v - P-in, disc inside"]["estimate"] > .2 and b["T4 - P-3v, disc inside"]["estimate"] < -.2 and b["T4 - P-in, disc inside"]["estimate"] == 0
    x = np.full(10_000, .1); assert pl.verdict(x)[2] == "T4 higher" and pl.verdict(-x)[2] == "T4 lower" and pl.verdict(np.linspace(-1, 1, 10_000))[2] == "not separated"; x[:101] = np.nan; assert pl.verdict(x)[2] == "no verdict"


def test_registered_contrasts():
    assert pl.PRIMARY[1:] == (("T4", "inside"), ("P-in", "inside")) and lc.LEVEL_FAMILY == 97.5 and lc.SEED == 20261222 and lc.N_BOOT == 10_000 and len(pl.SECONDARY) == 13
    assert sorted(q[0] for q in pl.SUBSET) == sorted(["T4 - P-out, disc outside", "T4 - P-clean, disc outside", "T4 - P-3v, clean images", "T4 - P-3v, disc inside", "T4 - P-3v, disc outside", "P-3v - P-in, disc inside"])


@have
@pytest.mark.parametrize("ds", lc.DATASETS)
def test_t4_aurocs_and_intervals_equal_the_a74_report(ds, m):
    T = pl.t4_rows(ds); P = pd.concat([T] + [T.assign(classifier=a) for a in pl.ARMS]); R = pl.analysis(m.boot, P); A = pd.read_csv(lc.RES / "results.csv"); A = A[(A.dataset == ds) & (A.quantity == "auroc") & (A.classifier == "T4")].set_index("version")
    for r in R["rows"]:
        if r["kind"] == "auroc": a = A.loc[r["version"]]; assert (r["estimate"], r["lo95"], r["hi95"]) == pytest.approx((a.estimate, a.lo95, a.hi95), abs=1e-12)
        else: assert r["estimate"] == 0 or r["quantity"].startswith("location")


def test_probe_is_panderms_own_and_predictions_use_its_code():
    import torch; LP, LR = pl.panderm(); r = np.random.default_rng(0); y = r.integers(0, 2, 200); X = (r.normal(size=(200, 1024)) + .3 * y[:, None]).astype(np.float32); c = LP.train_linear_probe(torch.from_numpy(X), torch.from_numpy(y), None, None, max_iter=1000, verbose=False, seed=0)
    assert c.C == 20.48; w, b = c.logreg.weight.detach().numpy(), c.logreg.bias.detach().numpy(); assert np.array_equal(pl.probs(w, b, X), c.predict_proba(torch.from_numpy(X)).detach().numpy())

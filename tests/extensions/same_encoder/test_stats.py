"""E1 is A75's estimator, E2 is A77's Q1; wording; the saved EPVT scores."""
import numpy as np, pandas as pd, pytest
import se as S, se_run as R
A75, A77, N, C = R.A75, R.A77, S.N, S.C


def data18(seed=0, n=70, pool=160, shift=(0., .8, 1.6)):
    r = np.random.default_rng(seed); lab = (r.random(pool) < .4).astype(int); P, Q, T = [], [], []
    for k in C.SPLITS:
        i = r.choice(pool, n, replace=False); y = lab[i]; im = [f"i{j}" for j in i]; d = lambda s: 1 / (1 + np.exp(-(r.normal(size=n) + s * y))); t = lambda **q: pd.DataFrame({"split": k, "image": im, "label": y, **q})
        for v in (("P", "C") if k == 5 else ("P",)):
            for s in C.SEEDS:
                for ver in A75.CKPT: Q.append(t(variant=v, seed=s, version=ver, logit_difference=r.normal(size=n) + shift[0] * y))
        for a, s in zip(S.ARMS, (shift[1], shift[1] / 2, .1)): P.append(t(arm=a, p1=d(s)).sample(frac=1, random_state=1))       # row order must not matter
        T.append(t(p1=d(shift[2])))
    return pd.concat(P), pd.concat(Q), pd.concat(T)


def test_e1_equals_a75s_analysis_and_has_the_right_sign():
    P, Q, T = data18(); rows = {r["quantity"]: r for r in R.e1(P, Q, T, n=400)}; p = rows["E1: T4 on CPT's encoder - CPT, mean of splits 1-5"]; w = {r["quantity"]: r for r in A75.analyse(Q, P[P.arm == "T4"][["split", "image", "label", "p1"]], True, n=400)["rows"]}; v = w["T4 - CPT, five splits"]
    for c in ("estimate", "lo95", "hi95"): assert p[c] == pytest.approx(v[c], abs=1e-12)
    assert p["estimate"] > 0 and p["lo975"] < p["lo95"] and rows["T4 with PanDerm-L - T4, mean of splits 1-5, ISIC 2018, B21k"]["estimate"] == pytest.approx(w["T4, five splits"]["estimate"] * -1 + rows["T4 with PanDerm-L, mean of splits 1-5, ISIC 2018, B21k"]["estimate"]) and rows["CPT, split 3, ISIC 2018, B21k"]["estimate"] == pytest.approx(w["CPT, split 3"]["estimate"])
    bad = P.copy(); bad["label"] = 1 - bad.label
    with pytest.raises(AssertionError): R.e1(bad, Q, T, n=5)


def data19(seed=0, n=120):
    r = np.random.default_rng(seed); y = (r.random(n) < .35).astype(int); im = [f"i{j}" for j in range(n)]; les = {i: (np.nan if j % 5 == 0 else f"L{j // 2}") for j, i in enumerate(im)}; P = pd.concat([pd.DataFrame({"split": 1, "arm": a, "image": im, "label": y, "p1": 1 / (1 + np.exp(-r.normal(size=n) - s * y))}) for a, s in zip(S.ARMS, (1.2, .6, .2))])
    E = pd.concat([pd.DataFrame({"seed": s, "image": im, "label": y, "score": r.normal(size=n) + .1 * y}) for s in range(5)]); return P, E, P[P.arm == "T4"].assign(p1=lambda d: d.p1 + .5 * d.label), les


def test_e2_equals_a77s_q1_in_both_units_and_the_subset_drops_trained_lesions():
    P, E, T, les = data19(); trained = {"L1", "L2", "L3"}; rows = R.e2(P, E, T, les, trained, n=400); t = P[P.arm == "T4"]; u = dict(zip(t.image, N.groups_of(t.image, les)))
    for un, r in ((u, rows[0]), ({i: i for i in t.image}, rows[1])): a, e, d, *_ = A77.q1(un, t, E, 400, R.SEED_E2); lo, hi, _ = A77.interval(d, 97.5); assert (r["estimate"], r["lo975"], r["hi975"]) == pytest.approx((a - e, lo, hi))
    q = {r["quantity"]: r for r in rows[2:]}; m = q["T4 - EPVT, ISIC 2019, B1k"]; assert (m["estimate"], m["lo95"], m["hi95"]) == pytest.approx((rows[0]["estimate"], rows[0]["lo95"], rows[0]["hi95"])) and q["T4 with PanDerm-L - T4, ISIC 2019, B1k"]["estimate"] > 0
    z = q["T4, ISIC 2019, B1k, lesion not in training"]; assert z["images"] == 120 - sum(les[i] in trained for i in t.image) < 120


def test_wording():
    r = lambda lo, hi, n=10_000: {"lo975": lo, "hi975": hi, "n_valid": n}; assert R.wording("CPT", r(.01, .1)) == "With CPT's own pretrained encoder, T4 still exceeded our reproduction of CPT" and "were not separated" in R.wording("EPVT", r(-.01, .1)) and R.wording("EPVT", r(-.2, -.1)) == "With EPVT's own pretrained encoder, our reproduction of EPVT exceeded T4" and R.wording("CPT", r(.01, .1, 9_899)).startswith("No verdict")


@pytest.mark.skipif(not N.TRAPS.exists(), reason="trap sets not here")
def test_saved_epvt_scores_give_the_committed_value():
    e = N.epvt_scores(); e = e[e.bias == 1.0]; t = S.test_table("n19", 1).assign(p1=lambda d: np.linspace(0, 1, len(d))); u = {i: i for i in t.image}; _, ep, *_ = A77.q1(u, t, e, n=10); assert round(ep, 4) == .6963

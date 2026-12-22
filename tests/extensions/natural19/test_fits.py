"""Rows, arms and the packed classifiers, on small synthetic features."""
import inspect, numpy as np, pandas as pd, pytest
import n19 as N, n19_run as R
lc = N.lc


@pytest.fixture(scope="module")
def m(): q = lc.cpu_mods(); q.torch.set_num_threads(2); return q


def world(seed=0, n=90, nv=40, nt=30, d=48):
    """Features whose first directions carry the label, artifact 0 and the disc."""
    r = np.random.default_rng(seed); N_ = n + nv + nt; ids = np.array([f"ISIC_{i:07d}" for i in range(N_)]); y = (r.random(N_) < .4).astype(int); a = (r.random((N_, 8)) < .4).astype(int); a[:, 0] = np.where(r.random(N_) < .8, y, 1 - y); F = {}
    for v in ("clean",) + lc.POS: X = r.normal(size=(N_, 4, d)); X[:, :, 0] += 2 * y[:, None]; X[:, :, 1] += 6 * a[:, :1]; X[:, :, 2] += 5 * (v != "clean"); F[v] = X.astype(np.float16)
    P = {"train": slice(0, n), "val": slice(n, n + nv), "test": slice(n + nv, N_)}; D = {p: pd.DataFrame({"image": ids[s], "label": y[s]}) for p, s in P.items()}; D["train"][N.ARTS] = a[P["train"]]
    tv = ids[:n + nv]; feas = set(tv) - {tv[3], tv[n + 5]}; z = {v: ((ids if v == "clean" else np.array([i for i in tv if i in feas])), None) for v in F}
    return D, N.Store({v: (k, F[v][[int(i[5:]) for i in k]]) for v, (k, _) in z.items()}), feas


@pytest.fixture(scope="module")
def w(): D, s, f = world(); return D, s, f, N.raw_split(D, s, f, "t")


def test_every_arm_sees_the_same_originals_and_no_test_row(m, w):
    D, s, f, R0 = w; tr = [i for i in D["train"].image if i in f]; va = [i for i in D["val"].image if i in f]; assert R0["ids"][R0["tr"]].tolist() == tr and R0["ids"][R0["va"]].tolist() == va and len(tr) == 89 and len(va) == 39
    S = m.St.a8_sets("n19", raw=[R0])[0]; assert S["n_orig"] == 89 and len(S["trip"][1]) == 3 * 89 and all(len(t[1]) == 0 for t in S["test"].values()) and not set(R0["ids"]) & set(D["test"].image)
    assert np.array_equal(np.concatenate(S["trip"][0], 1)[:89], np.concatenate(R0["clean"](R0["tr"]), 1)); assert (S["trip"][4][:, 0] == np.repeat([0, 1, 1], 89)).all() and (S["trip"][4][:89, 1:] == R0["nat"][:89]).all()


def test_natural_flags_exist_for_training_rows_only(w): R0 = w[3]; assert R0["nat"][:89].any() and not R0["nat"][89:].any(); assert "nat" not in inspect.getsource(R.score)


def test_n_arms_use_clean_rows_only(m, w):
    D, s, f, R0 = w; bad = N.Store({v: (s.F[v][0], s.F[v][1] if v == "clean" else np.full_like(s.F[v][1], np.nan)) for v in s.F}); Q = N.raw_split(D, bad, f, "t")          # any use of a disc feature would raise
    for a in ("N0", "N1"): h, tf, v = N.fit_n(m, R0, a, None)(1.0); h2, _, v2 = N.fit_n(m, Q, a, None)(1.0); assert np.array_equal(h.W, h2.W) and v == v2; assert bool(h.used) == (a == "N1")
    with pytest.raises(AssertionError): Q["disc"](Q["tr"], "inside")


def test_n0_equals_a_direct_pairhead_fit_and_n1_erases(m, w):
    R0 = w[3]; tr = R0["tr"]; B = R0["clean"](tr); y = R0["y"][tr]; h, tf, _ = N.fit_n(m, R0, "N0", None)(3.0); d = m.X.PairHead(3.0).fit(B, y, np.arange(len(y)), -np.ones(len(y), int)); assert np.allclose(h.W, d.W, atol=1e-10)
    h, tf, _ = N.fit_n(m, R0, "N1", None)(3.0); Z = np.concatenate(tf(B), 1); A = R0["nat"][tr][:, h.used]; X = np.concatenate(B, 1); c = lambda q: np.abs(np.mean([np.abs((q[y == k] - q[y == k].mean(0)).T @ (A[y == k] - A[y == k].mean(0))).max() for k in (0, 1)])); assert c(Z) < .5 * c(X)


@pytest.mark.parametrize("arm", ["T1", "T2", "T3", "T4"])
def test_t_arms_through_the_loader_equal_fit8_called_directly(m, w, arm):
    """The same triplets built by hand, straight into stages.fit8."""
    D, s, f, R0 = w; tr = [i for i in D["train"].image if i in f]; va = [i for i in D["val"].image if i in f]; y = D["train"].set_index("image").label.loc[tr].to_numpy(); yv = D["val"].set_index("image").label.loc[va].to_numpy(); n = len(tr); b = [s.w(v, tr) for v in ("clean", "inside", "outside")]
    from wtss.synthetic import presence_vector
    p = presence_vector(va, yv.tolist(), 0, "train_corr"); V = {}
    for v in lc.POS: V[v] = ([np.where(p[:, None], q, c) for q, c in zip(s.w(v, va), s.w("clean", va))], yv)
    S = dict(split="d", trip=([np.concatenate(q) for q in zip(*b)], np.tile(y, 3), np.tile(np.arange(n), 3), np.repeat([0, 1, 2], n), np.c_[np.repeat([0, 1, 1], n), np.tile(D["train"].set_index("image")[N.ARTS].loc[tr].to_numpy(), (3, 1))]), val=V)
    T = m.St.a8_sets("n19", raw=[R0])[0]; a, b2 = m.St.fit8(arm, S, 1.0, .1), m.St.fit8(arm, T, 1.0, .1); assert np.array_equal(a[0].W, b2[0].W) and a[2] == b2[2] and a[0].used == b2[0].used and bool(a[0].used) == (arm in ("T2", "T4"))


def test_selection_returns_the_chosen_head_and_packing_is_exact(m, w, tmp_path):
    D, s, f, R0 = w; S = m.St.a8_sets("n19", raw=[R0])[0]; te = s.w("clean", D["test"].image)
    for a in ("N1", "T2", "T4"):
        c, g, (h, tf) = N.select_n(m, R0, a) if a[0] == "N" else N.select_t(m, S, a); assert c["C"] in m.St.CS and h.C == c["C"] and (a[0] == "N" or h.lam == c["lambda"]); P = N.pack(h, tf); np.savez(tmp_path / "h.npz", **P); P = dict(np.load(tmp_path / "h.npz")); assert np.array_equal(N.predict(m, P, te), h.predict_proba(tf(te))[:, 1]) and "e_L" in P
        if a != "N1": best, _ = m.St.select8(S, a); assert (best["C"], best["lambda"], best["val_mean_auroc"]) == (c["C"], c["lambda"], c["val_auroc"])


def test_shuffled_test_labels_change_no_choice(m, w):
    D, s, f, R0 = w; E = {**D, "test": D["test"].assign(label=D["test"].label.to_numpy()[::-1])}; Q = N.raw_split(E, s, f, "t"); a, _, _ = N.select_n(m, R0, "N0"); b, _, _ = N.select_n(m, Q, "N0"); assert a == b and all(np.array_equal(R0[q], Q[q]) for q in ("tr", "va", "y", "ids", "nat", "pres_tr", "pres_va"))

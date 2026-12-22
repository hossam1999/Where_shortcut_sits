"""Originals, order and labels are T4's; test rows cannot reach a fit."""
import numpy as np, pandas as pd, pytest
import se as S, se_run as R
N, lc = S.N, S.lc; have = pytest.mark.skipif(not (S.P16W / "location/presence.pkl").exists() or not (N.PRIV / "table.csv").exists(), reason="private tables not here")


@pytest.fixture(scope="module")
def m(): q = lc.cpu_mods(); q.torch.set_num_threads(2); return q


def fake_store(ids, d=6): r = np.random.default_rng(0); return N.Store({v: (np.array(sorted(ids)), r.normal(size=(len(ids), 4, d)).astype(np.float16)) for v in ("clean",) + lc.POS})


@have
def test_isic2018_originals_equal_t4s(m):
    w = m.St._w; want = m.St.a8_raw_splits("cbd")
    try:
        for k in (1, 5):
            q = want[k - 1]; ids = q["ids"].astype(str); tv = set(ids[np.r_[q["tr"], q["va"]]]); r = S.raw(m, "cbd", k, fake_store(tv)); D = m.St.a8_sets("cbd", raw=[r])[0]
            for c in ("tr", "va", "y", "ids", "nat", "pres_tr", "pres_va"): assert np.array_equal(r[c], q[c]), c
            t = S.test_table("cbd", k); assert len(t) == 618 and not tv & set(t.image) and len(r["te"]) == 0 and all(len(z[1]) == 0 for z in D["test"].values()) and D["n_orig"] == len(q["tr"])
            with pytest.raises(KeyError): r["clean"](q["te"][:1])                                 # the split's test images are not in the store
            with pytest.raises(KeyError): r["disc"](q["te"][:1], "inside")
    finally: m.St._w = w


@have
def test_isic2019_originals_equal_t4s(m):
    D = N.split_set("1", 1); T = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); f = set(T.image[T.feasible]); tv = (set(D["train"].image) | set(D["val"].image)) & f; st = fake_store(tv); q = N.raw_split(D, st, f, "x"); r = S.raw(m, "n19", 1, st)
    for c in ("tr", "va", "y", "ids", "nat", "pres_tr", "pres_va"): assert np.array_equal(r[c], q[c]), c
    assert len(r["tr"]) == 12156 and len(r["va"]) == 2024 and not set(r["ids"]) & set(S.test_table("n19", 1).image) and len(S.test_table("n19", 1)) == 6181


def test_the_store_refuses_other_images(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "PRIV", tmp_path); (tmp_path / "pd").mkdir(); [np.savez(tmp_path / f"pd/B1k_n19_{v}.npz", keys=np.array(["a", "b", "t"]), F=np.arange(12.).reshape(3, 4, 1).astype(np.float16)) for v in ("clean",) + lc.POS]; s = S.store("n19", {"a", "b"}); assert s.w("clean", ["b"])[0][0, 0] == 4
    with pytest.raises(KeyError): s.w("clean", ["t"])


def test_selection_packs_the_chosen_heads_and_never_sees_a_test_row(m, tmp_path, monkeypatch):
    import json; r = np.random.default_rng(1); n, nv = 80, 40; y = (r.random(n + nv) < .4).astype(int); ids = np.array([f"ISIC_{i:07d}" for i in range(n + nv)]); F = {v: r.normal(size=(n + nv, 4, 8)) for v in ("clean",) + lc.POS}; [F[v].__setitem__((slice(None), slice(None), 0), F[v][:, :, 0] + 1.5 * y[:, None]) for v in F]; nat = np.zeros((n + nv, 2), int); nat[:n] = r.random((n, 2)) < .5; e = np.zeros(0, int); p = r.random(n + nv) < .5; b = lambda v, q: [F[v][np.asarray(q, int), j] for j in range(4)]
    Z = dict(split="t", tr=np.arange(n), va=np.arange(n, n + nv), te=e, y=y, ids=ids, groups=ids, nat=nat, clean=lambda q: b("clean", q), disc=lambda q, v: b(v, q), pres_tr=p[:n], pres_va=p[n:], pres_te=e.astype(bool)); monkeypatch.setattr(S, "PRIV", tmp_path); monkeypatch.setattr(S, "RES", tmp_path / "res"); monkeypatch.setattr(R, "HEADS", tmp_path / "heads")
    R.select("cbd", 2, Z, m); q = json.load(open(tmp_path / "select_cbd_split2.json")); assert set(q["choices"]) == {"T4", "T3", "N0"} and q["encoder"] == "B21k" and q["choices"]["N0"]["n_tried"] == 5 and q["choices"]["T4"]["n_tried"] == q["choices"]["T3"]["n_tried"] == 15 and q["choices"]["T4"]["erased_flags"] and not q["choices"]["T3"]["erased_flags"] and all(lc.sha_file(tmp_path / f"heads/cbd_split2_{a}.npz") == c["head_sha256"] for a, c in q["choices"].items())
    with pytest.raises(AssertionError): R.select("cbd", 2, Z, m)                                 # a finished selection is not repeated

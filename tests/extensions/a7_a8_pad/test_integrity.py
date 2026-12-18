"""Engineering-review fixes (author, 2026-12-18): per-split alignment (A8 / A7), material-failure rule, verified checkpoints and interrupted
score recovery, PAD B2 reporting metrics, report / registry, P4 renders and label generators.  Synthetic fixtures only (CPU, CUDA hidden).
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q tests/extensions/a7_a8_pad"""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/replication/extensions/a7_a8_pad"), str(ROOT / "scripts/replication/v11")]
import core as X
import run as R
import data as Dt                                     # noqa: F401  (adds the project paths)
import stages as St
import p4
from probe import BlockProbe


# ------------------------------------------------------------------ synthetic A8 splits: five folds, distinct image and group ids
def synth_raw(n_splits=5, n=(70, 30, 40), d=6, seed=0, nat=False):
    raw = []
    for k in range(n_splits):
        r = np.random.default_rng([seed, k]); N = sum(n); ids = np.array([f"s{k}_img{i:03d}" for i in range(N)]); groups = np.array([f"g{k}_{i // 2}" for i in range(N)])
        y = r.integers(0, 2, N); split = np.array(["train"] * n[0] + ["val"] * n[1] + ["test"] * n[2])
        Fc = [r.normal(size=(N, d)) + 0.8 * y[:, None] * (j == 0) for j in range(4)]; sig = {v: r.normal(size=d) * 2 for v in ("inside", "outside")}
        pres = np.where(split == "test", r.random(N) < np.where(y == 1, 0.15, 0.85), r.random(N) < np.where(y == 1, 0.85, 0.15))
        S = St.split_from_table(ids, y, groups, pres, split, (r.integers(0, 2, (N, 1)) if nat else np.zeros((N, 0), int)),
                                lambda rows, Fc=Fc: [f[rows] for f in Fc], lambda rows, v, Fc=Fc, sig=sig: [f[rows] + sig[v] for f in Fc],
                                lambda rows, v, Fc=Fc, sig=sig: [f[rows] + sig[v] for f in Fc], f"split{k}")
        raw.append(S)
    return raw


@pytest.fixture
def a8_env(tmp_path, monkeypatch):
    priv, resx = tmp_path / "priv", tmp_path / "resx"; resx.mkdir()
    for mod in (R, St): monkeypatch.setattr(mod, "PRIV", priv); monkeypatch.setattr(mod, "RESX", resx)
    monkeypatch.setattr(R, "STATUS", tmp_path / "STATUS.md")
    sets = St.a8_sets("syn", raw=synth_raw())
    monkeypatch.setattr(St, "a8_sets", lambda ds: sets); monkeypatch.setattr(St, "accepted_reference_predictions", lambda ds: {})
    monkeypatch.setitem(R.STUDIES, "a8_test", ("syn",)); monkeypatch.setattr(R, "proto_hash", lambda: "test-protocol")
    ch = {"choices": [{"dataset": "syn", "split": f"split{k}", "arm": a, "C": 1.0, "lambda": (0.1 if a in ("T3", "T4") else 0.0), "status": "ok"} for k in range(5) for a in St.ARMS8]}
    return priv, resx, ch, sets


def test_a8_alignment_five_folds_five_arms(a8_env):
    """Integration: the A8 scorer on 5 folds with different image / group ids and 5 arms; alignment is checked within each split."""
    priv, resx, ch, sets = a8_env; ck = R.Checkpoints("a8_test")
    St._score_a8(ch, "a8_test", ck)
    pr = pd.read_csv(priv / "a8_test_predictions_syn.csv.gz", dtype={"image": str, "group": str})
    assert set(pr.split) == {f"split{k}" for k in range(5)} and set(pr.arm) == set(St.ARMS8)
    n = X.check_aligned_by_split(pr); assert len(n) == 5 and all(v == 40 for v in n.values())
    t1 = pr[(pr.arm == "T1") & (pr.position == "inside")]                                                     # the old cross-split comparison fails here
    with pytest.raises((ValueError, AssertionError)): X.check_aligned([t1[t1.split == "split0"].reset_index(drop=True), t1[t1.split == "split1"].reset_index(drop=True)])
    res = pd.read_csv(resx / "a8_test_results.csv"); assert {"arm", "worse-position contrast", "sensitivity"} <= set(res.kind)
    assert len(ck.computed) == 25 and not ck.reused


def test_a8_shuffled_rows_within_a_fold_fail(a8_env):
    priv, resx, ch, sets = a8_env; St._score_a8(ch, "a8_test", R.Checkpoints("a8_test"))
    pr = pd.read_csv(priv / "a8_test_predictions_syn.csv.gz", dtype={"image": str, "group": str})
    m = (pr.split == "split3") & (pr.arm == "T2") & (pr.position == "outside"); blk = pr[m].sample(frac=1, random_state=1)
    bad = pd.concat([pr[~m & (pr.index < pr[m].index.min())], blk, pr[~m & (pr.index > pr[m].index.max())]])          # same rows, one block shuffled in place
    with pytest.raises(ValueError, match="identically ordered"): X.check_aligned_by_split(bad)


def test_a8_scorer_refuses_misaligned_test_ids(a8_env, monkeypatch):
    priv, resx, ch, sets = a8_env; S = sets[2]; t = list(S["test"]["inside"]); perm = np.random.default_rng(0).permutation(len(t[3]))
    S["test"]["inside"] = (t[0], t[1], t[2], np.asarray(t[3])[perm], t[4])
    with pytest.raises(AssertionError): St._score_a8(ch, "a8_test", R.Checkpoints("a8_test"))


def test_a8_interrupted_score_resumes_from_checkpoints(a8_env, monkeypatch):
    """A crash after 12 units: the rerun reuses those 12 verified units (no refit) and computes the other 13."""
    priv, resx, ch, sets = a8_env; calls = {"n": 0}; real = St.fit8
    def crashing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 13: raise KeyboardInterrupt("simulated interruption")
        return real(*a, **k)
    monkeypatch.setattr(St, "fit8", crashing)
    with pytest.raises(KeyboardInterrupt): St._score_a8(ch, "a8_test", R.Checkpoints("a8_test"))
    monkeypatch.setattr(St, "fit8", real); ck = R.Checkpoints("a8_test"); St._score_a8(ch, "a8_test", ck)
    assert len(ck.reused) == 12 and len(ck.computed) == 13


def test_checkpoint_refuses_changed_inputs_and_corruption(tmp_path):
    ck = R.Checkpoints("s", root=tmp_path); meta = {"protocol": "p", "features": "f1", "split": "s1", "config": "c1"}
    ck.run(("ds", "sp", "v", "A7"), meta, lambda: ({"reversed": np.arange(3.0)}, {"converged": True}))
    arr, info = R.Checkpoints("s", root=tmp_path).run(("ds", "sp", "v", "A7"), meta, lambda: pytest.fail("recomputed a completed unit"))
    assert (arr["reversed"] == np.arange(3.0)).all() and info["converged"]
    for k in ("features", "split", "config", "protocol"):
        with pytest.raises(SystemExit, match="different inputs"): R.Checkpoints("s", root=tmp_path).get(("ds", "sp", "v", "A7"), {**meta, k: "changed"})
    f = tmp_path / "s" / "ds__sp__v__A7.npz"; f.write_bytes(f.read_bytes()[:-3] + b"xyz")
    with pytest.raises(SystemExit, match="corrupted"): R.Checkpoints("s", root=tmp_path).get(("ds", "sp", "v", "A7"), meta)


def test_unit_meta_hashes_inputs():
    B = [np.ones((4, 3))]; m1 = St.unit_meta(X.hash_arrays(B), X.hash_arrays(["a", "b"]), {"C": 1.0}); B[0][0, 0] = 2
    m2 = St.unit_meta(X.hash_arrays(B), X.hash_arrays(["a", "b"]), {"C": 1.0}); m3 = St.unit_meta(X.hash_arrays([np.ones((4, 3))]), X.hash_arrays(["a", "b"]), {"C": 3.0})
    assert m1["features"] != m2["features"] and m1["config"] != m3["config"] and m1["split"] == m2["split"]


# ------------------------------------------------------------------ material-failure rule
def _fake_head(converged=True, W=1.0, comp=0.0, msg="CONVERGENCE"):
    class H: pass
    h = H(); h.converged = converged; h.W = np.full((3, 2), W); h.components = {"ce": comp}; h.message = msg; h.n_iter = 5; return h


def test_material_failure_and_selection():
    assert X.material_failure(_fake_head()) is None
    assert "not converged" in X.material_failure(_fake_head(False, msg="retry: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"))
    assert "non-finite" in X.material_failure(_fake_head(W=np.nan)) and "non-finite" in X.material_failure(_fake_head(comp=np.inf))
    sc = {(0.01, 1.0): 0.70, (0.01, 3.0): 0.90, (0.1, 1.0): 0.80}
    assert X.select_valid(sc) == (0.01, 3.0) and X.select_valid(sc, [(0.01, 3.0)]) == (0.1, 1.0) and X.select_valid(sc, list(sc)) is None
    assert X.select_valid({(0.1, 3.0): 0.8, (0.01, 10.0): 0.8, (0.01, 3.0): 0.8}) == (0.01, 3.0)


def test_unconverged_pairhead_is_a_material_failure():
    r = np.random.default_rng(0); x = [r.normal(size=(60, 40))]; y = r.integers(0, 2, 60)
    h = X.PairHead(30.0, maxiter=1).fit(x, y, np.arange(60), -np.ones(60, int))
    assert not h.converged and h.message.startswith("retry") and X.material_failure(h)


def test_select8_excludes_failed_candidates():
    calls = []
    def fit(arm, S, C, lam):
        calls.append((lam, C)); h = _fake_head(converged=not (C == 30.0)); return h, None, {"inside": C / 100, "outside": C / 100}
    c, diag = St.select8({"split": "x"}, "T3", fit=fit)
    assert c["status"] == "ok" and c["C"] == 10.0 and c["n_failed_candidates"] == 3 and len(calls) == 15
    c2, _ = St.select8({"split": "x"}, "T1", fit=lambda *a: (_fake_head(False), None, {"inside": 0.5, "outside": 0.5}))
    assert c2["status"].startswith("stopped") and c2["C"] is None


# ------------------------------------------------------------------ A7-style long predictions: per-split check across arm / position / test
def test_a7_prediction_alignment_by_split():
    rows = []
    for k in range(5):
        ids = [f"f{k}_{i}" for i in range(7)]
        for arm in ("A0", "A1", "A4", "A7", "A7@A1"):
            for v in ("inside", "outside"):
                for w in ("reversed", "clean"):
                    rows.append(pd.DataFrame({"dataset": "d", "split": f"s{k}", "image": ids, "group": [i[:-1] for i in ids], "label": np.arange(7) % 2, "arm": arm, "position": v, "test": w, "p1": 0.5}))
    df = pd.concat(rows, ignore_index=True); assert X.check_aligned_by_split(df) == {("d", f"s{k}"): 7 for k in range(5)}
    bad = df.copy(); m = (bad.split == "s4") & (bad.arm == "A7") & (bad.test == "clean") & (bad.position == "inside"); bad.loc[m, "label"] = np.roll(bad.loc[m, "label"].to_numpy(), 1)
    with pytest.raises(ValueError): X.check_aligned_by_split(bad)
    dup = df.copy(); m = (dup.split == "s0") & (dup.arm == "A0") & (dup.position == "inside") & (dup.test == "reversed"); dup.loc[m.idxmax(), "image"] = "f0_1"
    with pytest.raises(ValueError): X.check_aligned_by_split(dup)


# ------------------------------------------------------------------ PAD B2 reporting metrics
CL = ["NEV", "BCC", "ACK", "SEK", "SCC", "MEL"]


def test_mc_metrics_hand_computed():
    y = np.array([0, 0, 1, 1, 4, 4, 4, 5]); b0 = np.array([0, 1, 1, 1, 1, 2, 4, 5]); pr = np.array([0, 0, 1, 2, 4, 2, 4, 5]); g = np.array(["p1", "p1", "p2", "p3", "p4", "p4", "p5", "p6"])
    m = X.mc_metrics(y, pr, CL, g, b0)
    assert m["accuracy"] == 6 / 8 and m["support_SCC"] == 3 and m["patients_SCC"] == 2 and m["patients_NEV"] == 1
    assert m["fn_BCC"] == 1 and m["fp_ACK"] == 2 and m["fn_SCC"] == 1 and m["scc_to_bcc_ack"] == 1 and m["mel_errors"] == 0
    assert m["fixes_vs_B0"] == 2 and m["breaks_vs_B0"] == 1 and m["absent_predicted"] == "SEK"
    assert m["bacc"] == pytest.approx(np.mean([1.0, 0.5, 2 / 3, 1.0])) and json.loads(m["confusion"])[4][2] == 1
    from sklearn.metrics import f1_score
    assert m["macro_f1"] == pytest.approx(f1_score(y, pr, labels=[0, 1, 4, 5], average="macro")) and m["weighted_f1"] == pytest.approx(f1_score(y, pr, average="weighted"))


def test_prob_metrics():
    r = np.random.default_rng(0); y = np.repeat(np.arange(6), 20); P = np.full((120, 6), 0.02); P[np.arange(120), y] = 0.9
    m = X.prob_metrics(y, P, CL); assert m["auroc_ovr_macro"] == 1.0 and m["ap_ovr_weighted"] == 1.0
    assert m["log_loss"] == pytest.approx(-np.log(0.9)) and m["brier"] == pytest.approx(0.1 ** 2 + 5 * 0.02 ** 2) and m["ece_top_label"] == pytest.approx(0.1)
    m2 = X.prob_metrics(np.r_[np.zeros(10, int), np.ones(10, int)], np.c_[np.full(20, 0.5), np.full(20, 0.5), np.zeros((20, 4))], CL); assert np.isnan(m2["auroc_ovr_SCC"])


def test_b2_tables_per_fold_and_duplicate_excluded():
    r = np.random.default_rng(1); n = 120; y = np.r_[np.arange(6).repeat(20)]; fo = np.tile(np.arange(5), 24); g = np.array([f"p{i // 2}" for i in range(n)]); dup = np.zeros(n, bool); dup[:8] = True
    P = r.dirichlet(np.ones(6), n); dec = {("m", "B0"): P.argmax(1), ("m", "B2"): np.where(r.random(n) < 0.5, y, P.argmax(1))}
    rows, prows = St.b2_tables(y, g, fo, dup, CL, dec, {"m": P}); R_ = pd.DataFrame(rows)
    assert set(R_.fold.astype(str)) == {"pooled", "0", "1", "2", "3", "4"} and set(R_.subset) == {"all 2,298", "without the 32 byte-identical images"}
    a = R_[(R_.subset.str.startswith("all")) & (R_.fold.astype(str) == "pooled") & (R_.rule == "B2")].iloc[0]; b = R_[(R_.subset.str.startswith("without")) & (R_.fold.astype(str) == "pooled") & (R_.rule == "B2")].iloc[0]
    assert a.n == n and b.n == n - 8 and {"fixes_vs_B0", "breaks_vs_B0", "fp_SCC", "patients_MEL", "weighted_f1", "macro_f1"} <= set(R_.columns)
    assert len(prows) == 2 * 6 and {"auroc_ovr_macro", "log_loss", "brier", "ece_top_label"} <= set(pd.DataFrame(prows).columns)


# ------------------------------------------------------------------ report and registry
def test_report_from_aggregates(tmp_path):
    r = pd.DataFrame([{"mark": "*", "study": "a7", "dataset": "pad", "kind": "arm", "arm": a, "position": v, "test": w, "auroc": 0.7, "auroc_lo95": 0.6, "auroc_hi95": 0.8, "bacc": 0.6,
                       "sensitivity": 0.5, "specificity": 0.7} for a in ("A1", "A7") for v in ("inside", "outside") for w in ("reversed", "clean")]
                     + [{"mark": "*", "dataset": "pad", "kind": "contrast", "arm": "A7 - A1", "position": "inside", "test": "reversed", "primary": True, "diff": 0.01, "lo": -0.02, "hi": 0.04, "p": 0.5}])
    r.to_csv(tmp_path / "a7_results.csv", index=False)
    f, figs = St.build_report(tmp_path); t = f.read_text()
    assert "## a7" in t and "| * | pad | A7 |" in t and "A7 - A1" in t and "a8\n\nnot scored yet" in t and all(p.exists() for p in figs)


def test_registry_lists_every_registered_experiment(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "frozen", lambda s: None); monkeypatch.setattr(St, "PRIV", tmp_path); monkeypatch.setattr(St, "RESX", tmp_path); monkeypatch.setattr(p4, "P4", tmp_path / "p4")
    monkeypatch.setattr(St, "LANE_STATUS", tmp_path / "lanes")
    df = St.registry(write=False); ids = set(df.id)
    assert {"B2-score", "A7-score", "A8-PAD-extract", "A8-score", "A7-P3-score", "A8-HAM-extract", "A8-P3-score", "P4-extract", "P4-score", "P4-BCN-extract", "P4-BCN-score",
            "P4.3-masked-extract", "P4.3-masked-score"} <= ids
    pl = df[df.command.str.contains("run.py")]; other = df[~df.command.str.contains("run.py")]
    assert (pl.est_usd >= 0).all() and (pl.status == "pending").all() and len(df) == len(set(df.id))
    assert dict(zip(other.id, other.status.str.split(" ").str[0])) == {"P4.3-BCN": "deferred", "P4.3-BCN-masked": "deferred", "A9": "not", "A10": "not", "A11": "not", "B4": "not"}
    (tmp_path / "lanes").mkdir(); (tmp_path / "lanes" / "cpu.json").write_text(json.dumps({"failed": ["A8-score"]}))           # a failed step blocks its dependants
    st = St.registry(write=False).set_index("id").status
    assert st["A8-score"].startswith("failed") and st["P4-timing"].startswith("blocked") and st["A7-dev"] == "pending"
    assert "p4_extract bcn --go" in df.set_index("id").command["P4-BCN-extract"]


# ------------------------------------------------------------------ P4 renders and generators
def test_p4_square_equal_area_centred_and_audited():
    a = np.full((450, 600, 3), 200, np.uint8); xy = (60, 80)
    d = (St.disc_footprint(a.shape, xy)); s = p4.footprint("square", a.shape, xy)
    assert abs(s.sum() / d.sum() - 1) < 0.05
    cy, cx = np.argwhere(s).mean(0); dy, dx = np.argwhere(d).mean(0); assert abs(cx - dx) < 3 and abs(cy - dy) < 3
    r = p4.render_square(a, xy); ch = (r != a).any(2); assert not (ch & ~s).any() and (r[ch] == 0).all()


def test_p4_neutral_and_nochange():
    a = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8); xy = (100, 90)
    r = p4.render_disc(a, xy, p4.MEAN_RGB); ch = (r != a).any(2); fp = St.disc_footprint(a.shape, xy)
    assert not (ch & ~fp).any() and (r[fp] == np.array(p4.MEAN_RGB)).all()
    assert (p4.render_nochange(a) == a).all()
    sys.path.insert(0, str(ROOT / "scripts/replication/p27_padufes")); import evaluate as P27
    assert (P27.render(a, xy) == p4.render_disc(a, xy)).all()                       # same geometry as the registered disc


def test_p4_variant_blocks_alignment():
    B = [np.zeros((5, 2)), np.zeros((5, 3))]; pres = np.array([1, 0, 1, 0, 0], bool); V = [np.ones((2, 2)), 2 * np.ones((2, 3))]
    o = p4.variant_blocks(B, pres, V); assert (o[0][pres] == 1).all() and (o[0][~pres] == 0).all() and (o[1][pres] == 2).all() and (B[0] == 0).all()
    with pytest.raises(AssertionError): p4.variant_blocks(B, pres, [np.ones((3, 2)), np.ones((3, 3))])


def test_p4_noisy_flags_match_am12_generator():
    At = np.random.default_rng(5).integers(0, 2, (2000, 2)); An, share = p4.noisy_flags(At, 0.1, 1, 0)
    rng = np.random.default_rng([1, 10, 0]); flip = rng.random(At.shape) < 0.1                                    # abl12.run, verbatim scheme
    assert (An == np.where(flip, 1 - At, At)).all() and abs(share - 0.1) < 0.02
    Xw = np.random.default_rng(6).normal(size=(300, 5)); At1 = (Xw[:, :1] > 0).astype(int); Ap, acc = p4.predicted_flags(Xw, At1, 0, 0)
    assert Ap.shape == At1.shape and acc[0]["acc_heldout"] > 0.8


# ------------------------------------------------------------------ author's grid-failure rule (2026-12-18): more-than-half guard
@pytest.mark.parametrize("n,limit", [(5, 2), (15, 7), (10, 5)])
def test_guard_thresholds(n, limit):
    keys = [(0.1 * i, float(i)) for i in range(n)]; sc = {k: 0.5 + 0.01 * i for i, k in enumerate(keys)}
    k, st, g = X.guarded_select(sc, {q: "x" for q in keys[-limit:]})                  # exactly 'limit' failures: allowed
    assert not g and st == "ok" and k == keys[-limit - 1]
    k, st, g = X.guarded_select(sc, {q: "x" for q in keys[-(limit + 1):]})            # one more: guard fires
    assert g and k is None and st.startswith("stopped: guard fired")
    assert X.guarded_select(sc, {}) == (keys[-1], "ok", False)


def test_guard_in_select8_and_grid_report(tmp_path, monkeypatch):
    monkeypatch.setattr(St, "RESX", tmp_path)
    fit = lambda arm, S, C, lam: (_fake_head(converged=C < 3.0, msg="ABNORMAL"), None, {"inside": C / 100, "outside": C / 100})   # 3 of 5 fail
    c, _ = St.select8({"split": "x"}, "T1", fit=fit)
    assert c["guard_fired"] and c["C"] is None and c["n_tried"] == 5 and c["n_failed_candidates"] == 3
    c3, _ = St.select8({"split": "x"}, "T3", fit=fit)                                 # 9 of 15 fail (> 7): guard
    assert c3["guard_fired"] and c3["n_failed_candidates"] == 9
    fit2 = lambda arm, S, C, lam: (_fake_head(converged=C != 30.0), None, {"inside": C / 100, "outside": C / 100})
    c4, _ = St.select8({"split": "x"}, "T4", fit=fit2)
    assert not c4["guard_fired"] and c4["C"] == 10.0 and c4["failed"][0]["C"] == 30.0 and "message" in c4["failed"][0]
    df = St.grid_report("a8", [{"dataset": "d", "split": "x", "arm": "T1", **c}, {"dataset": "d", "split": "x", "arm": "T4", **c4}])
    assert (tmp_path / "a8_grid_report.csv").exists() and set(df.arm) == {"T1", "T4"} and df[df.arm == "T1"].guard_fired.all()
    assert (df.failed_setting.str.contains('"C": 30.0')).sum() == 4 and df.message.str.contains("ABNORMAL").any()


def test_material_failure_on_a7_wrapper():
    r = np.random.default_rng(0); B = [r.normal(size=(80, 4)) for _ in range(4)] + [r.normal(size=(80, 2 * X.A7.MASKED))]; y = r.integers(0, 2, 80)
    m = X.A7(1.0, 1.0, False, None, None, BlockProbe).fit(B, y)
    assert X.material_failure(m) is None and X.fit_message(m)["converged"]
    m.m.converged = False; m.m.message = "retry: ABNORMAL_TERMINATION"; assert "not converged" in X.material_failure(m)
    m.m.converged = True; m.m.weights[0, 0] = np.nan; assert X.material_failure(m) == "non-finite weights"


def test_p4_control_rows_two_splits():
    r = np.random.default_rng(3); folds, P, IV = [], {}, {v: [] for v in p4.POS}
    for s in range(2):
        n = 60; y = r.integers(0, 2, n); g = np.arange(n) + 100 * s; folds.append((y, g)); pres = r.random(n) < 0.5
        for v in p4.POS:
            IV[v].append(pres); base_p = np.clip(0.3 + 0.4 * y + r.normal(0, 0.1, n), 0.01, 0.99)
            for kind, sh in (("disc", -0.2), ("clean", 0.0), ("square", -0.1), ("neutral", -0.05), ("nochange", 0.0)):
                P.setdefault(("A7", v, kind), []).append(np.clip(base_p + sh * pres, 0.01, 0.99))
    rows = pd.DataFrame(p4.control_rows({"mark": "*", "dataset": "syn"}, folds, P, IV))
    nc = rows[(rows.variant == "nochange") & (rows.metric.astype(str).str.startswith("max"))]
    assert len(nc) == 2 and (nc.value == 0).all()
    d = rows[(rows.variant == "square") & (rows.metric == "auroc difference vs registered disc")]; assert len(d) == 2 and {"lo95", "hi95", "p"} <= set(d.columns)
    assert set(rows.experiment) == {"P4.1 unseen artifact (square)", "P4.2 neutral occluder", "P4.2 no-change render"}


def test_report_pushes_every_aggregate_file(tmp_path):
    for f in ("a7_results.csv", "a8_grid_report.csv", "choices_a7.json", "REPORT.md", "REGISTRY.md", "plots/a7_pad.png"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True); (tmp_path / f).write_text("x")
    (tmp_path / "notes.tmp").write_text("x"); (tmp_path / "big.csv").write_bytes(b"0" * 5_000_001)
    got = {p.relative_to(tmp_path).as_posix() for p in St.report_files(tmp_path)}
    assert got == {"a7_results.csv", "a8_grid_report.csv", "choices_a7.json", "REPORT.md", "REGISTRY.md", "plots/a7_pad.png"}


def test_a8_scoring_reproduces_frozen_validation_auroc(a8_env):
    """The scoring fit of each frozen setting reproduces the development validation AUROC exactly (no extra fit, no extra test use);
    a tampered frozen value is reported as a mismatch, never silently accepted, and changes no score."""
    priv, resx, ch, sets = a8_env
    ch = {"choices": [{"dataset": "syn", "split": S["split"], "arm": a, **St.select8(S, a)[0]} for S in sets for a in St.ARMS8]}
    St._score_a8(ch, "a8_test", R.Checkpoints("a8_test")); D = pd.read_csv(resx / "a8_test_val_reproduction.csv")
    assert len(D) == 25 and D.exact.all() and (D.abs_diff == 0).all()
    assert "reproduces the frozen development validation AUROC" in (resx.parent / "STATUS.md").read_text()
    p0 = pd.read_csv(priv / "a8_test_predictions_syn.csv.gz")
    bad = {"choices": [dict(c, val_mean_auroc=c["val_mean_auroc"] + 1e-3) if (c["arm"], c["split"]) == ("T4", "split0") else c for c in ch["choices"]]}
    St._score_a8(bad, "a8_test", R.Checkpoints("a8_test", root=priv / "ck2")); D = pd.read_csv(resx / "a8_test_val_reproduction.csv")
    assert (~D.exact).sum() == 1 and D[~D.exact].arm.item() == "T4"
    pd.testing.assert_frame_equal(p0, pd.read_csv(priv / "a8_test_predictions_syn.csv.gz"))


def test_p4_overlap_row_on_synthetic_masks():
    """Actual footprint overlap: a full lesion gives 1, an empty one 0, a half-plane lesion the footprint's share; the square of equal area
    is checked separately from the disc, at 224 and at native resolution (non-square image)."""
    import p4
    full, empty = np.ones((224, 224), np.uint8), np.zeros((224, 224), np.uint8)
    for var in ("disc", "square"):
        a = p4.overlap_row(full, (100, 100), (600, 450), var); b = p4.overlap_row(empty, (100, 100), (600, 450), var)
        assert a["overlap224"] == 1 and a["overlap_native"] == 1 and b["overlap224"] == 0 and b["overlap_native"] == 0 and not a["touches_edge"]
        assert abs(a["fp_px224"] - 27 ** 2 * np.pi / 4) < 0.03 * 27 ** 2                  # equal areas (within rasterisation)
    half = np.zeros((224, 224), np.uint8); half[:, :100 + 27 // 2 + 1] = 1                # lesion = left of the disc centre column (incl.)
    for var in ("disc", "square"):
        r = p4.overlap_row(half, (100, 100), (224, 224), var); assert 0.4 < r["overlap224"] < 0.6 and r["boundary_frac"] > 0
    m = np.zeros((224, 224), np.uint8); m[60:160, 60:160] = 1                              # box fully inside: the disc passes, the square's corners too
    assert p4.overlap_row(m, (80, 80), (224, 224), "square")["overlap224"] == 1
    assert p4.overlap_row(m, (0, 0), (224, 224), "disc")["touches_edge"]
    assert p4._box_frac(m, (80, 80)) == 1 and p4._box_frac(m, (0, 0)) == 0


def test_p4_overlap_summary_counts_violations():
    import p4
    A = pd.DataFrame([{"dataset": "x", "image": f"i{k}", "registered_feasible": True, "position": v, "shape": s, "box_ok": True, "ok224": not (k == 0 and v == "inside" and s == "square"),
                       "ok_native": True, "overlap224": 0.9, "overlap_native": 0.9, "boundary_frac": 0.1, "touches_edge": False, "fp_px224": 570}
                      for k in range(3) for v in ("inside", "outside") for s in ("disc", "square")])
    S = p4.overlap_summary(A); assert S.violations224.sum() == 1 and (S.images == 3).all() and set(S.threshold) == {">= 0.95", "<= 0.02"}


def test_p4_saved_statistics_regenerate(tmp_path, monkeypatch):
    """Every P4 statistics call saves its inputs privately; recomputing from the saved predictions reproduces it (digest and values),
    with string and numeric lesion groups."""
    import p4
    monkeypatch.setattr(p4, "P4", tmp_path); p4.EVLOG.clear(); r = np.random.default_rng(0)
    for gk in ("str", "int"):
        folds = []
        for k in range(3):
            n = 40; y = r.integers(0, 2, n); g = np.arange(n) // 2; folds.append((y, g.astype(str) if gk == "str" else g))
        P = {(a, "inside", "reversed"): [np.c_[1 - q, q] for q in (r.random(40) for _ in range(3))] for a in ("T1", "T3")}
        P["official probe"] = [np.c_[1 - q, q] for q in (r.random(40) for _ in range(3))]
        p4._Ev(folds, P)
    f = p4.save_evlog("syn"); assert f.exists() and not p4.EVLOG
    n, ok, mx = p4.regen_evlog("syn"); assert n == 2 and ok == 2 and mx == 0


def test_report_and_section10_figures_from_aggregates(a8_env, monkeypatch):
    """REPORT.md and every agent-prompt §10 figure are built from aggregate CSVs only (synthetic A8 scores; B2 / A7 absent -> placeholders)."""
    priv, resx, ch, sets = a8_env; St._score_a8(ch, "a8_test", R.Checkpoints("a8_test")); (resx / "a8_test_results.csv").rename(resx / "a8_results.csv")
    f, figs = St.build_report(resx); txt = f.read_text()
    names = {p.name for p in figs}
    assert {"location_a8_syn.png", "a8_aug_vs_consistency.png", "b2_accuracy_vs_bacc.png", "b2_per_class.png"} <= names and all(p.exists() and p.stat().st_size > 1000 for p in figs)
    assert "## Figures (agent prompt §10" in txt and "plots/a8_aug_vs_consistency.png" in txt
    assert not [p for p in figs if str(priv) in str(p)]

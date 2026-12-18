"""P4 two-phase engineering change (author, 2026-12-18 ~21:30 UTC, before any P4 score): validation-only selection frozen before any
P4 held-out evaluation, then scoring from the frozen settings with verified per-unit checkpoints.  Synthetic fixtures only.

  1. Equivalence: the new select -> score path gives exactly the rows and statistics digests of the previous single-pass code
     (p4.py at 028c439, loaded from git) for P4.3 (DermLIP probes + triplets) and P4.4 (A7 / T4 flag settings).
  2. Sentinels: shuffling held-out labels or changing held-out features does not change any P4 choice.
  3. Interrupted-score recovery: a crash after some units; the rerun reuses those units (no refit) and gives identical rows.
  4. frozen_or_select freezes once (validation only) and reuses the frozen file afterwards.
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q tests/extensions/a7_a8_pad/test_p4_phases.py"""
import importlib.util, json, os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/replication/extensions/a7_a8_pad"), str(ROOT / "scripts/replication/v11"), str(Path(__file__).parent)]
import core as X
import run as R
import data as Dt
import stages as St
import p4
from probe import BlockProbe
from test_integrity import synth_raw

LEGACY = "028c439"                      # p4.py before the two-phase change (pushed)


def legacy_module(tmp_path):
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{LEGACY}:scripts/replication/extensions/a7_a8_pad/p4.py"], capture_output=True, text=True, check=True).stdout
    f = tmp_path / "p4_legacy.py"; f.write_text(src); spec = importlib.util.spec_from_file_location("p4_legacy", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# ------------------------------------------------------------------ synthetic PAD E5 (table, DermLIP features, official probe, A7 sets)
def synth_e5(seed=0, n=(90, 40, 50), d=6):
    r = np.random.default_rng(seed); N = sum(n); split = np.array(["train"] * n[0] + ["val"] * n[1] + ["test"] * n[2])
    y = r.integers(0, 2, N); pres = np.where(split == "test", r.random(N) < np.where(y == 1, 0.2, 0.8), r.random(N) < np.where(y == 1, 0.8, 0.2))
    names = np.array([f"img{i:03d}.png" for i in range(N)]); d_ = pd.DataFrame({"img_id": [n_[:-4] + ".jpg" for n_ in names], "split": split, "pres": pres.astype(int),
                                                                              "mal": y, "patient_id": [f"p{i // 2}" for i in range(N)]})
    base = r.normal(size=(N, d)) + 0.9 * y[:, None] * (np.arange(d) == 0); sig = {"inside": r.normal(size=d) * 1.5, "outside": r.normal(size=d) * 1.5}
    feats = {"loc": {"clean": base, **{v: base + sig[v] for v in p4.POS}}, "padx": {v: base + sig[v] + 0.01 for v in p4.POS}, "dlm": {"clean": base * 0.5, **{v: base * 0.5 + sig[v] for v in p4.POS}}}
    return d_, names, pres, y, split, feats


class Fix:
    def __init__(self, tmp_path, seed=0):
        self.d, self.names, self.pres, self.y, self.split, self.feats = synth_e5(seed); self.tmp = tmp_path

    def e5(self):
        d = self.d; idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}
        return d, self.names.copy(), d.pres.to_numpy().astype(bool), d.mal.to_numpy().astype(int), idx

    def dl(self, set_, keys, root=p4.DL_LOC):
        src = {"loc": "loc", "padx": "padx", "dlm": "dlm"}[Path(root).name]; pos = {n: i for i, n in enumerate(self.names)}
        return np.asarray(self.feats[src][set_][[pos[str(k)] for k in keys]], np.float64)

    def official(self):
        d, st, pres, y, idx = self.e5(); te = idx["test"]; r = np.random.default_rng(9)
        return {("official probe", v, w): r.random(len(te)) for v in p4.POS for w in p4.TESTS4}


def synth_D(seed=0, n=(90, 40, 50), masked=4):
    """A7 location sets in Dt.pad_e5's layout: blocks [L15, L18, L21, G, lesion(masked||ring)], stacked train / val / test / clean."""
    r = np.random.default_rng([seed, 7]); out = {}
    ntr, nva, nte = n; y = r.integers(0, 2, sum(n)); pres = r.random(sum(n)) < np.where(y == 1, 0.8, 0.2); pres[ntr + nva:] = r.random(nte) < np.where(y[ntr + nva:] == 1, 0.2, 0.8)
    Bc = [r.normal(size=(sum(n), 5)) + 0.7 * y[:, None] * (j == 0) for j in range(4)] + [r.normal(size=(sum(n), 2 * masked)) + 0.8 * y[:, None] * (np.arange(2 * masked) < 2)]
    tr, va, te = np.arange(ntr), np.arange(ntr, ntr + nva), np.arange(ntr + nva, sum(n))
    for v in p4.POS:
        sig = [r.normal(size=b.shape[1]) * 1.2 for b in Bc]
        def bl(rows, disc=True):
            o = [b[rows].copy() for b in Bc]
            if disc:
                for k, b in enumerate(o): b[pres[rows]] += sig[k]
            return o
        parts = [bl(tr), bl(va), bl(te), bl(te, False)]; B = [np.concatenate([p[k] for p in parts]) for k in range(5)]
        L = [len(tr), len(va), len(te), len(te)]; off = np.cumsum([0] + L); ix = {s: np.arange(off[i], off[i + 1]) for i, s in enumerate(("train", "val", "test", "clean"))}
        yy = np.concatenate([y[tr], y[va], y[te], y[te]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[tr]
        ids = np.array([f"img{i:03d}.jpg" for i in range(sum(n))])
        out[v] = [dict(B=B, yy=yy, ix=ix, A=A, y_test=y[te], groups_test=np.array([f"p{i // 2}" for i in te]), test_ids=ids[te], split="E5", pres_test=pres[te],
                       split_ids={"train": ids[tr], "val": ids[va], "test": ids[te]})]
    return out


@pytest.fixture
def env(tmp_path, monkeypatch):
    leg = legacy_module(tmp_path); fx = Fix(tmp_path); priv = tmp_path / "priv"; resx = tmp_path / "resx"; resx.mkdir()
    (priv / "padx").mkdir(parents=True)
    for v in p4.POS: (priv / "padx" / f"feat_DermLIP_PanDerm-B_{v}.npz").write_bytes(b"x")
    for m in (p4, leg):
        monkeypatch.setattr(m, "PRIV", priv); monkeypatch.setattr(m, "RESX", resx); monkeypatch.setattr(m, "_e5", fx.e5); monkeypatch.setattr(m, "_dl", fx.dl)
        monkeypatch.setattr(m, "official_probe", fx.official)
    monkeypatch.setattr(p4, "DLM", tmp_path / "dlm")
    for m in (R, St): monkeypatch.setattr(m, "PRIV", priv); monkeypatch.setattr(m, "RESX", resx)
    monkeypatch.setattr(R, "STATUS", tmp_path / "STATUS.md"); monkeypatch.setattr(R, "proto_hash", lambda: "test-protocol")
    monkeypatch.setattr(X.A7, "MASKED", 4)
    S8 = St.a8_sets("syn", raw=synth_raw(n_splits=1, n=(60, 30, 40), d=5))[0]
    return leg, fx, synth_D(), S8, tmp_path


def _rows_equal(a, b):
    A, B = pd.DataFrame(a), pd.DataFrame(b); assert list(A.columns) == list(B.columns); pd.testing.assert_frame_equal(A, B, check_exact=True)


def test_p4_dermlip_two_phase_equals_single_pass(env):
    leg, fx, D, S8, tmp = env
    leg.EVLOG.clear(); old = leg.dermlip_transfer(D, S8); dig_old = [e["digest"] for e in leg.EVLOG]; leg.EVLOG.clear()
    ch = p4._jsonable({"probes": p4.dl_select(p4.DL_LOC, "matched whole-image probe"), "triplets": p4.trip_select()})   # as reloaded from the frozen json
    p4.EVLOG.clear(); new = p4.dermlip_transfer(D, S8, ch, R.Checkpoints("p4_t", root=tmp / "ck")); dig_new = [e["digest"] for e in p4.EVLOG]; p4.EVLOG.clear()
    _rows_equal(old, new); assert dig_old == dig_new and len(dig_new) == 2
    rep = p4.write_valrep("p4_t"); assert rep is not None and rep.exact.all() and len(rep) == 6          # 4 probes + 2 triplet arms


def test_p4_label_sensitivity_two_phase_equals_single_pass(env):
    leg, fx, D, S8, tmp = env; VFm = Dt.cpu_leace()
    leg.EVLOG.clear(); old = leg.label_sensitivity(D, S8, None, VFm, BlockProbe); dig_old = [e["digest"] for e in leg.EVLOG]; leg.EVLOG.clear()
    ch = p4._jsonable(p4.label_select(D, S8, VFm, BlockProbe))
    p4.EVLOG.clear(); new = p4.label_sensitivity(D, S8, None, VFm, BlockProbe, ch, R.Checkpoints("p4_t", root=tmp / "ck")); dig_new = [e["digest"] for e in p4.EVLOG]; p4.EVLOG.clear()
    _rows_equal(old, new); assert dig_old == dig_new and len(dig_new) == 3
    rep = p4.write_valrep("p4_t"); assert rep.exact.all() and len(rep) == 2 * 7 + 7


def test_p4_choices_ignore_held_out_labels_and_features(env, monkeypatch):
    """Sentinel: shuffled test labels and changed test features (DermLIP and A7 / T4 blocks) leave every P4 choice unchanged."""
    leg, fx, D, S8, tmp = env; VFm = Dt.cpu_leace()
    ref = p4._jsonable({"probes": p4.dl_select(p4.DL_LOC, "m"), "triplets": p4.trip_select(), "label": p4.label_select(D, S8, VFm, BlockProbe)})
    te = np.flatnonzero(fx.split == "test"); r = np.random.default_rng(1)
    fx.d.loc[te, "mal"] = r.permutation(fx.d.mal.to_numpy()[te]); fx.d.loc[te, "pres"] = 1 - fx.d.pres.to_numpy()[te]
    for src in fx.feats.values():
        for k in src: src[k][te] = r.normal(size=src[k][te].shape) * 5
    for v in p4.POS:
        S = D[v][0]
        for b in S["B"]: b[S["ix"]["test"]] = r.normal(size=b[S["ix"]["test"]].shape) * 5; b[S["ix"]["clean"]] = 0.0
        S["yy"][S["ix"]["test"]] = r.permutation(S["yy"][S["ix"]["test"]])
    for k in S8["test"]:
        t = list(S8["test"][k]); t[0] = [r.normal(size=np.shape(b)) * 5 for b in t[0]]; t[1] = r.permutation(t[1]); S8["test"][k] = tuple(t)
    new = p4._jsonable({"probes": p4.dl_select(p4.DL_LOC, "m"), "triplets": p4.trip_select(), "label": p4.label_select(D, S8, VFm, BlockProbe)})
    assert new == ref


def test_p4_interrupted_score_resumes_from_checkpoints(env, monkeypatch):
    leg, fx, D, S8, tmp = env; VFm = Dt.cpu_leace()
    ch = p4._jsonable(p4.label_select(D, S8, VFm, BlockProbe)); ckdir = tmp / "ck"
    p4.EVLOG.clear(); ref = p4.label_sensitivity(D, S8, None, VFm, BlockProbe, ch, R.Checkpoints("p4_ref", root=ckdir)); p4.EVLOG.clear(); p4.VALREP.clear()
    calls = {"n": 0}; real = X.A7.fit
    def crashing(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 6: raise KeyboardInterrupt("simulated interruption")
        return real(self, *a, **k)
    monkeypatch.setattr(X.A7, "fit", crashing)
    with pytest.raises(KeyboardInterrupt): p4.label_sensitivity(D, S8, None, VFm, BlockProbe, ch, R.Checkpoints("p4_run", root=ckdir))
    monkeypatch.setattr(X.A7, "fit", real); p4.EVLOG.clear(); p4.VALREP.clear()
    ck = R.Checkpoints("p4_run", root=ckdir); again = p4.label_sensitivity(D, S8, None, VFm, BlockProbe, ch, ck); p4.EVLOG.clear()
    assert len(ck.reused) == 5 and len(ck.computed) == 14 + 7 - 5; _rows_equal(ref, again)
    bad = dict(ch); bad["A7"] = {k: ({**c, "C": 30.0} if c.get("C") is not None else c) for k, c in ch["A7"].items()}     # a different frozen config is refused
    with pytest.raises(SystemExit, match="different inputs"): p4.label_sensitivity(D, S8, None, VFm, BlockProbe, bad, R.Checkpoints("p4_run", root=ckdir))


def test_p4_frozen_or_select_freezes_once(env, monkeypatch):
    leg, fx, D, S8, tmp = env; calls = {"select": 0, "freeze": 0}; store = {}
    def select(): calls["select"] += 1; return {"probes": {"a|inside": {"C": 1.0}}}
    def freeze(study): calls["freeze"] += 1; store[study] = json.load(open(p4.RESX / f"choices_{study}.json"))
    monkeypatch.setattr(R, "freeze", freeze); monkeypatch.setattr(R, "frozen", lambda s: store.get(s))
    c = p4.frozen_or_select("p4_x", select); assert c["validation_only"] and c["probes"]["a|inside"]["C"] == 1.0 and c["protocol_sha1"] == "test-protocol"
    c2 = p4.frozen_or_select("p4_x", select); assert c2 == c and calls == {"select": 1, "freeze": 1}
    store.clear(); c3 = p4.frozen_or_select("p4_x", select); assert calls == {"select": 1, "freeze": 2} and c3 == c   # written but not pushed: pushed as is, never reselected


# ------------------------------------------------------------------ P4.1 / P4.2 frozen controls: checkpointed units == previous code
class FakeArm:
    """Deterministic stand-in for ablate.Arm (A1 / A4): a BlockProbe on the W blocks + lesion block."""
    def __init__(self, arm, alpha, C): self.arm, self.alpha, self.C = arm, alpha, C
    def fit(self, B, y, A=None): self.m = BlockProbe([self.alpha] * 5, self.C, maxiter=200, device="cpu").fit(B, y); return self
    def predict_proba(self, B): return self.m.predict_proba(B)


def _crc(n): import zlib; return zlib.crc32(str(n).encode())


class FakeVar:
    def __init__(self, cfg, tag): self.tag = tag
    def w(self, names): return [np.array([np.random.default_rng([_crc(n), _crc(self.tag), j]).normal(size=5) for n in names]) for j in range(4)]
    def l(self, names): return np.array([np.random.default_rng([_crc(n), _crc(self.tag), 9]).normal(size=8) for n in names])


@pytest.fixture
def fc_env(env, monkeypatch):
    leg, fx, D1, S8, tmp = env; import ablate
    D = {v: synth_D(seed=0)[v] + [dict(synth_D(seed=1)[v][0], split="s1")] for v in p4.POS}
    for v in p4.POS:                                                                  # W blocks of width 5, as the fake variant features
        for S in D[v]: assert all(b.shape[1] == 5 for b in S["B"][:4]) and S["B"][4].shape[1] == 8
    monkeypatch.setattr(ablate, "Arm", FakeArm); monkeypatch.setitem(Dt.LOC, "syn", lambda: (D, None))
    monkeypatch.setattr(Dt, "locked", lambda ds, arm, v: ([(1.0, 1.0), (0.5, 3.0)], 0.0))
    for m in (p4, leg): monkeypatch.setattr(m, "setup", lambda ds: {"tag": "t", "names": []}); monkeypatch.setattr(m, "VarFeats", FakeVar)
    sets = St.a8_sets("syn", raw=synth_raw(n_splits=2, n=(60, 30, 40), d=5)); monkeypatch.setattr(St, "a8_sets", lambda ds: sets)
    VFm = Dt.cpu_leace(); a7 = {"choices": [{"dataset": "syn", "position": v, "split": S["split"], "A7": {"alpha": 1.0, "C": 1.0}} for v in p4.POS for S in D[v]]}
    rows = []
    for v in p4.POS:
        for s, S in enumerate(D[v]):
            tr = S["ix"]["train"]
            for arm in ("A1", "A4", "A7"):
                h = (X.A7(1.0, 1.0, True, VFm.eligible, VFm.leace_map, BlockProbe) if arm == "A7" else FakeArm(arm, *[(1.0, 1.0), (0.5, 3.0)][s])).fit([b[tr] for b in S["B"]], S["yy"][tr], S["A"][tr])
                p = h.predict_proba([b[S["ix"]["test"]] for b in S["B"]])[:, 1]
                rows += [{"arm": arm, "split": S["split"], "position": v, "test": "reversed", "image": i, "p1": q} for i, q in zip(S["test_ids"], p)]
    ref = pd.DataFrame(rows); monkeypatch.setattr(St, "accepted_reference_predictions", lambda ds: {a: ref[ref.arm == a] for a in ("A1", "A4", "A7")})
    a8 = {"choices": [{"dataset": "syn", "split": S8_["split"], "arm": a, "C": 1.0, "lambda": (0.1 if a in ("T3", "T4") else 0.0), "status": "ok"} for S8_ in sets for a in ("T1", "T2", "T3", "T4")]}
    r8 = []
    for S8_ in sets:
        ids8 = np.asarray(S8_["test"]["clean"][3]).astype(str)
        for c in a8["choices"]:
            if c["split"] != S8_["split"]: continue
            h, tf, _ = St.fit8(c["arm"], S8_, c["C"], c["lambda"])
            for v in p4.POS: r8 += [{"split": S8_["split"], "arm": c["arm"], "position": v, "image": i, "p1": q} for i, q in zip(ids8, h.predict_proba(tf(S8_["test"][v][0]))[:, 1])]
    pd.DataFrame(r8).to_csv(p4.PRIV / "a8_predictions_syn.csv.gz", index=False)
    return leg, a7, a8, tmp


def test_p4_frozen_controls_checkpointed_equals_previous(fc_env):
    leg, a7, a8, tmp = fc_env
    leg.EVLOG.clear(); old = leg.frozen_controls("syn", a7, a8); dig_old = [e["digest"] for e in leg.EVLOG]; leg.EVLOG.clear()
    ck = R.Checkpoints("p4_syn", root=tmp / "ck"); p4.EVLOG.clear(); new = p4.frozen_controls("syn", a7, a8, ck); dig_new = [e["digest"] for e in p4.EVLOG]; p4.EVLOG.clear()
    _rows_equal(old, new); assert dig_old == dig_new and len(dig_new) == 4 and len(ck.computed) == 2 * 2 + 2 and not ck.reused
    ck2 = R.Checkpoints("p4_syn", root=tmp / "ck"); again = p4.frozen_controls("syn", a7, a8, ck2); p4.EVLOG.clear()   # resume: every unit reused, no refit
    _rows_equal(old, again); assert len(ck2.reused) == 6 and not ck2.computed


def test_p4_frozen_controls_resume_after_crash(fc_env, monkeypatch):
    leg, a7, a8, tmp = fc_env; p4.EVLOG.clear(); ref = p4.frozen_controls("syn", a7, a8, R.Checkpoints("p4_ref", root=tmp / "ck")); p4.EVLOG.clear()
    calls = {"n": 0}; real = St.fit8
    def crashing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 5: raise KeyboardInterrupt("simulated interruption")       # inside the second split's T-heads unit
        return real(*a, **k)
    monkeypatch.setattr(St, "fit8", crashing)
    with pytest.raises(KeyboardInterrupt): p4.frozen_controls("syn", a7, a8, R.Checkpoints("p4_run", root=tmp / "ck"))
    monkeypatch.setattr(St, "fit8", real); p4.EVLOG.clear()
    ck = R.Checkpoints("p4_run", root=tmp / "ck"); again = p4.frozen_controls("syn", a7, a8, ck); p4.EVLOG.clear()
    assert len(ck.reused) == 5 and len(ck.computed) == 1; _rows_equal(ref, again)

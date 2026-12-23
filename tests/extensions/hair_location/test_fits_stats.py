"""A79: selection sees no test data; signs, wording, over-correction, tables (synthetic data)."""
import json
import numpy as np, pandas as pd, pytest
import hl as H, hl_run as R, hl_report as T
from test_design import cohort
D = cohort(2500, 3)


def design(): return {q: H.main_design(D, tag=q) if q != "source" else H.source_design(D) for q in H.DESIGNS}


X = design(); E = {(q, k, s): e.reset_index(drop=True) for q, x in X.items() for (k, s), e in x.items()}; UNIT = dict(zip(D.image, D.group))


def feats(ids, y, a, seed=0):
    r = np.random.default_rng(seed); F = r.normal(size=(len(ids), 4, 96)); F[:, :, :30] += .35 * np.asarray(y)[:, None, None]; F[:, :, 30:60] += .8 * np.asarray(a)[:, None, None]; return {v: (np.array(ids), (F + .05 * r.normal(size=F.shape)).astype(np.float16)) for v in ("clean", "masked") + H.POSITIONS}


@pytest.fixture(scope="module")
def m(): q = H.lc.cpu_mods(); q.torch.set_num_threads(2); return q


@pytest.fixture()
def private(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "PRIV", tmp_path); monkeypatch.setattr(H, "RES", tmp_path / "res"); monkeypatch.setattr(R, "HEADS", tmp_path / "heads"); z = feats(list(D.image), D.y, D.hair != "free"); (tmp_path / "pd").mkdir()
    for v in z: np.savez(tmp_path / f"pd/{v}.npz", keys=z[v][0], F=z[v][1])
    monkeypatch.setattr(H, "FEATS", {v: [tmp_path / f"pd/{v}.npz"] for v in z}); pd.DataFrame({"image": D.image, "feasible": np.arange(len(D)) % 10 > 0}).to_csv(tmp_path / "place.csv", index=False); return tmp_path


def save(p, E): pd.concat([e.assign(design=q, fold=k, set=s) for (q, k, s), e in E.items()]).to_csv(p / "design.csv", index=False)


def test_shuffled_test_labels_and_hair_labels_change_no_choice(private, m, monkeypatch):
    monkeypatch.setattr(m.St, "CS", (0.3, 3.0)); monkeypatch.setattr(m.St, "LAMS", (0.1,)); monkeypatch.setattr(H.lc, "cpu_mods", lambda: m); out = []; seen = []; old = H.Store.load.__func__; monkeypatch.setattr(H.Store, "load", classmethod(lambda c, v, only=None: (seen.append(set(only)), old(c, v, only))[1])); r = np.random.default_rng(0); test = {i for (q, k, s), e in E.items() if (q, k) == ("main", 0) and s in H.TEST_SETS for i in e.image}
    for j in (0, 1):
        Z = {q: (e.assign(y=r.permutation(e.y), a=r.permutation(e.a)) if j and q[2] in H.TEST_SETS else e) for q, e in E.items()}; save(private, Z); R.select("main", 0, "inside"); f = private / "select_main_0_inside.json"; q = json.load(open(f)); q.pop("seconds"); out.append(json.dumps(q)); f.unlink()
    assert out[0] == out[1] and not any(s & test for s in seen); c = json.loads(out[0])["choices"]; assert set(c) == set(H.ARMS) and c["N1"]["erased_flags"] == [0] == c["M1"]["erased_flags"] and c["T4"]["erased_flags"] == [0, 1] and c["N0"]["erased_flags"] == [] == c["M0"]["erased_flags"]
    n = json.loads(out[0])["originals"]; assert n["T4"]["train"] < n["N0"]["train"] == n["M1"]["train"]


def preds(effect, noise=1.0, seed=0, designs=("main",)):
    """effect(arm, trained, y, a, hair position of the image) -> score shift."""
    r = np.random.default_rng(seed); h = dict(zip(D.image, D.hair)); base = dict(zip(D.image, r.normal(size=len(D)) * noise)); y = dict(zip(D.image, D.y)); out = []
    for q in designs:
        for k in range(5):
            im = sorted({i for s in H.TEST_SETS for i in E[(q, k, s)].image}); e = np.array([base[i] for i in im]); Y = np.array([y[i] for i in im]); G = np.array([h[i] for i in im])
            for t in H.POSITIONS:
                for a in H.ARMS: out.append(pd.DataFrame({"design": q, "fold": k, "trained": t, "arm": a, "image": im, "p1": e + 1.5 * Y + effect(a, t, G)}))
    return pd.concat(out)


ROW = lambda S, q, d="main": next(r for r in S if r["quantity"] == q and r["design"] == d)


def test_signs_of_loss_interaction_and_h2():
    def eff(a, t, G): return 3.0 * (G == t) * {"M0": t == "inside", "M1": 0.3 * (t == "inside")}.get(a, 1.0)     # M0 uses hair only if it was inside in training; M1 much less; N0, N1, T4 at either position
    S, F = R.analyse(preds(eff), E, UNIT, n=400, designs=("main",)); L = lambda q: ROW(S, q)["estimate"]
    assert L("loss of M0, trained with hair inside") > .2 and abs(L("loss of M0, trained with hair outside")) < .1 and L("H1: interaction I of M0") > .2 and L("loss of N0, trained with hair outside") < -.2 and L("H2: M1 - M0, hair inside in training and test") > .1
    a, b, c, d = (L(f"M0, trained {t}, rev_{s}") for t in H.POSITIONS for s in ("outside", "inside")); assert abs(L("H1: interaction I of M0") - ((a - b) - (c - d))) < 1e-12; assert abs(np.mean([r["estimate"] for r in F if r["quantity"] == "I of M0"]) - L("H1: interaction I of M0")) < 1e-12
    assert ROW(S, "H1: interaction I of M0")["n_valid"] == 400 and L("(M0 - N0) with hair outside minus (M0 - N0) with hair inside") > .2


def test_identical_classifiers_have_no_interaction():
    S, _ = R.analyse(preds(lambda a, t, G: 2.0 * (G == "inside")), E, UNIT, n=300, designs=("main",)); r = ROW(S, "H1: interaction I of M0"); assert r["estimate"] == r["lo975"] == r["hi975"] == 0 and abs(ROW(S, "loss of M0, trained with hair inside")["estimate"]) > .05 and ROW(S, "H2: M1 - M0, hair inside in training and test")["estimate"] == 0


def test_every_classifier_is_scored_on_the_same_images():
    P = preds(lambda a, t, G: 0.0); C = R.columns(P, E, "main"); assert len(C) == 5 * 2 * 5 * 5
    for (a, t, k, s), (im, y, _) in C.items(): assert im == tuple(E[("main", k, s)].image) and (y == E[("main", k, s)].y).all()
    miss = P[~((P.arm == "M0") & (P.trained == "inside") & (P.image == E[("main", 0, "rev_inside")].image[0]))]
    with pytest.raises(KeyError): R.columns(miss, E, "main")


def test_wording_and_over_correction():
    r = lambda lo, hi, n=10000: {"lo975": lo, "hi975": hi, "n_valid": n}
    for w in (R.W1, R.W2): assert [R.wording(w, q) for q in (r(.01, .2), r(-.01, .2), r(-.2, -.01))] == list(w)
    assert R.wording(R.W1, r(.01, .2, 9899)).startswith("No verdict") and [R.overcorrects(.75, .72), R.overcorrects(.74, .72), R.overcorrects(.70, .80)] == [True, False, False]


def part_b_data():
    r = np.random.default_rng(0); P, Q = [], []
    for k in range(1, 6):
        im = [f"I{i}" for i in r.choice(900, 300, replace=False)]; y = np.array([int(i[1:]) % 4 == 0 for i in im]).astype(int); s = y * 1.2 + r.normal(size=300)
        for a, b in (("N0", 1.5), ("N1", 0.0)): P.append(pd.DataFrame({"split": k, "arm": a, "image": im, "label": y, "p1": s + b * r.normal(size=300)}))
        Q.append(pd.DataFrame({"split": k, "image": im, "label": y, "p1": s + .01 * r.normal(size=300)}).sample(frac=1, random_state=k))
    return pd.concat(P), pd.concat(Q)


def test_part_b_estimate_and_rule():
    from sklearn.metrics import roc_auc_score; P, Q = part_b_data(); S = R.part_b(P, Q, n=300); q = next(r for r in S if r["quantity"] == "T4 - N1, mean of five splits"); au = lambda d: np.mean([roc_auc_score(g.label, g.p1) for _, g in d.groupby("split")]); assert abs(q["estimate"] - (au(Q) - au(P[P.arm == "N1"]))) < 1e-12 and q["result"] == "erasure alone matched the full model"
    S = R.part_b(P.assign(arm=P.arm.map({"N0": "N1", "N1": "N0"})), Q, n=300); assert next(r for r in S if r["kind"] == "part B")["result"] == "estimate and interval only"


def test_statistics_and_tables_can_be_written_and_repeat(tmp_path, monkeypatch):
    P = preds(lambda a, t, G: 1.0 * (G == t), designs=H.DESIGNS); a, b = part_b_data(); f = lambda: R.plain((lambda z: {"rows": z[0] + R.part_b(a, b, n=200), "per_fold": z[1]})(R.analyse(P, E, UNIT, n=200))); s = json.dumps(f()); assert s == json.dumps(f())
    monkeypatch.setattr(H, "PRIV", tmp_path); monkeypatch.setattr(H, "RES", tmp_path / "r"); (tmp_path / "r").mkdir(); (tmp_path / "stats.json").write_text(s); c = {"C": 1.0, "lambda": 0.1, "val_auroc": .8, "n_failed_candidates": 0}; json.dump({"sets": {"main_0_inside": {"choices": {x: c for x in H.ARMS}}, "cbd_split1": {"choices": {x: c for x in ("N0", "N1")}}}}, open(tmp_path / "r/choices.json", "w"))
    pd.concat([pd.DataFrame([{"design": q, "fold": k, "set": s_, "images": len(e), "melanoma": e.y.sum(), "other": (e.y == 0).sum(), "melanoma_with_hair": 1, "other_with_hair": 1}]) for (q, k, s_), e in E.items()]).to_csv(tmp_path / "r/counts.csv", index=False); H.balance(X["main"], D).assign(design="main").rename(columns={"label": "class"}).to_csv(tmp_path / "r/balance.csv", index=False); pd.DataFrame([{"design": "main", "set": "train_inside", "without_disc_place": 1, "melanoma": 0, "of": 9}]).to_csv(tmp_path / "r/t4_left_out.csv", index=False)
    T.write(); t = (tmp_path / "tables.md").read_text(); T.write(tmp_path / "r"); assert "undefined" not in t and "Primary contrasts" in t and len(pd.read_csv(tmp_path / "r/results.csv")) > 100

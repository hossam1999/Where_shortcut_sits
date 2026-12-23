"""A81: report tables and the registered wording, on PanDerm-L's committed scores standing in for both encoders."""
import copy
import numpy as np, pytest
import el as L, el_report as T, n19_stats


@pytest.fixture(scope="module")
def S():
    """'DL' = PanDerm-L's own scores; 'DINO' = noise."""
    mp = pytest.MonkeyPatch(); mp.setattr(L.disc_draws, "__defaults__", (300,)); mp.setattr(L.hair_draws, "__defaults__", (300,)); out = {}
    for p in L.PARTS: b = L.base(p); r = np.random.default_rng(1); out[p] = L.analyse(p, {"PD": b, "DL": b.copy(), "DINO": b.assign(score=r.random(len(b)))})
    mp.undo(); return n19_stats.plain(out)


def test_same_scores_give_the_same_interaction_and_zero_difference(S):
    for p in L.PARTS: a, b = S[p]["PD"]["rows"][0], S[p]["DL"]["rows"][0]; assert a["estimate"] == b["estimate"] and a["lo9875"] == b["lo9875"]; d = T.get(S, p, "DL", "encoder difference", "I(PanDerm-L) - I"); assert d["estimate"] == d["lo95"] == d["hi95"] == 0; assert S[p]["DINO"]["uninformative"] and not S[p]["PD"]["uninformative"]


def test_tables_hold_all_tests_and_every_row_is_starred(S):
    t = T.tables(S); assert t.count("no verdict") == 4 and "MSKCC" not in t and "DINOv2-L" in t and "DermLIP PanDerm-B" in t and "**uninformative**" in t; r, f = T.frames(S); assert (r.label == "*").all() and (f.label == "*").all()
    for l in t.split("\n"): assert not l.startswith("| ") or l.startswith("| * ") or l.startswith("| Label ")


def test_family_wording(S):
    Z = copy.deepcopy(S); q = lambda p, e, lo: Z[p][e]["rows"][0].update(lo9875=lo, n_valid=10000); [q(p, e, .1) for p in L.PARTS for e in L.ENC]; f = T.family(Z); assert "did not depend" in f["disc"] and "three encoders" in f["hair"]; q("hair", "DL", -.01); f = T.family(Z); assert "did not depend" in f["disc"] and "which encoders" in f["hair"]; q("HIBA", "DINO", 0); assert "limited to" in T.family(Z)["disc"]


def test_publish_strips_the_file_suffix_and_keeps_every_score(tmp_path, monkeypatch):
    """A74's private table names files (.JPG); the committed IDs have no suffix (as in A80's export)."""
    import el_run as R, pandas as pd; monkeypatch.setattr(L, "PRIV", tmp_path); monkeypatch.setattr(L, "PRED", tmp_path / "pred"); r = np.random.default_rng(2); (tmp_path / "scores").mkdir(); (tmp_path / "pred").mkdir(); W = {}
    for p in L.PARTS:
        k = ["fold", "model", "train_condition", "image"] + (["test_condition"] if p == "HIBA" else []); q = L.base(p)[k].drop_duplicates().reset_index(drop=True); q["score"] = r.random(len(q)); W[p] = (k, q.copy()); q["image"] += ".JPG" if p == "HIBA" else ""; q.to_csv(R.raw_file(p, "DL"), index=False)
    R.publish("DL")
    for p in L.PARTS: k, q = W[p]; d = L.load(p, "DL").merge(q, on=k, how="left"); assert len(d) == len(L.base(p)) and np.allclose(d.score_x, d.score_y, atol=1e-12)

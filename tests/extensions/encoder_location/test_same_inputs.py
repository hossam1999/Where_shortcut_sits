"""A81: only the encoder changes.  Rows, sets, groups and labels are A74's and A79's; the committed files reproduce PanDerm-L."""
import json
import numpy as np, pandas as pd, pytest
import el as L
private = pytest.mark.skipif(not (L.HIBA / "table.csv").exists() or not (L.H.PRIV / "design.csv").exists(), reason="private files of A74 / A79 are not here")


def fake(part, seed=0, const=None): b = L.base(part); r = np.random.default_rng(seed); k = ["fold", "model", "train_condition", "image"] + (["test_condition"] if part == "HIBA" else []); P = b[k].drop_duplicates().reset_index(drop=True); P["score"] = r.random(len(P)) if const is None else const; return b, P


@private
def test_every_reused_file_and_script_has_its_frozen_hash(): assert len(L.inventory()) >= 20


@private
def test_committed_rows_are_the_private_sets():
    """HIBA: images, labels and folds of A74's table; hair: every test set of A79's main design, image by image."""
    _, d = L.hiba_table(); b = L.base("HIBA")
    for _, q in b.groupby(["model", "test_condition"]): assert dict(zip(q.image, zip(q.fold, q.label))) == dict(zip(d.image.str.replace(r"\.\w+$", "", regex=True) if "." not in q.image.iloc[0] else d.image, zip(d.fold, d.y)))
    e = L.main_design(); h, _ = L.hair_frames(L.base("hair")); assert {k[:2] for k in h} == {(a, t) for a in L.ARMS for t in L.H.POSITIONS}
    for (a, t, k, s), (im, y, _) in h.items(): q = e[(e.fold == k) & (e.set == s)]; assert dict(zip(im, y)) == dict(zip(q.image, q.y)) and len(im) == len(q)


def test_no_mskcc_anywhere(): assert L.PARTS == ("HIBA", "hair") and not any("MSKCC" in str(v) for v in (L.BASE, L.PLACE))


@pytest.mark.parametrize("part", L.PARTS)
def test_public_file_changes_only_score_study_and_model(part):
    b, P = fake(part); d = L.public(part, "DINO", P); k = [c for c in b.columns if c not in ("score", "study", "model")]; assert (d[k].astype(str).to_numpy() == b[k].astype(str).to_numpy()).all() and list(d.columns) == list(b.columns) and set(d.study) == {"A81"} and all(x.startswith("DINOv2-L, ") for x in d.model.unique())
    with pytest.raises(AssertionError): L.public(part, "DINO", P.iloc[1:])


def test_panderm_l_is_reproduced(): r = L.reproduce(); assert set(r) == {"HIBA", "hair"} and max(abs(x["difference"]) for q in r.values() for x in q.values()) <= 1e-9


def test_blocks_are_the_registered_ones():
    s = open(L.lc.REP / "final/dlsame.py").read(); assert L.ENC["DL"]["blocks"] == (8, 9, 11) and "assert BLOCKS == (8, 9, 11)" in s and L.ENC["DINO"]["blocks"] == (15, 18, 21) == __import__("ast").literal_eval([l for l in open(L.lc.REP / "final/pdfeat.py") if l.startswith("LAYERS")][0].split("=")[1].strip()) and L.LEVEL == 98.75

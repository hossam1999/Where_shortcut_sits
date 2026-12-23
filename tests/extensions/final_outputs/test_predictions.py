"""A80 Part 1: the column whitelist and the committed prediction files."""
import json
import numpy as np, pandas as pd, pytest
import fo, fo_bcn


def good(**k): return pd.DataFrame({"image": ["ISIC_0000001", "ISIC_0000002_downsampled"], "study": "A74", "fold": [0, 1], "model": "T4", "train_condition": "x", "test_condition": "y", "label": [0, 1], "score": [.1, .9], "group": [0, 1], **k})


def test_whitelist_accepts_only_allowed_columns():
    fo.check_table(good())
    for c in ("patient_id", "age_approx", "sex", "anatom_site_general", "file", "lesion_id", "marked"):
        with pytest.raises(ValueError): fo.check_table(good(**{c: "x"}))
    for c in ("image", "label", "score", "study"):
        with pytest.raises(ValueError): fo.check_table(good().drop(columns=c))


@pytest.mark.parametrize("k", [{"image": ["/workspace/ISIC_0000001.JPG", "ISIC_0000002"]}, {"image": ["IP_0000001", "ISIC_0000002"]}, {"group": ["IP_1", "IP_2"]}, {"label": [0, 2]}, {"score": [np.nan, .2]}, {"model": "/data/T4"}, {"train_condition": "IP_123"}])
def test_whitelist_rejects_values(k):
    with pytest.raises(ValueError): fo.check_table(good(**k))


def test_anonymous_numbers_keep_the_sort_order():
    g = ["IP_9", "IP_1", "ISIC_3", "IP_1"]; m = fo.anonymous(g); assert m == {"IP_1": 0, "IP_9": 1, "ISIC_3": 2}


def test_gzip_is_deterministic(tmp_path): assert fo.write_gz(good(), tmp_path / "a.csv.gz") == fo.write_gz(good(), tmp_path / "b.csv.gz")


def test_committed_files_match_manifest_and_whitelist():
    M = json.load(open(fo.PRED / "manifest.json"))["files"]; V = fo.PRED / "validation/manifest.json"; M.update(json.load(open(V))["files"] if V.exists() else {}); nine = json.load(open(fo.PRED / "A80_nine_class/manifest.json"))["files"]; M.update(nine); assert {str(p.relative_to(fo.PRED)) for p in fo.PRED.glob("*/*.csv.gz")} == set(M); assert sum(q["bytes"] for q in M.values()) < fo.MAX_ALL
    for f, q in M.items(): assert fo.sha(fo.PRED / f) == q["sha256"]; d = (fo_bcn.check_nine if f in nine else fo.check_table)(pd.read_csv(fo.PRED / f, dtype={"image": str})); assert len(d) == q["rows"] and d.study.nunique() == 1


def test_readme_rule_for_marked_images():
    """The disc assignment follows from ID and label: with it the unmarked images have the same score in every version, and the marked ones do not."""
    from wtss.synthetic import presence_vector
    for ds in ("HIBA", "MSKCC"):
        d = pd.read_csv(fo.PRED / f"A74_loc_confirm/{ds}.csv.gz"); d = d[d.model == "T4"]; a, b = (d[d.test_condition == f"disc {v}"].reset_index(drop=True) for v in ("inside", "outside")); m = presence_vector([i + ".JPG" for i in a.image], a.label.tolist(), 0, "test_rev")
        assert (a.image == b.image).all() and (a.score[~m] == b.score[~m]).all() and (a.score[m] != b.score[m]).mean() > .99

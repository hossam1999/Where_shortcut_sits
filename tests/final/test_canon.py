"""canon.py: corrected HAM rows used exclusively; unaffected rows kept; unavailable contrasts marked; unique active keys (synthetic fixture)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/replication/final"))
import canon

ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]; CON = ["A4 - A3", "A3 - A2", "A2 - A0", "A4 - A5", "A4 - A6", "A1 - A0"]


def _abl(bench, val, arms=ARMS, con=CON, label="reported"):
    rows = []
    for p in ("inside", "outside"):
        for t in ("reversed", "clean"):
            rows += [{"benchmark": bench, "position": p, "test": t, "metric": "auroc", "kind": "arm", "arm": a, "value": val, "label": label} for a in arms]
            rows += [{"benchmark": bench, "position": p, "test": t, "metric": "auroc", "kind": "contrast", "arm": c, "value": val, "label": label} for c in con]
    return pd.DataFrame(rows)


def _inter(bench, val, label="reported"):
    return pd.DataFrame([{"benchmark": bench, "arm": a, "quantity": q, "metric": "auroc", "value": val, "label": label} for a in ("A1", "A4") for q in ("out", "in", "interaction")])


@pytest.fixture
def tree(tmp_path):
    r, c = tmp_path / "ablation_rows", tmp_path / "complete_rows"; r.mkdir(); c.mkdir()
    _abl("PAD", 0.5).to_csv(r / "pad.csv", index=False); _inter("PAD", 0.5).to_csv(r / "pad_interaction.csv", index=False)
    _abl("HAM10000 loc", 0.1).to_csv(r / "ham.csv", index=False); _inter("HAM10000 loc", 0.1).to_csv(r / "ham_interaction.csv", index=False)
    _abl("HAM10000 loc", 0.9, arms=["A1", "A3", "A4", "A6"], con=["A4 - A3", "A4 - A6", "A1 - A0"], label=canon.CORRECTED).to_csv(r / "ham_am16.csv", index=False)
    _inter("HAM10000 loc", 0.9, canon.CORRECTED).to_csv(r / "ham_am16_interaction.csv", index=False)
    pd.DataFrame([{"benchmark": "x"}]).to_csv(r / "pad_am12.csv", index=False)
    pd.DataFrame([{"benchmark": f"HAM {p}", "comparator": "probe", "metric": "auroc", "split": "s", "vF_img_PD": 0.1, "label": "reported"} for p in "ab"]).to_csv(c / "loc_ham.csv", index=False)
    pd.DataFrame([{"benchmark": f"HAM {p}", "comparator": "probe", "metric": "auroc", "split": "s", "vF_img_PD": 0.9, "label": canon.CORRECTED} for p in "ab"]).to_csv(c / "loc_ham_am16.csv", index=False)
    pd.DataFrame([{"benchmark": "PAD", "comparator": "probe", "metric": "auroc", "split": "s", "vF_img_PD": 0.5}]).to_csv(c / "loc_pad.csv", index=False)
    return r, c, tmp_path / "canonical"


def test_corrected_rows_exclusive(tree):
    r, c, o = tree; A, I, C = canon.build(r, c, o)
    h = A[A.benchmark == "HAM10000 loc"]
    for a in ("A1", "A3", "A4", "A6", "A4 - A3", "A4 - A6", "A1 - A0"): assert (h[h.arm == a].value == 0.9).all() and len(h[h.arm == a]) == 4
    for a in ("A0", "A2", "A5", "A2 - A0"): assert (h[h.arm == a].value == 0.1).all() and len(h[h.arm == a]) == 4
    for a in ("A3 - A2", "A4 - A5"): assert h[h.arm == a].value.isna().all() and h[h.arm == a].label.str.startswith("unavailable").all()
    assert (I[I.benchmark == "HAM10000 loc"].value == 0.9).all() and len(I[I.benchmark == "HAM10000 loc"]) == 6
    assert (C[C.benchmark.str.startswith("HAM")].vF_img_PD == 0.9).all() and len(C) == 3
    s = pd.read_csv(o / "superseded_ham.csv"); assert (s.label == canon.SUPERSEDED).all() and set(s.table) == {"complete_rows/loc_ham.csv", "ablation_rows/ham.csv", "ablation_rows/ham_interaction.csv"}
    assert len(A) == 2 * 4 * 13                                                     # am12 file ignored; no duplicates


def test_duplicate_active_key_refused(tree):
    r, c, o = tree; _abl("PAD", 0.5).to_csv(r / "pad_copy.csv", index=False)
    with pytest.raises(AssertionError, match="duplicate"): canon.build(r, c, o, write=False)


def test_unplaced_corrected_row_refused(tree):
    r, c, o = tree; n = pd.read_csv(r / "ham_am16.csv"); n.loc[0, "arm"] = "A9"; n.to_csv(r / "ham_am16.csv", index=False)
    with pytest.raises(AssertionError): canon.build(r, c, o, write=False)

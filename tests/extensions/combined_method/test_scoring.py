"""A84: verdict of section 5, tests' pass rules and the committed columns, on made-up numbers."""
import numpy as np, pandas as pd, pytest
import cm_score as S


def frame(p=("pass",) * 4, bad=0, n=9): return pd.DataFrame([{"test": f"P{i+1}", "set": "x", "quantity": "q", "result": r} for i, r in enumerate(p)] + [{"test": "no loss", "set": f"s{i}", "quantity": "T5 - T4", "result": "fail" if i < bad else "pass"} for i in range(n)] + [{"test": np.nan, "set": "x", "quantity": "other", "result": np.nan}])


def test_verdict_follows_section_5():
    v = lambda *a, **k: S.verdict(frame(*a, **k)); assert v()["row_of_section_5"] == "1 and 2" and "better than reweighting" in v()["wording"]; assert v(("pass", "pass", "fail", "pass"))["row_of_section_5"] == "1" and "reweighting" not in v(("pass", "pass", "fail", "pass"))["wording"]
    assert v(("pass", "fail", "pass", "pass"))["row_of_section_5"] == "3" and "P2" in v(("pass", "fail", "pass", "pass"))["wording"]; assert v(bad=1)["row_of_section_5"] == "3" and "s0" in v(bad=1)["wording"]; assert v(("fail", "fail", "pass", "pass"))["row_of_section_5"] == "4"; assert v(n=8)["row_of_section_5"] == "3"
    assert v(("no verdict (too few valid draws)", "pass", "pass", "pass"))["row_of_section_5"] == "3"


def test_pass_rules():
    r = np.random.default_rng(0); d = r.normal(.1, .04, 10_000); a = S.row("1", "s", "primary", "q", .1, d, primary="P1"); assert a["result"] == ("pass" if np.percentile(d, .625) > 0 else "fail") and a["lo9875"] < a["lo95"]; assert S.row("1", "s", "primary", "q", .1, r.normal(.1, .06, 10_000), primary="P1")["result"] == "fail"
    assert S.row("3", "s", "no loss", "q", 0, r.normal(0, .004, 10_000), loss=True)["result"] == "pass" and S.row("3", "s", "no loss", "q", 0, r.normal(0, .006, 10_000), loss=True)["result"] == "fail"; d[:101] = np.nan; assert S.row("1", "s", "primary", "q", .1, d, primary="P1")["result"].startswith("no verdict")


def test_pad_images_are_numbered_and_columns_are_limited():
    d = pd.DataFrame({"image": ["PAT_1_2_3.png", "PAT_9_8_7.png", "PAT_1_2_3.png"], "study": "A84", "split": 0, "model": "T5", "train_condition": "a", "test_condition": "b", "label": [0, 1, 0], "score": [.1, .2, .3]}); q = S.number_images(d, None); assert not q.image.str.contains("PAT").any() and q.image[0] == q.image[2] != q.image[1]; S.check(q, True)
    with pytest.raises(ValueError): S.check(d)
    with pytest.raises(ValueError): S.check(q.assign(patient_id=1), True)


def test_winner_table():
    import cm_report as C; r = lambda k, q, e, **o: {"part": "1", "set": "s", "kind": k, "quantity": q, "measure": "AUROC", "estimate": e, "lo95": -1, "hi95": 1, **o}
    w = C.winners(pd.DataFrame([r("value", f"{a}, mean", e) for a, e in (("T5", .8), ("T4", .7), ("RW-all", .82), ("T4-bal", .9), ("CPT", .6))] + [r("contrast", "T5 - RW-all, mean", -.02, lo95=-.05, hi95=.01), r("value", "T5, location loss (outside - inside)", 0)]))
    assert len(w) == 1; q = w.iloc[0]; assert q.winner == "RW-all" and abs(q.T5_minus_best_comparator + .02) < 1e-12 and q.lo95 == -.05 and q.best_other_method == "CPT" and q.T4 == .7

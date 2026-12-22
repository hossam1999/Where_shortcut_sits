"""Freeze, scoring and analysis.  Synthetic predictions only."""
import json, re, numpy as np, pandas as pd, pytest
from sklearn.metrics import roc_auc_score
import cp_core as C, cp_score as S


def fake(shift_t4=1.0, shift_cpt=1.0, n=120, pool=200, seed=0):
    r = np.random.default_rng(seed); ids = np.array([f"i{j}" for j in range(pool)]); lab = (r.random(pool) < .3).astype(int); P, T = [], []
    for k in C.SPLITS:
        q = r.choice(pool, n, replace=False); y = lab[q]; T.append(pd.DataFrame({"split": k, "image": ids[q], "label": y, "p1": 1 / (1 + np.exp(-(r.normal(size=n) + shift_t4 * y)))}))
        for v in ("P", "C") if k == 5 else ("P",):
            for s in C.SEEDS:
                for ver in S.CKPT: P.append(pd.DataFrame({"variant": v, "split": k, "seed": s, "version": ver, "image": ids[q], "label": y, "logit_difference": r.normal(size=n) + shift_cpt * y}))
    return pd.concat(P), pd.concat(T).sample(frac=1, random_state=1)            # T4 rows in another order: they must be matched by image


def rows(a): return {r["quantity"]: r for r in a["rows"]}


def test_point_estimates_average_seeds_then_splits_and_never_predictions():
    P, T = fake(); R = rows(S.analyse(P, T, True, n=200)); f = lambda k, s: (lambda g: roc_auc_score(g.label, g.logit_difference))(P[(P.variant == "P") & (P.version == "best") & (P.split == k) & (P.seed == s)])
    c = np.mean([np.mean([f(k, s) for s in C.SEEDS]) for k in C.SPLITS]); t = np.mean([roc_auc_score(g.label, g.p1) for _, g in T.groupby("split")]); assert R["CPT, five splits"]["estimate"] == pytest.approx(c, abs=1e-12) and R["T4, five splits"]["estimate"] == pytest.approx(t, abs=1e-12) and R["T4 - CPT, five splits"]["estimate"] == pytest.approx(t - c, abs=1e-12)
    g = P[(P.variant == "P") & (P.version == "best")]; m = np.mean([roc_auc_score(q.groupby("image").label.first(), q.groupby("image").logit_difference.mean()) for _, q in g.groupby("split")]); assert abs(m - c) > 1e-3
    assert R["T4 - CPT without split 2"]["estimate"] == pytest.approx(np.mean([R[f"T4 - CPT, split {k}"]["estimate"] for k in (1, 3, 4, 5)]), abs=1e-12)


def test_interval_equals_t4b_own_paired_bootstrap():
    P, T = fake(.8, .5, seed=3); B = S.bench(); fo = []
    for k in C.SPLITS: g = [P[(P.variant == "P") & (P.version == "best") & (P.split == k) & (P.seed == s)] for s in C.SEEDS]; t = T[T.split == k].set_index("image").loc[g[0].image]; fo.append((g[0].image.to_numpy(), g[0].label.to_numpy(), t.p1.to_numpy(), np.column_stack([q.logit_difference for q in g])))
    e = B.cbd_eval(fo, B=600, expected=120); R = rows(S.analyse(P, T, True, n=600, seed=B.SEED))["T4 - CPT, five splits"]; assert e["delta"] == pytest.approx(R["estimate"], abs=1e-12) and np.allclose(e["ci95"], [R["lo95"], R["hi95"]], atol=1e-12) and e["valid"] == R["n_valid"]


def test_signs_and_repeatability():
    P, T = fake(2.5, .2); a = S.analyse(P, T, True, n=300); r = rows(a)["T4 - CPT, five splits"]; assert r["lo95"] > 0 and a == S.analyse(P, T, True, n=300); P, T = fake(.2, 2.5); assert rows(S.analyse(P, T, True, n=300))["T4 - CPT, five splits"]["hi95"] < 0


def test_unavailable_t4_gives_point_estimates_only():
    P, T = fake(); a = S.analyse(P, T, False, n=200); assert not a["t4_accepted"]
    for q, r in rows(a).items(): assert ("lo95" in r) == ("T4" not in q and "at 0.5" != r["kind"]), q


def test_registered_wording():
    w = S.wording; assert w(True, True, .01, .1, 10000, .05) == "T4 exceeded our reproduction of CPT on identical images" and w(True, True, -.1, -.01, 10000, -.05) == "Our reproduction of CPT exceeded T4" and w(True, True, -.01, .1, 10000, .05) == "T4 and our reproduction of CPT were not separated (point difference +0.050)"
    assert all(w(False, a, lo, hi, 10000, 0) == "CPT was not reproduced" for a in (True, False) for lo, hi in ((.1, .2), (-.1, .1), (-.2, -.1))) and "unavailable" in w(True, False, None, None, 0, .05) and w(True, True, .01, .1, 9899, .05).startswith("No verdict")


def test_gate_limits():
    P, T = fake(); g = rows(S.analyse(P, T, True, n=50))["CPT (variant P), split 5"]; assert g["result"] == ("passed" if abs(g["estimate"] - .649) <= .05 else "failed") and g["strict"] == ("passed" if abs(g["estimate"] - .649) <= .03 else "failed")


def test_decisions_at_half(): r = S.at_half([1, 1, 1, 0, 0], [.2, -.1, 3, -.5, .5], 0.0); assert r["sensitivity"] == pytest.approx(2 / 3) and r["specificity"] == .5 and r["balanced_accuracy"] == pytest.approx(7 / 12)


def test_label_or_row_mismatch_is_refused():
    P, T = fake(); Q = T.copy(); Q.iloc[0, Q.columns.get_loc("label")] = 1 - Q.label.iloc[0]
    with pytest.raises(AssertionError): S.analyse(P, Q, True, n=10)
    with pytest.raises(KeyError): S.analyse(P, T.iloc[1:], True, n=10)


def test_marker_is_written_once(tmp_path):
    S.start(tmp_path / "scored/a.started")
    with pytest.raises(FileExistsError): S.start(tmp_path / "scored/a.started")


def test_hue_factors_are_fixed_and_bounded(): a = S.hue_factors(1, 618); assert (a == S.hue_factors(1, 618)).all() and np.abs(a).max() <= .2 and np.ptp(a) > .35 and not (a == S.hue_factors(2, 618)).any()


def test_runs_and_the_only_reader_of_the_sealed_tables():
    assert len(S.RUNS) == len(set(S.RUNS)) == 18 and sum(k == 5 for _, k, _ in S.RUNS) == 6; d = C.ROOT / "scripts/replication/extensions/cpt"
    for f in ("cp_core.py", "cp_train.py", "cp_t4.py"): assert "sealed_test" not in (d / f).read_text()
    assert not re.search(r"read_csv\([^)]*sealed", (d / "cp_data.py").read_text())


def test_reloading_a_checkpoint_restores_the_trained_tensors(tmp_path):
    import torch, cp_train as T
    a = C.PromptedViT(0); [p.data.add_(.1) for p in a.trainable()]; T.atomic({"val_auroc": .5, "params": [p.detach().clone() for p in a.trainable()]}, tmp_path / "b.pt"); m = C.PromptedViT(3); S.load_run(m, tmp_path / "b.pt"); assert all(torch.equal(p, q) for p, q in zip(m.trainable(), a.trainable()))

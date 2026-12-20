"""X2 CBDebug audit (read-only diagnostic; no fit, no new arm): label orientation, class mapping, feature / row alignment, grouped splits
and the natural-artifact (trap-set) flags behind the X2-A vs T2 / T4 gap.  Uses saved predictions (X2 preds_disc_cbd, X1 preds_p1b_cbd),
the P1B CBDebug split builder and the trap-set tables.  Output: results/extensions/x2/x2_cbd_audit.csv / .json (aggregates only)."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "x1_followup"), str(HERE.parent / "a7_a8_pad")]
sys.argv = ["x1.py", "x2_cbd_audit"]
import x1, numpy as np, pandas as pd                                                # noqa: E402
import run as R                                                                    # noqa: E402
from sklearn.metrics import roc_auc_score                                           # noqa: E402
RES2 = R.ROOT / "results/extensions/x2"; PRIV2 = Path("/workspace/data/extensions/x2")


def main():
    import data as Dt, stages as St, ablate, vf as VFm
    D16 = Dt.p16_data(); ARTS = list(D16.ARTS); raw = St.a8_raw_splits("cbd"); sets = St.a8_sets("cbd", raw)
    sx = json.load(open(PRIV2 / "preds_disc_cbd.json")); zx = np.load(PRIV2 / "preds_disc_cbd.npz"); kx = [tuple(k) for k in sx["keys"]]
    fs, Ps, IVs, _ = x1.load_P("p1b_cbd"); rows, summ = [], {"artifacts": ARTS}
    for j, (Sr, S) in enumerate(zip(raw, sets)):
        k = j + 1; te = pd.read_csv(ablate.CBD / f"split{k}_test.csv"); tr = pd.read_csv(ablate.CBD / f"split{k}_train.csv")
        te["iid"] = [D16.image_id(x) for x in te.image]; tr["iid"] = [D16.image_id(x) for x in tr.image]
        ids_te = np.asarray(S["test"]["clean"][3]).astype(str); y_te = np.asarray(S["test"]["clean"][1]); g_te = np.asarray(S["test"]["clean"][2]).astype(str)
        T = te.set_index("iid").loc[ids_te]; ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str); TR = tr.set_index("iid").loc[ids_tr]; y_tr = np.asarray(Sr["y"])[Sr["tr"]]
        r = {"split": S["split"], "n_train": len(ids_tr), "n_test": len(ids_te),
             "label_1_string": sorted(set(T.label_string[T.label == 1])), "label_0_string": sorted(set(T.label_string[T.label == 0])),
             "test_labels_match_table": bool((T.label.to_numpy() == y_te).all()), "train_labels_match_table": bool((TR.label.to_numpy() == y_tr).all()),
             "train_pos_rate": float(y_tr.mean()), "test_pos_rate": float(y_te.mean()),
             "groups_are_image_ids": bool((g_te == ids_te).all()), "train_test_image_overlap": len(set(ids_tr) & set(ids_te)),
             "x2_rows_match_p1b": bool((zx[f"f{j}|y"] == y_te).all() and (zx[f"f{j}|g"].astype(str) == g_te).all() and (fs[j][0] == y_te).all()),
             "train_nat_flags_equal_table": bool((S["trip"][4][:S["n_orig"], 1:] == (TR[ARTS].to_numpy() > 0.5).astype(int)).all()),
             "test_nat_flags_in_model_inputs": "none (inference receives W only; test flags are zero in the A8 table)"}
        A = S["trip"][4]; used = VFm.eligible(A, S["trip"][1]); r["T2_T4_erased_flag_columns"] = [(["presence"] + ARTS)[u] for u in used]
        for a in ARTS:                                                              # trap: P(artifact | malignant) - P(artifact | benign), train vs test
            ftr = (TR[a].to_numpy() > 0.5); fte = (T[a].to_numpy() > 0.5)
            r[f"{a}|train_diff"] = float(ftr[y_tr == 1].mean() - ftr[y_tr == 0].mean()); r[f"{a}|test_diff"] = float(fte[y_te == 1].mean() - fte[y_te == 0].mean())
        n_art = (T[ARTS].to_numpy() > 0.5).sum(1); r["test_auroc_of_artifact_count"] = float(roc_auc_score(y_te, n_art))
        ntr = (TR[ARTS].to_numpy() > 0.5).sum(1); r["train_auroc_of_artifact_count"] = float(roc_auc_score(y_tr, ntr))
        preds = {m: zx[f"k{kx.index((m, 'inside', 'clean'))}|f{j}"] for m in ("C2", "presence", "X2")}
        preds.update({x1.SAVED_C.get(a, a): Ps[(a, "inside", "clean")][j] for a in ("C0", "C1", "C3", "C4", "C5", "C6")})
        for m, p in preds.items():
            r[f"{m}|clean_auroc"] = float(roc_auc_score(y_te, p)); r[f"{m}|spearman_vs_artifact_count"] = float(pd.Series(p).corr(pd.Series(n_art), method="spearman"))
            st = []
            for c in np.unique(n_art):                                              # within artifact-count strata (>= 20 images, both classes)
                m_ = n_art == c
                if m_.sum() >= 20 and 0 < y_te[m_].mean() < 1: st.append((m_.sum(), roc_auc_score(y_te[m_], p[m_])))
            r[f"{m}|within_stratum_auroc"] = float(np.average([a for _, a in st], weights=[n for n, _ in st])) if st else np.nan
        rows.append(r); print(r["split"], r["T2_T4_erased_flag_columns"], {m: round(r[f"{m}|clean_auroc"], 3) for m in preds}, flush=True)
    d = pd.DataFrame(rows); d.to_csv(RES2 / "x2_cbd_audit.csv", index=False); print(d.T.to_string())


if __name__ == "__main__":
    main()

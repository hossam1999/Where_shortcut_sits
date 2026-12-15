"""E0 (P0) checks before any fit (PREREGISTRATION_V7L_P1.md): manifest, lesion overlaps, class counts per fold, flag counts per
class x fold and eligibility, feature alignment and hashes, and an evaluator table recomputing P26's probe numbers on the released
split (their metrics.py macro vs weighted AUROC / AUPR, W-F1, BACC). Writes results/v7l_p1/e0_checks.{json,md} and
e0_manifest.csv.gz. Exit code 1 on any failed check.
The released-split probe refit on the new LP features is R0's one scoring on the released split (reused by E1, never refitted)."""
import hashlib, json, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score, classification_report
import common as C

SPLITS = ["released"] + [f"rs{k}" for k in range(5)]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def evaluator(y, P):
    """Their metrics.py (get_eval_metrics as called by their linear probe: AUROC ovo macro, AUPR macro, W-F1 from
    classification_report, BACC) beside the weighted (paper-matching) and macro one-vs-rest variants."""
    pr = P.argmax(1); Yh = np.eye(C.K)[y]; ps = Yh.sum(0) > 0
    return {"their_wf1": classification_report(y, pr, output_dict=True, zero_division=0)["weighted avg"]["f1-score"],
            "their_bacc": balanced_accuracy_score(y, pr), "their_auroc_ovo_macro": roc_auc_score(y, P, multi_class="ovo", average="macro"),
            "their_aupr_macro": average_precision_score(y, P, average="macro"),
            "wf1": f1_score(y, pr, average="weighted"), "auroc_ovr_weighted": roc_auc_score(Yh[:, ps], P[:, ps], average="weighted"),
            "auroc_ovr_macro": roc_auc_score(Yh[:, ps], P[:, ps], average="macro"), "aupr_weighted": average_precision_score(Yh[:, ps], P[:, ps], average="weighted")}


def main():
    df = C.load_df(); fo = C.fold_ids(df); A, miss = C.flags(df); Y = df.label.to_numpy(); out = {"checks": {}}; ok = True
    # manifest
    man = df[["image", "isic_id", "lesion_id", "diagnosis", "label", "binary_label", "split"]].rename(columns={"split": "released"}).copy(); man["fold"] = fo
    for k in range(5):
        idx = C.split_idx(df, fo, f"rs{k}"); col = np.empty(len(df), object)
        for s, i in idx.items(): col[i] = s
        man[f"rs{k}"] = col
    man.to_csv(C.RES / "e0_manifest.csv.gz", index=False)
    # lesion overlaps, class counts, flag counts / eligibility
    ov, cc, fc, el = {}, [], [], {}
    for sp in SPLITS:
        idx = C.split_idx(df, fo, sp); les = {s: set(df.lesion_id.iloc[i]) for s, i in idx.items()}
        ov[sp] = {"lesions_train&test": len(les["train"] & les["test"]), "lesions_train&val": len(les["train"] & les["val"]),
                  "lesions_val&test": len(les["val"] & les["test"]),
                  "test_images_lesion_in_train": int(df.lesion_id.iloc[idx["test"]].isin(les["train"]).sum()),
                  "n": {s: len(i) for s, i in idx.items()}}
        for s, i in idx.items():
            cc.append({"split": sp, "set": s, **{f"class_{c}": int((Y[i] == c).sum()) for c in range(C.K)}, "n": len(i)})
            for j, f in enumerate(C.FLAGS):
                fc.append({"split": sp, "set": s, "flag": f, **{f"class_{c}_with": int(((A[i, j] == 1) & (Y[i] == c)).sum()) for c in range(C.K)},
                           **{f"class_{c}_without": int(((A[i, j] == 0) & (Y[i] == c)).sum()) for c in range(C.K)}})
        el[sp] = [C.FLAGS[j] for j in C.eligible(A[idx["train"]], Y[idx["train"]])]
    ok_ov = all(ov[f"rs{k}"][x] == 0 for k in range(5) for x in ("lesions_train&test", "lesions_train&val", "lesions_val&test")) and ov["released"]["test_images_lesion_in_train"] == 1123
    out["checks"]["lesion_overlaps"] = ok_ov; ok &= ok_ov
    out["lesion_overlaps"] = ov; out["flags_eligible_train"] = el; out["flags_missing_images"] = int(miss.sum())
    pd.DataFrame(cc).to_csv(C.RES / "e0_class_counts.csv", index=False); pd.DataFrame(fc).to_csv(C.RES / "e0_flag_counts.csv", index=False)
    ok_n = len(df) == 12413 and df.image.is_unique; out["checks"]["n_images_12413_unique"] = bool(ok_n); ok &= ok_n
    # features: alignment (rows = bcn20000.csv order) and hashes
    fh = {}
    for f in sorted(C.FE.glob("*.npy")):
        a = np.load(f, mmap_mode="r"); fh[f.name] = {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": sha(f), "finite": bool(np.isfinite(np.asarray(a, np.float32)).all())}
    order = pd.Series(df.image); order.to_csv(C.FE / "feature_order.csv", index=False)
    fh["feature_order.csv"] = {"sha256": sha(C.FE / "feature_order.csv"), "n": len(order)}
    out["features"] = fh
    ok_f = fh.get("lp.npy", {}).get("shape") == [12413, 1024] and fh.get("v7.npy", {}).get("shape") == [12413, 4096] and all(v.get("finite", True) for v in fh.values())
    out["checks"]["features_aligned_finite"] = bool(ok_f); ok &= ok_f
    # evaluator table: (a) P26's saved probe predictions (their linear_eval.py output), (b) R0 refitted on the new LP features
    te = pd.read_csv(C.ROOT / "results/replication/panderm/test_index.csv")
    lp26 = pd.read_csv(C.ROOT / "results/replication/panderm/lp/bcn20000.csv").set_index("filename").loc[te.image]
    P26 = lp26[[f"probability_class_{k}" for k in range(9)]].to_numpy(); y = te.label.to_numpy()
    idx = C.split_idx(df, fo, "released"); assert (df.image.to_numpy()[idx["test"]] == te.image.to_numpy()).all()
    Lp = np.load(C.FE / "lp.npy"); Pr = C.probe(Lp[idx["train"]], Y[idx["train"]], {"test": Lp[idx["test"]]})["test"]
    pd.DataFrame({"image": te.image, "fold": "released_test", "lesion_id": df.lesion_id.to_numpy()[idx["test"]], "label": y,
                  **{f"p{k}": Pr[:, k] for k in range(9)}}).to_csv(C.RES / "e1_released_R0_scores.csv.gz", index=False)
    ev = pd.DataFrame([{"source": "P26 saved predictions (their linear_eval.py)", **evaluator(y, P26)},
                       {"source": "R0 refitted on the new LP features (this machine)", **evaluator(y, Pr)}])
    ev.to_csv(C.RES / "e0_evaluator.csv", index=False)
    ref = {"their_wf1": 0.767, "their_auroc_ovo_macro": 0.956, "their_bacc": 0.647, "their_aupr_macro": 0.751, "auroc_ovr_weighted": 0.951, "aupr_weighted": 0.842}
    out["evaluator_reference_P26_README"] = ref
    ok_e = all(abs(ev.iloc[0][k] - v) < 0.0015 for k, v in ref.items())
    out["checks"]["evaluator_reproduces_P26_saved"] = bool(ok_e); ok &= ok_e
    d = {k: float(ev.iloc[1][k] - ev.iloc[0][k]) for k in ref}; out["refit_minus_P26"] = d; out["refit_max_abs_prob_diff_vs_P26"] = float(np.abs(Pr - P26).max())
    ok_r = all(abs(v) <= 0.01 for v in d.values()); out["checks"]["refit_probe_within_0.01_of_P26"] = bool(ok_r); ok &= ok_r
    out["all_passed"] = bool(ok); json.dump(out, open(C.RES / "e0_checks.json", "w"), indent=1, default=str)
    md = ["# E0 checks (before any P1 fit)", "", f"**All passed: {ok}**", "", "| check | passed |", "|---|---|"] + [f"| {k} | {v} |" for k, v in out["checks"].items()]
    md += ["", "## Lesion overlaps", "", "| split | n train / val / test | lesions train∩test | train∩val | val∩test | test images whose lesion is in train |", "|---|---|---|---|---|---|"]
    md += [f"| {s} | {o['n']['train']} / {o['n']['val']} / {o['n']['test']} | {o['lesions_train&test']} | {o['lesions_train&val']} | {o['lesions_val&test']} | {o['test_images_lesion_in_train']} |" for s, o in ov.items()]
    md += ["", "## Flags passing the ≥ 3 rule (training set)", "", "| split | flags |", "|---|---|"] + [f"| {s} | {', '.join(v) or 'none'} |" for s, v in el.items()]
    md += ["", f"Images without an ISIC 2019 artifact-flag row (set to 0, as P26): {out['flags_missing_images']}", "",
           "## Evaluator table (released test, 1,242 images)", "", ev.round(4).to_markdown(index=False), "",
           f"P26 README: W-F1 0.767, AUROC (their ovo macro) 0.956, BACC 0.647, AUPR (their macro) 0.751 / weighted 0.842, weighted AUROC 0.951. "
           f"Refit − P26: {', '.join(f'{k} {v:+.4f}' for k, v in d.items())}; max |Δp| = {out['refit_max_abs_prob_diff_vs_P26']:.4f}.", "",
           "## Feature files", "", "| file | shape | dtype | SHA-256 |", "|---|---|---|---|"]
    md += [f"| {k} | {v.get('shape', v.get('n'))} | {v.get('dtype', '')} | `{v['sha256']}` |" for k, v in fh.items()]
    md += ["", "Class counts per set: `e0_class_counts.csv`; flag counts per class × set: `e0_flag_counts.csv`; manifest: `e0_manifest.csv.gz`."]
    open(C.RES / "e0_checks.md", "w").write("\n".join(md) + "\n"); print("\n".join(md)); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

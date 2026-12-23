"""A83, descriptive, ADDED AFTER SCORING: could a method do well on the reversed trap tests by using the artifacts themselves?  No image model is fitted, changed or scored; only the artifact labels are read.
For every split: image overlap of the sets, and the reversed-test AUROC of a logistic model on the artifact labels alone, fitted on the training set, on the training set with RW-all's weights, and on the validation set (which LLR-hair uses).
0.5 = the artifacts give nothing; below 0.5 = the training link, which misleads in the test; above 0.5 = the test's own link.
AUROC ignores size: score_sd is the spread (standard deviation, log-odds) of the artifact model's scores in the test; near 0 the artifacts carry no weight, whatever the AUROC.   -> artifact_check.csv"""
import os, sys; os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fc as L; import hl_run as H; N = L.N
ART = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]


def main():
    from sklearn.linear_model import LogisticRegression
    m = L.lc.cpu_mods(); out = []
    for b, t in (("ISIC 2018", .5), ("ISIC 2019, bias 1", N.THR)):
        for k in range(1, 6):
            s = {q: pd.read_csv(H.CBD / f"split{k}_{q}.csv" if b == "ISIC 2018" else N.TRAPS / f"{q}_bias_1_{k}.csv") for q in ("train", "val", "test")}; A = {q: (d[ART] > t).to_numpy(int) for q, d in s.items()}; Y = {q: d.label.to_numpy(int) for q, d in s.items()}; I = {q: set(d.image.map(lambda i: Path(str(i)).stem)) for q, d in s.items()}
            g = lambda q, w=None: LogisticRegression(C=1.0, max_iter=1000).fit(A[q], Y[q], w).decision_function(A["test"]); f = lambda q, w=None: L.bin_auc(Y["test"], g(q, w)); w, _ = L.rw_all(m, A["train"], Y["train"]); hair = [A[q][Y[q] == c, 1].mean() for q in s for c in (1, 0)]
            out.append({"label": "*", "benchmark": b, "split": k, "images_shared_by_any_two_sets": len(I["train"] & I["val"]) + len(I["train"] & I["test"]) + len(I["val"] & I["test"]), "auroc_fitted_on_training": f("train"), "auroc_fitted_on_training_with_rw_all_weights": f("train", w), "auroc_fitted_on_validation": f("val"), "score_sd_training": g("train").std(), "score_sd_training_with_rw_all_weights": g("train", w).std(), "score_sd_validation": g("val").std(), **dict(zip(("hair_rate_train_melanoma", "hair_rate_train_other", "hair_rate_val_melanoma", "hair_rate_val_other", "hair_rate_test_melanoma", "hair_rate_test_other"), hair))})
    d = pd.DataFrame(out); d.to_csv(L.RES / "artifact_check.csv", index=False); print(d.round(3).to_string()); print(d.groupby("benchmark").mean(numeric_only=True).round(3).T.to_string())


if __name__ == "__main__": main()

"""Post-hoc check (*): does A74's MSKCC location interaction depend on the released label being skin cancer, not melanoma?
Frozen A74 scores (results/predictions/A74_loc_confirm/MSKCC.csv.gz) are re-scored on subsets of test images. Nothing is fitted.
Diagnosis: ISIC public metadata snapshot https://isic-archive.s3.amazonaws.com/snapshots/ISIC_metadata.parquet
    python by_diagnosis.py ISIC_metadata.parquet"""
import sys, hashlib; from pathlib import Path; import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[4]; OUT = ROOT / "results/extensions/mskcc_diagnosis_20261223"; B = 10000; SEED = 20261223
m = pd.read_parquet(sys.argv[1]).set_index("isic_id"); p = pd.read_csv(ROOT / "results/predictions/A74_loc_confirm/MSKCC.csv.gz")
j = p.drop_duplicates("image").set_index("image")[["label", "fold", "group"]].join(m[[f"diagnosis_{i}" for i in range(1, 6)]])
text = j[[f"diagnosis_{i}" for i in range(1, 6)]].apply(lambda r: "; ".join(x for x in r if isinstance(x, str)), axis=1)
j["kind"] = np.select([text.str.contains("(Melanoma)", regex=False), text.str.contains("Basal cell carcinoma"), text.str.contains("Squamous cell carcinoma")], ["melanoma", "basal cell carcinoma", "squamous cell carcinoma"], "other or not listed")


def auc(y, x, w):
    o = np.argsort(x, kind="mergesort"); x, y, w = x[o], y[o], w[:, o]; cp, cq = np.cumsum(w * y, 1), np.cumsum(w * (1 - y), 1); a = np.r_[0, np.flatnonzero(np.diff(x)) + 1]; b = np.r_[a[1:], len(x)] - 1
    lp, lq = (np.where(a > 0, c[:, a - 1], 0) for c in (cp, cq)); return ((cp[:, b] - lp) * (lq + cq[:, b]) / 2).sum(1) / (cp[:, -1] * cq[:, -1])


rng = np.random.default_rng(SEED); G = np.sort(j.group.unique()); W = np.vstack([np.ones(len(G)), rng.multinomial(len(G), np.ones(len(G)) / len(G), size=B)]).astype(np.float32); at = pd.Series(range(len(G)), index=G)
mis = (j.label == 0) & j.kind.ne("other or not listed"); neg = (j.label == 0) & ~mis; rows = []
SETS = {"all images, as registered": pd.Series(True, j.index), "positives: melanoma only": (j.label == 0) | ((j.label == 1) & (j.kind == "melanoma")), "positives: melanoma only; negatives without malignant diagnosis": neg | ((j.label == 1) & (j.kind == "melanoma")),
        "positives: basal and squamous cell carcinoma only": (j.label == 0) | ((j.label == 1) & j.kind.isin(["basal cell carcinoma", "squamous cell carcinoma"])), "all positives; negatives without malignant diagnosis": neg | (j.label == 1)}
for name, keep in SETS.items():
    q = p[p.image.isin(j.index[keep])]; A = {(a, v): np.mean([auc(f.label.to_numpy(float), f.score.to_numpy(), W[:, at[f.group].to_numpy()].astype(float)) for _, f in g.groupby("fold")], 0) for (a, v), g in q.groupby(["model", "test_condition"]) if a in ("A1-in", "A1-out", "T4") and v in ("disc outside", "disc inside")}
    L = {a: A[a, "disc outside"] - A[a, "disc inside"] for a in ("A1-in", "A1-out", "T4")}
    for k, x in {"interaction": L["A1-in"] - L["A1-out"], "loss A1-in": L["A1-in"], "loss A1-out": L["A1-out"], "loss T4": L["T4"], **{f"AUROC {a}, {v}": A[a, v] for a, v in A}}.items():
        z = np.quantile(x[1:], [.025, .975, .0125, .9875]); rows.append(dict(label="*", test_images=name, images=int(keep.sum()), positives=int(j.label[keep].sum()), quantity=k, estimate=x[0], lo95=z[0], hi95=z[1], lo975=z[2], hi975=z[3]))
r = pd.DataFrame(rows); r.to_csv(OUT / "results.csv", index=False); pd.crosstab(j.kind, j.label).rename(columns={0: "label 0", 1: "label 1"}).to_csv(OUT / "counts.csv")
(OUT / "README.md").write_text("# MSKCC location interaction by diagnosis (post hoc, *)\n\nMade by `scripts/replication/extensions/mskcc_diagnosis/by_diagnosis.py` after A74 was known. A74's frozen scores on subsets of its test images; the classifiers are unchanged and were trained with the released label. Groups resampled, 10,000 draws, mean of five folds.\n\nDiagnosis from ISIC's public metadata snapshot, sha256 `" + hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() + "`. `counts.csv`: diagnosis by released label; melanoma includes in situ.\n")
print((OUT / "counts.csv").read_text()); print(r[~r.quantity.str.startswith("AUROC A1-out")].round(4).to_string())

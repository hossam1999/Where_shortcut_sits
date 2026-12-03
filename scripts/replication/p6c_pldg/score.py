"""P6c scorer (A63-P6c): one trained model (best-validation checkpoint) on one CSV of images; per-image P(malignant) saved.
As P6b's p6b_pldg_score.py: MelanomaDataset (Resize 224, ImageNet normalisation), batch 128, the algorithm rebuilt with 5
domains from the checkpoint's hparams. AUROC = sklearn roc_auc_score on P(malignant) (= their compute_isic_metrics_binary AUC).

    PYTHONPATH=<pldg> python score.py --ckpt <run>/p6c.pkl --csv <file.csv> --imfolder <plain mirror> --out <scores.csv.gz> --tag <name>
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from domainbed import algorithms, datasets
from domainbed.lib.fast_data_loader import FastDataLoader
import p6c_algo  # noqa: F401


def score(ckpt, csv, imfolder):
    c = torch.load(ckpt, map_location="cpu")
    alg = algorithms.get_algorithm_class(c["args"]["algorithm"])(c["model_input_shape"], c["model_num_classes"], 5, c["model_hparams"])
    alg.load_state_dict(c["model_dict"]); alg.to("cuda").eval()
    df = pd.read_csv(csv)
    # a SEQUENTIAL loader: their FastDataLoader samples in random order (their eval_indomain stays correct because it collects the
    # labels from the same batches, but per-image scores must follow the CSV's row order; P6b's scorer did the same)
    ld = torch.utils.data.DataLoader(datasets.MelanomaDataset(df=df, imfolder=imfolder), batch_size=128, shuffle=False, num_workers=16)
    ps, ys = [], []
    with torch.no_grad():
        for x, y in ld:
            ps.append(torch.softmax(alg.predict(x.cuda()), 1)[:, 1].cpu()); ys.append(y)
    p = torch.cat(ps).numpy()
    assert (torch.cat(ys).numpy() == df.label.values).all(), "scores not aligned with the CSV rows"
    return df, p, float(roc_auc_score(df.label.values, p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "csv", "imfolder", "out", "tag"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists: a set is never scored twice")
    df, p, auc = score(a.ckpt, a.csv, a.imfolder)
    pd.DataFrame({"image": df.image, "label": df.label, "score": p, "set": a.tag}).to_csv(a.out, index=False)
    print(json.dumps({"tag": a.tag, "n": len(df), "auroc": auc}))

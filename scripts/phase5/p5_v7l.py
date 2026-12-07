"""Evaluate the DINOv2 adaptation of v7L against archived Phase 5 ISNet scores."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch

from p5_analyze import ENVS, TESTS, load_p5_run

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/replication/arm_v3"))

from armv3 import CS, D4, mask_image
from armv4 import leace
from armv7 import ring_zoom
from fastlr import FastLR
from wtss import paths
from wtss.backbones import load_dino
from wtss.replication_stats import holm, paired_bootstrap


@torch.inference_mode()
def extract(cache, ids):
    # Keep v7L's 224-px input and D4 averaging on ultrasound.
    size = 224
    backend = load_dino(size, "cuda")
    features = []
    for start in range(0, len(ids), 32):
        batch = [cache.get(image_id) for image_id in ids[start:start + 32]]
        views = (
            [Image.fromarray(mask_image(image, roi)) for image, roi, _ in batch],
            [ring_zoom(image, roi) for image, roi, _ in batch],
        )
        pooled = []
        for view in views:
            inputs = torch.stack([
                backend.preprocess(image.resize((size, size), Image.BICUBIC))
                for image in view
            ]).cuda()
            vectors = []
            for transform in D4:
                layers = backend.model.get_intermediate_layers(
                    transform(inputs), n=4, return_class_token=True
                )
                vectors.extend(
                    torch.cat((cls, patches.mean(dim=1)), dim=1)
                    for patches, cls in layers
                )
            pooled.append(torch.stack(vectors).mean(dim=0).cpu().numpy())
        features.append(np.concatenate(pooled, axis=1))
        if start % 256 == 0 or start + 32 >= len(ids):
            print(f"Features {min(start + 32, len(ids))}/{len(ids)}", flush=True)
    return pd.DataFrame(np.concatenate(features), index=ids)


def fit(features, env):
    x = {name: features.loc[rows.image_id].to_numpy() for name, rows in env.items()}
    train = env["train_corr"]
    val = env["val_clean"]
    cells = train.groupby(["y", "a"]).size()
    erase = len(cells) == 4 and cells.min() >= 3
    if erase:
        project = leace(x["train_corr"], train.y.to_numpy(), train[["a"]].to_numpy())
        x = {name: project(values) for name, values in x.items()}
    mean, scale = x["train_corr"].mean(axis=0), x["train_corr"].std(axis=0) + 1e-6
    x = {name: (values - mean) / scale for name, values in x.items()}
    candidates = []
    for c in CS:
        head = FastLR(c, wpow=1.0).fit(x["train_corr"], train.y.to_numpy())
        auc = roc_auc_score(val.y, head.predict_proba(x["val_clean"])[:, 1])
        candidates.append((auc, c, head))
    auc, c, head = max(candidates, key=lambda row: row[0])
    return {test: head.predict_proba(x[test])[:, 1] for test in TESTS}, {
        "C": c, "val_clean_auroc": auc, "leace_used": erase
    }


def main():
    envs, cache = load_p5_run().thyroid()
    folds = {(trap, fold): {env: envs[trap, 42, fold, env] for env in ENVS}
             for trap in ("trapA", "trapB") for fold in range(3)}
    archived = pd.read_csv(ROOT / "results/replication/phase5/analysis/scores.csv.gz")
    baseline = archived[archived.method == "ISNet"].set_index(
        ["trap", "fold", "test", "image_id"], verify_integrity=True
    )
    for (trap, fold), env in folds.items():
        for test in TESTS:
            ref = baseline.loc[(trap, fold, test)].sort_index()
            rows = env[test].set_index("image_id").sort_index()
            pd.testing.assert_series_equal(rows.y, ref.y, check_dtype=False)
    print("All 18 test environments match the archived ISNet image IDs and labels", flush=True)
    ids = sorted({image_id for env in folds.values() for rows in env.values()
                  for image_id in rows.image_id})
    feature_file = paths.DATA / "phase5_dino224_v7l.pkl"
    if feature_file.exists():
        features = pd.read_pickle(feature_file)
        if features.index.tolist() != ids:
            raise ValueError("Feature cache does not match the Phase 5 image IDs")
    else:
        features = extract(cache, ids)
        features.to_pickle(feature_file.with_suffix(".partial"))
        feature_file.with_suffix(".partial").replace(feature_file)
    out = paths.RESULTS / "replication/phase5/v7l"
    out.mkdir(parents=True, exist_ok=True)
    scores, choices = [], []
    for (trap, fold), env in folds.items():
        predictions, choice = fit(features, env)
        choices.append({"trap": trap, "fold": fold, **choice})
        print(choices[-1], flush=True)
        for test, values in predictions.items():
            rows = env[test]
            ref = baseline.loc[(trap, fold, test)].loc[rows.image_id]
            scores.append(pd.DataFrame({
                "trap": trap, "fold": fold, "test": test, "image_id": rows.image_id,
                "y": rows.y, "v7l": values, "isnet": ref.score.to_numpy(),
            }))
    scores = pd.concat(scores, ignore_index=True)
    scores.to_csv(out / "scores.csv.gz", index=False)
    pd.DataFrame(choices).to_csv(out / "selection.csv", index=False)
    comparisons = []
    for (trap, test), rows in scores.groupby(["trap", "test"], sort=False):
        pairs = {fold: (g.image_id.tolist(), g.y.to_numpy(), g.v7l.to_numpy(), g.isnet.to_numpy())
                 for fold, g in rows.groupby("fold")}
        result = paired_bootstrap(pairs, "auroc")
        comparisons.append({"trap": trap, "test": test, **result})
    comparisons = pd.DataFrame(comparisons)
    primary = comparisons.test == "test_rev"
    comparisons.loc[primary, "p_holm_reversed"] = holm(
        comparisons.loc[primary, "p_boot_two_sided"].tolist()
    )
    comparisons.to_csv(out / "comparison.csv", index=False)
    print(comparisons.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

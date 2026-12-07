"""Use each Phase 5 fold's ISNet DenseNet-121 as v7L's frozen encoder."""
import argparse

import numpy as np
import pandas as pd
from PIL import Image
import torch

from p5_v7l import ROOT, ENVS, TESTS, D4, fit, holm, load_p5_run, mask_image, paired_bootstrap, paths, ring_zoom
from wtss.experiments.phase5 import make_isnet


@torch.inference_mode()
def extract(model, cache, ids):
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    output = []
    pooled = []
    hook = model.DenseNet.classifier.register_forward_pre_hook(lambda _, x: pooled.append(x[0]))
    try:
        for start in range(0, len(ids), 64):
            data = [cache.get(name) for name in ids[start:start + 64]]
            views = (
                [Image.fromarray(mask_image(image, roi)) for image, roi, _ in data],
                [ring_zoom(image, roi) for image, roi, _ in data],
            )
            features = []
            for view in views:
                pixels = np.stack([np.asarray(image.resize((224, 224), Image.BICUBIC)) for image in view])
                x = torch.from_numpy(pixels).cuda().permute(0, 3, 1, 2).float() / 255
                x = (x - mean) / std
                pooled.clear()
                for transform in D4:
                    model(transform(x))
                features.append(torch.stack(pooled).mean(dim=0).cpu().numpy())
            output.append(np.concatenate(features, axis=1))
    finally:
        hook.remove()
    return pd.DataFrame(np.concatenate(output), index=ids)


def run(trap, fold):
    envs, cache = load_p5_run().thyroid()
    env = {name: envs[trap, 42, fold, name] for name in ENVS}
    directory = paths.DATA / "phase5" / f"{trap}_f{fold}" / "isnet"
    model = make_isnet(False)
    model.load_state_dict(torch.load(directory / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    model.heat = False
    ids = sorted({name for rows in env.values() for name in rows.image_id})
    features = extract(model, cache, ids)
    predictions, settings = fit(features, env)
    baseline = pd.read_csv(directory / "preds.csv.gz").set_index(["env", "image_id"])
    archived = pd.read_csv(ROOT / "results/replication/phase5/analysis/scores.csv.gz")
    archived = archived[(archived.method == "ISNet") & (archived.trap == trap) & (archived.fold == fold)]
    archived = archived.set_index(["test", "image_id"])
    scores = []
    for test in TESTS:
        rows = env[test]
        paired = baseline.loc[test].loc[rows.image_id]
        old = archived.loc[test].reindex(rows.image_id)
        np.testing.assert_array_equal(rows.y, paired.y)
        np.testing.assert_array_equal(rows.y, old.y)
        scores.append(pd.DataFrame({
            "trap": trap, "fold": fold, "test": test, "image_id": rows.image_id, "y": rows.y,
            "v7l": predictions[test], "isnet": paired.prob.to_numpy(), "archived_isnet": old.score.to_numpy(),
        }))
    pd.concat(scores).to_csv(directory / "v7l_paired_scores.csv.gz", index=False)
    pd.DataFrame([settings]).to_csv(directory / "v7l_selection.csv", index=False)


def summarize():
    scores = pd.concat([
        pd.read_csv(paths.DATA / "phase5" / f"{trap}_f{fold}" / "isnet/v7l_paired_scores.csv.gz")
        for trap in ("trapA", "trapB") for fold in range(3)
    ])
    comparisons = []
    for (trap, test), rows in scores.groupby(["trap", "test"]):
        seeds = {fold: (g.image_id.tolist(), g.y.to_numpy(), g.v7l.to_numpy(), g.isnet.to_numpy())
                 for fold, g in rows.groupby("fold")}
        comparisons.append({"trap": trap, "test": test, **paired_bootstrap(seeds, "auroc")})
    result = pd.DataFrame(comparisons)
    primary = result.test == "test_rev"
    result.loc[primary, "p_holm_reversed"] = holm(result.loc[primary, "p_boot_two_sided"].tolist())
    out = paths.RESULTS / "replication/phase5/v7l_isnet"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "comparison.csv", index=False)
    scores.to_csv(out / "scores.csv.gz", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trap", choices=("trapA", "trapB"))
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.trap is None or args.fold is None:
        parser.error("--trap and --fold are required for a single fold")
    else:
        run(args.trap, args.fold)

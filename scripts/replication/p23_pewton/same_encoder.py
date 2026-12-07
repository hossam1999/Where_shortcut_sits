"""Pewton v7L with the recreated realistic-DCA InceptionResNetV2 for each seed."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3")]
from armv3 import D4, mask_image
from armv7 import ring_zoom
import armv7l
from wtss.replication_stats import paired_bootstrap, holm
from v7l import W, RES, L, _mod


def store_checkpoint(model, directory, key):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.pt"
    torch.save({name: value.cpu() for name, value in model.state_dict().items()}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


@torch.inference_mode()
def encode(model, images, masks):
    views = [
        [mask_image(im, roi) for im, roi in zip(images, masks)],
        [np.asarray(ring_zoom(im, roi).resize((224, 224), Image.BILINEAR))
         for im, roi in zip(images, masks)],
    ]
    pooled = []
    for view in views:
        x = torch.from_numpy(np.stack(view)).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = [model.forward_head(model.forward_features(t(x)), pre_logits=True).float()
                        for t in D4]
        pooled.append((sum(features) / len(features)).cpu().numpy())
    return np.concatenate(pooled, axis=1)


def run(mode, seed, directory):
    import timm
    from train import keras_init

    own = mode == "realistic"
    arms = _mod("arms")
    if own:
        table = pd.read_csv(W / "arms_table.csv")
        render = lambda row, disc: np.asarray(Image.open(row.path).convert("RGB"))
        ref_file = f"realistic_seed{seed}_test.csv.gz"
    else:
        loc = _mod("location")
        info = pd.read_pickle(L / "location.pkl")
        table, places = info["T"], info["place"]
        render = lambda row, disc: loc.render(
            W / "img224" / row.img_name, places[row.img_name][mode], disc and row.present
        )
        ref_file = f"competitor_{mode}_seed{seed}.csv.gz"
    masks = arms.masks(table)
    model = timm.create_model("inception_resnet_v2", pretrained=False, num_classes=2)
    keras_init(model)
    model.load_state_dict(torch.load(directory / f"{mode}_seed{seed}.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    splits = {name: table[table.part == name].reset_index(drop=True) for name in ("train", "val", "test")}
    if not own:
        splits["clean"] = splits["test"]
    outputs = {}
    for name, frame in splits.items():
        batches = []
        for start in range(0, len(frame), 48):
            records = list(frame.iloc[start:start + 48].itertuples())
            batches.append(encode(model, [render(row, name != "clean") for row in records],
                                  [masks[row.img_name] for row in records]))
        outputs[name] = np.concatenate(batches)
        print(mode, seed, name, outputs[name].shape, flush=True)
    train = splits["train"]
    flag = train[["dca" if own else "present"]].to_numpy()
    preds, choice = armv7l.fit(outputs, {name: frame.y.to_numpy() for name, frame in splits.items()}, flag)
    test = splits["test"]
    rebuilt = pd.read_csv(directory / ref_file).drop_duplicates(["img_name", "csv"])
    rebuilt = rebuilt.set_index(["img_name", "csv"], verify_integrity=True)
    ref = rebuilt.loc[list(zip(test.img_name, test.csv))]
    baseline_y = 1 - ref.y.to_numpy() if own else ref.y.to_numpy()
    np.testing.assert_array_equal(test.y, baseline_y)
    out = test[["img_name", "csv", "y"]].assign(
        v7l=preds["test"][:, 1], theirs=ref.p_mel.to_numpy(), C=choice["C"], eraser=choice["eraser"]
    )
    if not own:
        out["v7l_clean"] = preds["clean"][:, 1]
        out["theirs_clean"] = ref.p_mel_clean.to_numpy()
    out = out.assign(seed=seed, setting=mode)
    scores_path = directory / f"scores_{mode}_seed{seed}.csv.gz"
    temporary = directory / f"scores_{mode}_seed{seed}.partial.csv.gz"
    out.to_csv(temporary, index=False)
    temporary.replace(scores_path)
    if os.environ.get("WTSS_P23_DISCARD_REBUILT", "1") == "1":
        (directory / f"{mode}_seed{seed}.pt").unlink()


def summarize(directory, destination):
    destination.mkdir(parents=True, exist_ok=True)
    scores, comparisons = [], []
    for mode in ("realistic", "outside", "inside"):
        data = pd.concat([pd.read_csv(directory / f"scores_{mode}_seed{s}.csv.gz") for s in range(5)])
        scores.append(data)
        tests = {"all": data, "large": data[data.csv.str.contains("large")]} if mode == "realistic" else {"reversed": data, "clean": data}
        for test, subset in tests.items():
            suffix = "_clean" if test == "clean" else ""
            pairs = {seed: (rows.img_name.tolist(), rows.y.to_numpy(),
                            rows["v7l" + suffix].to_numpy(), rows["theirs" + suffix].to_numpy())
                     for seed, rows in subset.groupby("seed")}
            for metric in ("auroc", "accuracy", "macro_f1"):
                values = pairs if metric == "auroc" else {
                    seed: (ids, y, np.c_[1 - ours, ours], np.c_[1 - theirs, theirs])
                    for seed, (ids, y, ours, theirs) in pairs.items()
                }
                comparisons.append({"setting": mode, "test": test, **paired_bootstrap(values, metric)})
    frame = pd.DataFrame(comparisons)
    frame["p_holm"] = frame.groupby("metric").p_boot_two_sided.transform(lambda p: holm(p.tolist()))
    frame.to_csv(destination / "comparison.csv", index=False)
    pd.concat(scores).to_csv(destination / "scores.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=("realistic", "outside", "inside", "summarize"))
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("WTSS_P23_REBUILT", "/dev/shm/wtss-p23-matched")))
    args = parser.parse_args()
    if args.setting == "summarize":
        summarize(args.work_dir, RES / "v7l_inceptionresnetv2")
    else:
        run(args.setting, args.seed, args.work_dir)

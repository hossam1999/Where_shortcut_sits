"""Rebuild EPVT and use its own prompted representation in the two v7L views."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision

from p6_location import E, K, L, ROOT, TS, _cache, _masks, render
from armv3 import D4, mask_image
from armv7 import ring_zoom
import armv7l
from wtss.replication_stats import holm, paired_bootstrap

FLAGS = ("dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches", "vasc")
WORK = Path(os.environ.get("WTSS_EPVT_V7L_CACHE", "/dev/shm/wtss-epvt-matched"))
SETTINGS = ("1", "0.9", "outside", "inside")


class OfficialImages:
    """Open one ZIP handle per loader process to keep random accesses independent."""

    def __init__(self, archive):
        self.path = archive
        with ZipFile(archive) as file:
            self.names = {Path(name).stem.removesuffix("_downsampled"): name
                          for name in file.namelist() if name.lower().endswith(".jpg")}
        self.file = None
        self.pid = None

    def open(self, path):
        if self.pid != os.getpid():
            if self.file is not None:
                self.file.close()
            self.file, self.pid = ZipFile(self.path), os.getpid()
        with self.file.open(self.names[Path(path).stem]) as data:
            return Image.open(data).convert("RGB")


def dataset(setting, archive):
    images, pos = _cache()
    if setting in ("inside", "outside"):
        spec = pd.read_pickle(L / "location.pkl")
        return f"1_{K}", L, lambda image, disc: render(images, pos, spec, image, setting, disc), spec

    if not archive:
        raise ValueError("Original ISIC 2019 ZIP required for own-test EPVT training")
    source = OfficialImages(archive)
    train = pd.read_csv(TS / f"train_bias_{setting}_1.csv")
    folder = WORK / "epvt/isic2019_plain"
    folder.mkdir(parents=True, exist_ok=True)
    for name in train.image:
        if name not in source.names:
            raise KeyError(name)
        (folder / f"{name}.jpg").touch()
    subprocess.run([
        sys.executable, str(ROOT / "scripts/replication/p6_epvt_group.py"),
        "--bias", setting, "--split", "1",
    ], env={**os.environ, "WTSS_DATA": str(WORK)}, check=True)
    return f"{setting}_1", WORK, lambda image, disc: source.open(image), None


@torch.inference_mode()
def extract(algorithm, names, rois, load):
    feats = []
    trans = torchvision.transforms.functional
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    captured = []
    hook = algorithm.classifier.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        for offset in range(0, len(names), 32):
            ids = names[offset:offset + 32]
            ims = [np.asarray(load(name).resize((224, 224), Image.BILINEAR)) for name in ids]
            views = (
                [Image.fromarray(mask_image(im, rois[name])) for im, name in zip(ims, ids)],
                [ring_zoom(im, rois[name]).resize((224, 224), Image.BICUBIC) for im, name in zip(ims, ids)],
            )
            output = []
            for view in views:
                x = torch.stack([trans.normalize(trans.to_tensor(im), mean, std) for im in view]).cuda()
                reps = []
                for variant in D4:
                    captured.clear()
                    algorithm.predict(variant(x))
                    reps.append(captured[-1].float())
                output.append(torch.stack(reps).mean(0).cpu().numpy())
            feats.append(np.concatenate(output, axis=1))
    finally:
        hook.remove()
    return np.concatenate(feats)


def run(setting, seed, archive):
    from sklearn.metrics import roc_auc_score

    split, data, load, spec = dataset(setting, archive)
    work = WORK / f"{setting}_seed{seed}"
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, E)
    os.chdir(E)
    os.environ.update({
        "EPVT_GRAD_CKPT": "1", "EPVT_PATIENCE": "22", "WANDB_MODE": "disabled",
        "EPVT_EVAL_ROOT": f"{TS}/", "EPVT_IMFOLDER": f"{data}/epvt/isic2019_plain/",
        "EPVT_ROOT": f"{data}/epvt/", "EPVT_SPLIT": split,
    })
    from domainbed import algorithms, datasets

    class Images(torchvision.datasets.ImageFolder):
        def __init__(self, root, transform=None, **kwargs):
            super().__init__(root, transform=transform,
                             loader=lambda path: load(Path(path).stem, True),
                             is_valid_file=lambda path: path.endswith(".jpg"))

    datasets.ImageFolder = Images
    eval_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)), torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def get_row(self, index):
        row = self.df.iloc[index]
        return eval_transform(load(row.image, True)), row.label

    datasets.MelanomaDataset.__getitem__ = get_row
    counts = json.loads((data / f"epvt/bias{split}/counts.json").read_text())["per_domain"]
    steps = 100 * int(min(count / 26 for count in counts.values())) + 1
    ram = {}
    original_save = torch.save

    def save(obj, path, *args, **kwargs):
        name = Path(path).name
        if name == "epvt.pkl":
            ram["best"] = {**obj, "model_dict": {k: v.detach().cpu().clone() for k, v in obj["model_dict"].items()}}
        elif not name.endswith(".pkl"):
            original_save(obj, path, *args, **kwargs)

    original_argv, original_out, original_err = sys.argv, sys.stdout, sys.stderr
    try:
        torch.save = save
        sys.argv = [
            "train_epvt", "--data_dir", f"{data}/epvt/bias{split}/", "--steps", str(steps),
            "--dataset", "SKIN", "--test_env", "0", "--algorithm", "DoPrompt_group_decompose",
            "--output_dir", str(work), "--hparams",
            '{"lr":5e-6,"lr_classifier":5e-5,"batch_size":26,"wd_classifier":1e-5,"prompt_dim":10}',
            "--exp", "epvt", "--seed", str(seed),
        ]
        runpy.run_module("domainbed.scripts.train_epvt", run_name="__main__")
    finally:
        torch.save, sys.argv, sys.stdout, sys.stderr = original_save, original_argv, original_out, original_err
    checkpoint = ram["best"]
    algorithm = algorithms.get_algorithm_class(checkpoint["args"]["algorithm"])(
        checkpoint["model_input_shape"], checkpoint["model_num_classes"], 5, checkpoint["model_hparams"]
    )
    algorithm.load_state_dict(checkpoint["model_dict"])
    algorithm.cuda().eval()
    frames = {name: pd.read_csv(TS / f"{name}_bias_{split}.csv") for name in ("train", "val", "test")}
    labels = {name: frame.label.to_numpy() for name, frame in frames.items()}
    if spec is None:
        images, pos = _cache()
        rois = _masks(sorted({i for frame in frames.values() for i in frame.image}), images, pos)
    else:
        rois = {name: np.unpackbits(mask)[:224 * 224].reshape(224, 224) for name, mask in spec["masks"].items()}
    x = {name: extract(algorithm, frame.image.tolist(), rois, lambda i: load(i, True))
         for name, frame in frames.items()}
    flags = (frames["train"][list(FLAGS)] > 0.6).to_numpy()
    if spec is not None:
        x["clean"] = extract(algorithm, frames["test"].image.tolist(), rois, lambda i: load(i, False))
        flags = np.column_stack([[spec["present"][i] for i in frames["train"].image], flags])
    pred, selection = armv7l.fit(x, labels, flags)
    scores = []
    for test in (("reversed", "clean") if spec is not None else ("own",)):
        key = "clean" if test == "clean" else "test"
        ours = pred[key][:, 1]
        baseline = []
        names = frames["test"].image.tolist()
        with torch.inference_mode():
            for offset in range(0, len(names), 128):
                batch = torch.stack([eval_transform(load(i, test != "clean")) for i in names[offset:offset + 128]])
                out = algorithm.predict(batch.cuda()).float().cpu()
                baseline.append((out[:, 1] - out[:, 0]).numpy())
        theirs = np.concatenate(baseline)
        scores.append(pd.DataFrame({"image": names, "label": labels["test"], "seed": seed,
                                    "setting": setting, "test": test, "v7l": ours, "epvt": theirs}))
        print(setting, seed, test, roc_auc_score(labels["test"], ours), roc_auc_score(labels["test"], theirs), flush=True)
    pd.concat(scores).to_csv(work / "paired_scores.csv.gz", index=False)
    (work / "selection.json").write_text(json.dumps(selection, indent=2))


def summarize():
    scores = pd.concat([pd.read_csv(WORK / f"{setting}_seed{seed}/paired_scores.csv.gz")
                        for setting in SETTINGS for seed in range(5)])
    rows = []
    for (setting, test), data in scores.groupby(["setting", "test"]):
        pairs = {seed: (g.image.tolist(), g.label.to_numpy(), g.v7l.to_numpy(), g.epvt.to_numpy())
                 for seed, g in data.groupby("seed")}
        rows.append({"setting": setting, "test": test, **paired_bootstrap(pairs, "auroc")})
    table = pd.DataFrame(rows)
    primary = table.test != "clean"
    table.loc[primary, "p_holm"] = holm(table.loc[primary, "p_boot_two_sided"].tolist())
    out = ROOT / "results/replication/epvt/v7l_epvt"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "scores.csv.gz", index=False)
    table.to_csv(out / "comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=(*SETTINGS, "summarize"))
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.setting == "summarize":
        summarize()
    else:
        run(args.setting, args.seed, args.archive)

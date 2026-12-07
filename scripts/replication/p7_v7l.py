"""v7L on the registered P7 ResNet-18 benchmark. Set P7_WORK and P7_UPSTREAM."""
import ast
import io
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SHARED = Path("/workspace/data/shared")
P15 = Path("/workspace/data/p15_apdg/isic")
WORK = Path(os.environ.get("P7_WORK", "/dev/shm/wtss-p7"))
UPSTREAM = Path(os.environ.get("P7_UPSTREAM", "/tmp/wtss-p7-upstream"))
BASE = ROOT / "results/replication/rrclarc/p7"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3")]


def benchmark():
    table = pd.read_csv(WORK / "ground_truth.csv")
    table["id"] = table.image.str.replace("_downsampled", "", regex=False)
    table = table.drop_duplicates("id", keep="last").reset_index(drop=True)
    classes = table.columns[1:-1]
    y = table[classes].to_numpy().argmax(axis=1)
    rng = np.random.default_rng(0)
    all_ids = np.arange(len(table))
    n = round(len(table) * 0.1)
    val = sorted(rng.choice(all_ids, n, replace=False))
    left = list(set(all_ids) - set(val))
    test = sorted(rng.choice(left, n, replace=False))
    train = sorted(set(left) - set(test))
    splits = {k: np.asarray(v) for k, v in (("train", train), ("val", val), ("test", test))}
    baseline = {}
    for split in ("val", "test"):
        for variant in ("clean", "attacked", "ch"):
            ref = pd.read_csv(BASE / f"resnet18_logits_{split}_{variant}.csv.gz")
            np.testing.assert_array_equal(ref.idx, splits[split])
            np.testing.assert_array_equal(ref.y, y[splits[split]])
            baseline[split, variant] = ref[[f"logit_{c}" for c in classes]].to_numpy().argmax(1)
    return table, y, splits, baseline


def prepare():
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    import struct
    from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
    import zlib

    import requests

    url = "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip"
    size = int(requests.head(url, timeout=30).headers["Content-Length"])

    def read_range(start, stop):
        expected = f"bytes {start}-{stop - 1}/{size}"
        for attempt in range(3):
            try:
                with requests.get(url, headers={"Range": f"bytes={start}-{stop - 1}"},
                                  stream=True, timeout=40) as response:
                    response.raise_for_status()
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError("Unexpected ISIC archive range")
                    return response.content
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise

    class ArchiveIndex:
        offset = 0

        def tell(self):
            return self.offset

        def seek(self, offset, whence=0):
            self.offset = (0, self.offset, size)[whence] + offset
            return self.offset

        def read(self, count=-1):
            stop = size if count < 0 else min(size, self.offset + count)
            if stop <= self.offset:
                return b""
            result = read_range(self.offset, stop)
            self.offset = stop
            return result

    table, _, _, _ = benchmark()
    missing = sorted(set(table.id) - p15_rows().keys())
    with ZipFile(ArchiveIndex()) as archive:
        members = {Path(info.filename).stem.removesuffix("_downsampled"): info
                   for info in archive.infolist() if info.filename.lower().endswith(".jpg")}
    rows = {name: index for index, name in enumerate(missing)}
    groups = []
    for name in sorted(missing, key=lambda key: members[key].header_offset):
        info = members[name]
        start = info.header_offset
        stop = min(start + 131100 + info.compress_size, size)
        if groups and start <= groups[-1][1] and stop - groups[-1][0] <= 8 << 20:
            first, last, entries = groups[-1]
            entries.append((rows[name], info))
            groups[-1] = (first, max(last, stop), entries)
        else:
            groups.append((start, stop, [(rows[name], info)]))

    def write_group(images, group):
        start, stop, entries = group
        data = read_range(start, stop)
        for row, info in entries:
            offset = info.header_offset - start
            if data[offset:offset + 4] != b"PK\x03\x04":
                raise ValueError(f"Invalid ZIP header for {info.filename}")
            name_len, extra_len = struct.unpack_from("<HH", data, offset + 26)
            payload = offset + 30 + name_len + extra_len
            compressed = data[payload:payload + info.compress_size]
            if info.compress_type == ZIP_STORED:
                raw = compressed
            elif info.compress_type == ZIP_DEFLATED:
                raw = zlib.decompress(compressed, -15)
            else:
                raise ValueError(f"Unsupported ZIP compression for {info.filename}")
            if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
                raise ValueError(f"ZIP checksum mismatch for {info.filename}")
            with Image.open(io.BytesIO(raw)) as image:
                images[row] = image.convert("RGB").resize((224, 224), Image.BILINEAR)
        return len(entries)

    print(f"Reusing {len(table) - len(missing)} exact inputs; reading {len(missing)} archive members", flush=True)
    partial_file = WORK / "extra.partial.npy"
    images = np.lib.format.open_memmap(
        partial_file, mode="w+", dtype=np.uint8, shape=(len(missing), 224, 224, 3)
    )
    count = 0
    with ThreadPoolExecutor(max_workers=24) as pool:
        for n in pool.map(partial(write_group, images), groups):
            count += n
            if count // 500 != (count - n) // 500 or count == len(missing):
                print(f"Prepared {count}/{len(missing)}", flush=True)
    images.flush()
    partial_file.replace(WORK / "extra.npy")


def p15_rows():
    index = pd.read_csv(P15 / "index.csv").query("ok")
    return dict(zip(index.image, index.row))


def artifact_settings():
    source = UPSTREAM / "config_files/config_generator_correcting_isic_attacked.py"
    tree = ast.parse(source.read_text())
    trigger = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "lsb_trigger" for target in node.targets)
    )
    return {"lsb_trigger": trigger, "lsb_factor": 3, "start_bit": 0}


def load_artifact_renderer():
    source = UPSTREAM / "utils/artificial_artifact.py"
    spec = importlib.util.spec_from_file_location("p7_rrclarc_artifact", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.insert_lsb_trigger


def train_flags(y):
    # The upstream generator draws only for MEL (class zero), in metadata order.
    melanoma = y == 0
    flags = np.zeros(len(y), dtype=bool)
    flags[melanoma] = np.random.RandomState(0).rand(melanoma.sum()) < 0.125
    return flags


def extract(encoder="panderm"):
    import cv2
    import segmentation_models_pytorch as smp
    import torch
    import torch.nn.functional as F
    import armv7l

    if encoder == "panderm":
        encode, width = armv7l.features, 4096
    else:
        encode, width = resnet_encoder(), 1024

    insert_lsb_trigger = load_artifact_renderer()
    torch.set_float32_matmul_precision("high")

    table, y, splits, _ = benchmark()
    existing = p15_rows()
    extra = {name: i for i, name in enumerate(sorted(set(table.id) - existing.keys()))}
    original = np.load(P15 / "x224.npy", mmap_mode="r")
    remaining = np.load(WORK / "extra.npy", mmap_mode="r")
    reused = Path("/workspace/data/p6_v7l")
    old_rows = {name: i for i, name in enumerate(pd.read_csv(reused / "ids.csv").image)}
    old_features = np.load(reused / "feats.npy", mmap_mode="r")
    trigger = artifact_settings()
    zeros = np.zeros((224, 224, 3), dtype=np.uint8)
    low_bits = np.asarray(insert_lsb_trigger(Image.fromarray(zeros), **trigger)[0])
    high_bits = np.uint8(255 ^ ((1 << trigger["lsb_factor"]) - 1))
    reference = np.asarray(insert_lsb_trigger(Image.fromarray(original[0]), **trigger)[0])
    np.testing.assert_array_equal((original[0] & high_bits) | low_bits, reference)
    flags = train_flags(y)
    train = splits["train"]
    val_test = np.concatenate([splits["val"], splits["test"]])
    attacked = np.sort(np.concatenate([train[flags[train]], val_test]))
    clean = np.sort(np.concatenate([train[~flags[train]], val_test]))

    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda().eval()
    net.load_state_dict(torch.load(SHARED / "lesion_unet/unet_resnet34_384.pt", map_location="cuda"))
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def masks(images):
        with torch.inference_mode():
            x = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255
            x = (F.interpolate(x, size=384, mode="bilinear") - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = (net(x).sigmoid().float() + net(x.flip(3)).sigmoid().float().flip(3)) / 2
            raw = (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy()
        result = []
        for mask in raw.astype(np.uint8):
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            if count > 2:
                mask = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            result.append(mask if mask.any() else np.ones_like(mask))
        return result

    for name, indices in (("clean", clean), ("attacked", attacked)):
        path = feature_path(encoder, name)
        if path.exists():
            continue
        partial = path.with_suffix(".partial.npy")
        progress = path.with_suffix(".progress")
        completed = int(progress.read_text()) if progress.exists() else 0
        store = np.lib.format.open_memmap(
            partial, mode="r+" if completed else "w+",
            dtype=np.float16, shape=(len(table), width)
        )
        compute = []
        for index in indices:
            row = table.id.iloc[index]
            if encoder == "panderm" and name == "clean" and row in old_rows and row in existing:
                store[index] = old_features[old_rows[row]]
            else:
                compute.append(index)
        print(f"{name}: reused {len(indices) - len(compute)}, extracting {len(compute)}", flush=True)
        for start in range(completed, len(compute), 32):
            batch = compute[start:start + 32]
            ids = table.id.iloc[batch]
            images = np.stack([original[existing[i]] if i in existing else remaining[extra[i]] for i in ids])
            rois = masks(images)
            if name == "attacked":
                images = (images & high_bits) | low_bits
            store[batch] = encode(images, rois)
            if start % 256 == 0 or start + 32 >= len(compute):
                done = min(start + 32, len(compute))
                store.flush()
                progress.with_suffix(".progress.tmp").write_text(str(done))
                progress.with_suffix(".progress.tmp").replace(progress)
                print(f"{name}: {done}/{len(compute)}", flush=True)
        store.flush()
        partial.replace(path)
        progress.unlink(missing_ok=True)


def feature_path(encoder, variant):
    prefix = "" if encoder == "panderm" else f"{encoder}_"
    return WORK / f"{prefix}{variant}_features.npy"


def resnet_encoder():
    import torch
    from torchvision.models import resnet18
    from armv3 import D4, mask_image
    from armv7 import ring_zoom

    model = resnet18(weights=None, num_classes=9).cuda().eval()
    checkpoint = torch.load(WORK / "resnet18_vanilla.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint)
    model.fc = torch.nn.Identity()

    @torch.inference_mode()
    def encode(images, masks):
        masked = [mask_image(image, mask) for image, mask in zip(images, masks)]
        zoom = [
            np.asarray(ring_zoom(image, mask).resize((224, 224), Image.BILINEAR))
            for image, mask in zip(images, masks)
        ]
        features = []
        for view in (masked, zoom):
            x = torch.from_numpy(np.stack(view)).cuda().permute(0, 3, 1, 2).float() / 255
            x = (x - 0.5) / 0.5
            features.append((sum(model(transform(x)) for transform in D4) / len(D4)).cpu().numpy())
        return np.concatenate(features, axis=1)

    return encode


def compare(encoder="panderm"):
    from armv3 import CS
    from armv4 import leace
    from fastlr import FastLR
    from wtss.replication_stats import paired_bootstrap

    table, y, splits, baseline = benchmark()
    clean = np.load(feature_path(encoder, "clean"), mmap_mode="r")
    attacked = np.load(feature_path(encoder, "attacked"), mmap_mode="r")
    flags = train_flags(y)
    train, val, test = (splits[k] for k in ("train", "val", "test"))
    x = {"train": np.where(flags[train, None], attacked[train], clean[train]).astype(np.float32)}
    for split, idx in (("val", val), ("test", test)):
        x[split, "clean"] = clean[idx].astype(np.float32)
        x[split, "attacked"] = attacked[idx].astype(np.float32)

    annotation = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv")
    annotation = annotation.set_index("image").reindex(table.id)
    names = ["lsb", "mvig_in_roi", "mvig_any", "inkmark_in_roi"]
    a = np.column_stack([flags, annotation[names[1:]].eq(True).to_numpy()])[train]
    use = [
        col for col in range(a.shape[1])
        if all(np.count_nonzero((y[train] == c) & (a[:, col] == v)) >= 3
               for c in np.unique(y[train]) for v in (0, 1))
    ]
    if use:
        erase = leace(x["train"], y[train], a[:, use])
        x = {key: erase(value) for key, value in x.items()}
    mean = x["train"].mean(axis=0)
    scale = x["train"].std(axis=0) + 1e-6
    x = {key: (value - mean) / scale for key, value in x.items()}
    print(f"LEACE flags used: {[names[col] for col in use]}", flush=True)
    candidates = []
    for c in CS:
        head = FastLR(c, wpow=1.0).fit(x["train"], y[train])
        acc = np.mean([(head.predict(x["val", variant]) == y[val]).mean()
                       for variant in ("clean", "attacked")])
        candidates.append((acc, c, head))
        print(f"C={c:g}, mean validation accuracy={acc:.5f}", flush=True)
    acc, c, head = max(candidates, key=lambda row: row[0])
    out = BASE / f"v7l_{encoder}_vs_resnet18"
    out.mkdir(exist_ok=True)
    labels = np.eye(len(table.columns) - 2)
    comparisons, scores = [], []
    for variant in ("clean", "attacked"):
        prob = head.predict_proba(x["test", variant])
        ref = baseline["test", variant]
        result = paired_bootstrap({0: (table.id.iloc[test].tolist(), y[test], prob, labels[ref])}, "accuracy")
        comparisons.append({"variant": variant, **result})
        scores.append(pd.DataFrame(prob).add_prefix("v7l_p_").assign(
            image=table.id.iloc[test].to_numpy(), idx=test, y=y[test], rrclarc=ref, variant=variant
        ))
    frame = pd.DataFrame(comparisons)
    frame.to_csv(out / "comparison.csv", index=False)
    pd.concat(scores).to_csv(out / "scores.csv.gz", index=False)
    pd.DataFrame([{"C": c, "val_mean_accuracy": acc, "flags_used": ",".join(names[i] for i in use)}]).to_csv(
        out / "selection.csv", index=False
    )
    print(frame.to_string(index=False), flush=True)


def summarize():
    from wtss.replication_stats import holm

    encoders = ("panderm", "resnet18")
    frames = [
        pd.read_csv(BASE / f"v7l_{encoder}_vs_resnet18/comparison.csv").assign(encoder=encoder)
        for encoder in encoders
    ]
    table = pd.concat(frames, ignore_index=True)
    prior = pd.read_csv(BASE / "arms_comparison.csv")
    primary = table.variant == "attacked"
    table.loc[primary, "p_holm"] = holm(
        prior.p_boot_two_sided.tolist() + table.loc[primary, "p_boot_two_sided"].tolist()
    )[-len(encoders):]
    clean_delta = table[table.variant == "clean"].set_index("encoder").delta
    table.loc[primary, "clean_delta"] = table.loc[primary, "encoder"].map(clean_delta)
    table.loc[primary, "meets_beaten_rule"] = (
        (table.loc[primary, "ci95_lo"] > 0)
        & (table.loc[primary, "p_holm"] < 0.05)
        & (table.loc[primary, "clean_delta"] >= -0.01)
    )
    table.to_csv(BASE / "v7l_encoder_comparison.csv", index=False)
    print(table.to_string(index=False), flush=True)


def preflight():
    table, y, splits, _ = benchmark()
    print(f"Verified archived split IDs and labels. Train/val/test sizes: {[len(v) for v in splits.values()]}")
    print(f"Exact existing inputs: {table.id.isin(p15_rows()).sum()} / {len(y)}")
    print(f"Triggered training images: {train_flags(y)[splits['train']].sum()}")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage in ("preflight", "prepare", "summarize"):
        {"preflight": preflight, "prepare": prepare, "summarize": summarize}[stage]()
    else:
        encoder = sys.argv[2] if len(sys.argv) > 2 else "panderm"
        if encoder not in ("panderm", "resnet18"):
            raise ValueError(f"Unsupported encoder: {encoder}")
        {"extract": extract, "compare": compare}[stage](encoder)

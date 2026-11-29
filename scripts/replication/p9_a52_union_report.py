"""A52 pre-training report: the paper-version class union (Eq. 6/13) computed from an already-trained released-code debiaser
(identical training; only the cleaning differs), the masked fraction, and example cleaned images. Small batch (8) so it fits
beside running jobs; the class means do not depend on the batch size. Their environment:
    /workspace/envs/silverlining/bin/python scripts/replication/p9_a52_union_report.py <setting> <seed> [<seed> ...]
Output: results/replication/silverlining/a52_union_<setting>.json; example images under $WTSS_DATA (X-ray pixels, not committed).
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, torch, torchvision.utils as tvu
from PIL import Image
CLONE = "/workspace/third_party/silverlining_a52"; sys.path.insert(0, CLONE); os.chdir(CLONE)
os.environ.setdefault("SLVR_PNU_DIR", "/workspace/data/medmnist/pneumoniamnist_224.npz")
from engine import networks_bias, slvr_paper
from dataloaders import pnu_dataset
ROOT = Path("/root/Where_shortcut_sits"); RES = ROOT / "results/replication/silverlining"; IMG = Path("/workspace/data/replication/silverlining/a52")
IMG.mkdir(parents=True, exist_ok=True)
K = {"spatial": 1 / 128, "spectral": 1 / 256}


def letter_masks(ds):
    """Pixel masks of the 'R' (class 0) and 'L' (class 1) exactly as their apply_bias draws them (bias label 1 = spatial), on a
    black image; position from the dataset (corner, or the template centroids in pnu_spatial_loc)."""
    out = {}
    for lab, name in ((0, "R"), (1, "L")):
        im = ds.apply_bias(Image.fromarray(np.zeros((224, 224), np.uint8)), lab, 1, counter_bias=False, img_idx=0)
        out[name] = np.asarray(im)[..., 0] > 0
    return out


def coverage(union, L, P=14):
    m = np.zeros((224, 224), bool)
    for k in union:
        m[(k // 16) * P:(k // 16 + 1) * P, (k % 16) * P:(k % 16 + 1) * P] = True
    return {n: float((v & m).sum() / v.sum()) for n, v in L.items()}


def main(st, seeds, runs="/workspace/runs/slvr"):
    dls = pnu_dataset.get_dataloaders(setup=st, batch_size=8, num_workers=4, cache=False)
    train = torch.utils.data.DataLoader(dls["train"].dataset, batch_size=8, shuffle=False, num_workers=4)
    L = letter_masks(dls["test"].dataset)
    out = {"setting": st, "note": "debiaser = the released-code run's best.pth (same training); union per Eq. 6/13; letter coverage "
           "= share of the drawn letter's pixels inside the masked patches (spatial: image patches; spectral: the union is in the "
           "frequency domain, so pixel coverage is not meaningful and is reported for reference only)",
           "letter_pixels": {n: int(v.sum()) for n, v in L.items()}, "runs": {}}
    for seed in seeds:
        for v in ("spatial", "spectral"):
            ck = f"{runs}/s{seed}/{st}_slvr_{v}_db_{seed}/best.pth"
            if not os.path.exists(ck):
                continue
            m = networks_bias.BiasLearner(num_classes=2, num_bias_classes=4, in_channel=3, img_sz=224, patch_size=14, num_attn_layers=3,
                                          num_heads=4, mlp_ratio=1)
            m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"]); m.cuda().eval()
            info = slvr_paper.class_union(m, train, K[v], spectral=(v == "spectral"), device="cuda")
            frac = len(info["union"]) / info["n_patches"]
            out["runs"][f"{v}_seed{seed}"] = {"k": info["k"], "per_class": info["per_class"], "union": info["union"],
                                              "n_masked_patches": len(info["union"]), "masked_fraction_of_each_image": frac,
                                              "class_counts": info["class_counts"],
                                              "letter_pixel_coverage": coverage(info["union"], L) if v == "spatial" else None}
            print(st, seed, v, info["per_class"], info["union"], f"{frac:.4f}", out["runs"][f"{v}_seed{seed}"]["letter_pixel_coverage"], flush=True)
            if v == "spatial" and seed == seeds[0]:   # two example cleaned test_counter images (one per class), original above
                ds = dls["test_counter"].dataset
                ii = [next(j for j in range(len(ds)) if int(ds.df.labels[j]) == c and int(ds.df.bias_labels[j]) != 0) for c in (0, 1)]
                x = torch.stack([ds.getitem(j)["img"] for j in ii])
                y = slvr_paper.spatial_clean(x, info["union"], 14)
                tvu.save_image(torch.cat([x, y]), IMG / f"a52_examples_{st}_seed{seed}.png", nrow=2, normalize=True)
            del m; torch.cuda.empty_cache()
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"a52_union_{st}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]], os.environ.get("SLVR_RUNS", "/workspace/runs/slvr"))

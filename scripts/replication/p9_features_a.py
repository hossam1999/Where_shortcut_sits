"""P9 arm a features (A47; reading 2 of STATUS 2026-11-29 ~17:50): the 512-d penultimate features of the best SilverLining
variant's classifier (their ResNet-18 trained on cleaned data, best.pth = their clean-validation selection), on that variant's
CLEANED images (their memmaps: train / valid / test_counter), lung-masked (A51: primary = the fixed template; secondary
`perimage` = each image's PSPNet union, empty -> whole image; outside = MEAN_RGB), through their stored transform (ToTensor + ImageNet normalisation). Rows sorted by img_idx (their cleaned train
split was written in shuffled order) = the order of p9_arms.py's rendered sets. Run in their environment:

    /workspace/envs/silverlining/bin/python scripts/replication/p9_features_a.py <setting> <variant: spatial|spectral|spectral_then_spatial> [template|perimage]
Output: $WTSS_DATA/replication/silverlining/arms/a[_pi]/<setting>_seed<s>.npz (X_fit, X_val, X_test_counter, idx_*), + a json note.
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

D = Path(os.environ.get("WTSS_DATA", "/workspace/data")); SL = D / "replication" / "silverlining"
CLONE = os.environ.get("SLVR_CLONE", "/workspace/third_party/silverlining")
RUNS = Path(os.environ.get("SLVR_RUNS", "/workspace/runs/slvr"))
MEAN_RGB = (124, 116, 104)
S_ = 224
SPL = {"fit": ("train", "train"), "val": ("valid", "val"), "test_counter": ("test_counter", "test")}   # ours: (their dl, roi key)


def main(st, v, roi_mode="template"):
    OUT = SL / "arms" / ("a" if roi_mode == "template" else "a_pi"); OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, CLONE); os.chdir(CLONE)
    from engine import networks, dl_utils
    z = np.load(SL / "lung_roi224.npz")
    note = {"setting": st, "variant": v, "seeds": {}}
    for seed in (10, 11, 12):
        f = OUT / f"{st}_seed{seed}.npz"
        if f.exists():
            continue
        run = glob.glob(f"{RUNS}/s{seed}/{st}_slvr_{v}_erm_{seed}_k*")
        if len(run) != 1:   # machine 5: a seed not run (futility / budget) is skipped, not an error
            note["seeds"][seed] = "not run"; continue
        m = networks.ResNet18(num_classes=2, num_bias_classes=4, in_channel=3, pretrained=False)
        m.load_state_dict(torch.load(f"{run[0]}/best.pth", map_location="cpu", weights_only=False)["model"]); m.cuda().eval()
        res = {}
        for k, (dl, rk) in SPL.items():
            p = glob.glob(f"{RUNS}/s{seed}/cached_dls/{st}/slvr_{v}_db/{dl}/*/"); assert len(p) == 1, p
            mm = dl_utils.MemmappedDataset(path=p[0]); mm.load(mode="r")
            order = sorted(range(mm.length), key=lambda i: int(mm.idx2img_idx[i]))
            idx = np.array([int(mm.idx2img_idx[i]) for i in order])
            assert np.array_equal(idx, np.arange(len(idx))), (k, idx[:5])
            if roi_mode == "template":
                roi = np.broadcast_to(np.load(SL / "lung_template224.npz")["template"].astype(bool), (len(order), S_, S_))
            else:
                roi = np.maximum(z[f"{rk}_left"], z[f"{rk}_right"]).astype(bool)
            X = []
            with torch.no_grad():
                for s0 in range(0, len(order), 128):
                    xs = []
                    for i in order[s0:s0 + 128]:
                        a = np.ascontiguousarray(np.moveaxis(np.asarray(mm.memmmaps["img"][i]), 0, -1))   # c h w -> h w c, uint8
                        r = roi[int(mm.idx2img_idx[i])]
                        if r.any():
                            a = a.copy(); a[~r] = MEAN_RGB
                        xs.append(mm.tfms(Image.fromarray(a).convert("RGB")))
                    X.append(m.feature_extractor(torch.stack(xs).cuda())["feat"].float().cpu().numpy())
            res[f"X_{k}"], res[f"idx_{k}"] = np.concatenate(X), idx
            print(st, v, seed, k, res[f"X_{k}"].shape, flush=True)
        np.savez(f, **res); note["seeds"][seed] = run[0]
        del m; torch.cuda.empty_cache()
    (OUT / f"{st}_note.json").write_text(json.dumps(note, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])

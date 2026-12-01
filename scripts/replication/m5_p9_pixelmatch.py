"""Machine 5: re-verify (A51) that our rendered images (p9_arms.py render) equal what THEIR loader feeds the network, every image of
fit / val / test_counter, for pnu_spatial, pnu_spectral, pnu_both (their get_dataloaders of the location clone, which leaves these
unchanged) and pnu_spatial_loc (location clone, template centroids). Compares their tensor (ToTensor + ImageNet normalisation of the
rendered PIL image) with the same transform applied to our stored uint8 render; reports the max |difference|.
    SLVR_PNU_DIR=... SLVR_LOC_CENTROIDS=... /workspace/envs/silverlining/bin/python m5_p9_pixelmatch.py
"""
import json, os, sys
import numpy as np, torch
torch.set_num_threads(2)
sys.path.insert(0, "/workspace/third_party/silverlining_loc"); os.chdir("/workspace/third_party/silverlining_loc")
from dataloaders import pnu_dataset as P
from PIL import Image
W = "/workspace/data/replication/silverlining/arms"
res = {}
for st in ("pnu_spatial", "pnu_spectral", "pnu_both", "pnu_spatial_loc"):
    dls = P.get_dataloaders(setup=st, batch_size=64, num_workers=1)
    z = np.load(f"{W}/render_{st}.npz")
    for k, dl in (("fit", "train"), ("val", "valid"), ("test_counter", "test_counter")):
        ds = dls[dl].dataset; X = z[f"X_{k}"]; mx = 0.0
        assert np.array_equal(ds.df.img_idx.to_numpy(), z[f"idx_{k}"]) and np.array_equal(ds.df.bias_labels.to_numpy(), z[f"b_{k}"])
        for j in range(len(ds)):
            a = ds[j]["img"]; b = ds.tfms(Image.fromarray(X[j]))
            mx = max(mx, float((a - b).abs().max()))
        res[f"{st}/{k}"] = {"n": len(ds), "max_abs_diff": mx}; print(st, k, len(ds), mx, flush=True)
json.dump(res, open("/workspace/logs/p9m5/diag/pixelmatch.json", "w"), indent=1)

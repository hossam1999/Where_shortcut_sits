"""Machine 5, item 8 (A52): the class unions the paper-version cleaning actually used (paper_union.json, saved by
paper_cleaning.patch in each debiaser directory of /workspace/runs/slvr_a52) and the share of the "R" / "L" pixels (drawn by their own
apply_bias, corner position) inside the masked image patches. For a spectral debiaser the union is in the frequency domain, so letter
coverage does not apply (masked fraction of the spectrum reported). Their environment:
    /workspace/envs/silverlining/bin/python scripts/replication/m5_p9_a52_coverage.py
Output: results/replication/silverlining/a52_union_m5.json
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

CLONE = "/workspace/third_party/silverlining_a52"; sys.path.insert(0, CLONE); os.chdir(CLONE)
from dataloaders import pnu_dataset as P
RES = Path(__file__).resolve().parents[2] / "results/replication/silverlining"


def letters():
    ds = P.PnuDataset.__new__(P.PnuDataset); ds.loc = None
    return {n: np.asarray(P.PnuDataset.apply_bias(ds, Image.fromarray(np.zeros((224, 224), np.uint8)), lab, 1, counter_bias=False))[..., 0] > 0
            for lab, n in ((0, "R"), (1, "L"))}


def main():
    L = letters(); out = {"letter_pixels": {n: int(v.sum()) for n, v in L.items()}, "unions": {}}
    for f in sorted(glob.glob("/workspace/runs/slvr_a52/s*/*_db_*/paper_union.json")):
        u = json.loads(Path(f).read_text()); name = Path(f).parent.name; ps = 224 // int(round(u["n_patches"] ** 0.5)); G = 224 // ps
        spectral = "_slvr_spectral_db_" in name
        r = {"k": u["k"], "per_class": u["per_class"], "union": u["union"], "n_patches": u["n_patches"],
             "masked_fraction": len(u["union"]) / u["n_patches"], "domain": "frequency (|FFT| patches)" if spectral else "image"}
        if not spectral:
            m = np.zeros((224, 224), bool)
            for k in u["union"]:
                m[(k // G) * ps:(k // G + 1) * ps, (k % G) * ps:(k % G + 1) * ps] = True
            r["letter_pixel_coverage"] = {n: float((v & m).sum() / v.sum()) for n, v in L.items()}
        out["unions"][name] = r; print(name, r["union"], r.get("letter_pixel_coverage"), flush=True)
    (RES / "a52_union_m5.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

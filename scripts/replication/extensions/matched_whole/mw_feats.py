"""A86: PanDerm-L features of the masked and the whole view (v8feats.run: class token and mean patch token over the last four layers, 8 dihedral views).
    python mw_feats.py run masked|whole PAD|HAM10000|BCN20000     GPU; one file per version (clean, inside, outside)
    python mw_feats.py hashes                                     CPU: features.json with hashes and the images changed by the disc
Images, masks and places are those of A84 (PAD-UFES-20, HAM10000: cm_feats.loader_of compares every input with its audited hash) and of A80 / A84 (BCN20000: a3feat.loaders, the loaders of the original study).
The masked view is rebuilt because the original files stayed on an earlier machine.  Disc versions exist for the images that carry the disc in some training, validation or test set."""
import os, sys
STAGE = sys.argv[1] if __name__ == "__main__" else ""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; CM = EXT / "combined_method"; PRIV = Path(os.environ.get("MW_PRIV", "/workspace/data/matched_whole")); SETS = ("PAD", "HAM10000", "BCN20000"); VERS = ("clean", "inside", "outside")
RES = EXT.parents[2] / "results/extensions/matched_whole_20261224"; NAMES = PRIV / "names.json"


def file(s, v, view): return PRIV / f"feats/{s}_{v}_pd_{view}.npy"


def names():
    """CPU: the images of every set and those that carry the disc in at least one set (all five splits of BCN20000)."""
    sys.path.insert(0, str(CM)); import cm_run as R; m = R.mods(); o = {}
    for s in SETS:
        a, k = set(), set()
        for j in R.Q.SPLITS[s]:
            f = R.Q.full(m, s, j); i = np.asarray(f["ids"]).astype(str)
            for q in ("tr", "va", "te"): a |= set(i[f[q]]); k |= set(i[f[q]][np.asarray(f["pres_" + q], bool)])
        o[s] = {"clean": sorted(a), "inside": sorted(k), "outside": sorted(k)}; print(s, len(a), "images,", len(k), "carry the disc in some set")
    PRIV.mkdir(parents=True, exist_ok=True); NAMES.write_text(json.dumps(o))


def inputs(s, v):
    """(loader, masks) of one set and version."""
    import cm_feats as F
    if s != "BCN20000": F.by_path("evaluate"); return F.loader_of(s, v)[1], dict(np.load(F.W / s / "masks224.npz"))
    A, = F.by_path("a3feat"); q = "bcn" if v == "clean" else f"bcnloc_{v}"; return A.loaders(q)[1], A.masks_for("bcnloc_x", json.load(open(NAMES))[s]["clean"])


def run(view, s):
    assert view in ("masked", "whole") and s in SETS; sys.path.insert(0, str(CM)); import cm_feats as F; F.by_path("evaluate", "armv3"); import torch; assert torch.cuda.is_available(); import v8feats as V
    assert Path(V.__file__).resolve() == F.REP / "v8/v8feats.py"; V.OUT = PRIV / "feats"; V.OUT.mkdir(parents=True, exist_ok=True); N = json.load(open(NAMES))[s]
    for v in VERS:
        load, M = inputs(s, v); pd.DataFrame({"name": N[v]}).to_csv(V.OUT / f"{s}_{v}_names.csv", index=False); V.run(None, "pd", [view], names=N[v], loader=load, M=M, tag=f"{s}_{v}"); torch.cuda.empty_cache()
    print("RUN_DONE", view, s, flush=True)


def hashes():
    sys.path.insert(0, str(CM)); import cm; N = json.load(open(NAMES)); o = {"utc": time.strftime("%F %H:%M", time.gmtime()), "recipe": "v8feats.run, PanDerm-L, 8 dihedral views, class token and mean patch token over the last four layers", "sets": {}, "features_sha256": {}}
    for s in SETS:
        F = {(v, w): np.load(file(s, v, w)) for v in VERS for w in ("masked", "whole")}; pos = {i: j for j, i in enumerate(N[s]["clean"])}; ix = [pos[i] for i in N[s]["inside"]]; r = {"images": len(N[s]["clean"]), "images_with_a_disc": len(ix)}
        for (v, w), f in F.items():
            assert f.shape == (len(N[s][v]), 2048) and np.isfinite(f).all() and (pd.read_csv(PRIV / f"feats/{s}_{v}_names.csv", dtype=str).name.to_numpy() == np.array(N[s][v])).all(), (s, v, w); o["features_sha256"][file(s, v, w).name] = cm.lc.sha_file(file(s, v, w))
            if v != "clean": r[f"{w} view changed by the disc {v}"] = int((np.abs(F[("clean", w)][ix].astype(float) - f).max(1) > 0).sum())
        r["whole view equal to the masked view"] = int((np.abs(F[("clean", "whole")].astype(float) - F[("clean", "masked")]).max(1) == 0).sum()); r["names_sha256"] = {v: cm.lc.sha_text(N[s][v]) for v in VERS}; o["sets"][s] = r; print(s, json.dumps(r), flush=True)
    RES.mkdir(parents=True, exist_ok=True); (RES / "features.json").write_text(json.dumps(o, indent=1)); print("HASHES_DONE")


if __name__ == "__main__": globals()[STAGE](*sys.argv[2:])

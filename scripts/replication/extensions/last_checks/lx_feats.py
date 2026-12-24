"""A88, Part 3: disc features of the test images that get a disc now and never carried one before (PanDerm-L, 8 views, masked and whole; A86's recipe, images, masks and disc places).
    python lx_feats.py names            CPU: the new assignment, the missing images, and 12 images that A86 already has (as a check)
    python lx_feats.py run <set>        GPU
    python lx_feats.py hashes           CPU: features.json"""
import os, sys
STAGE = sys.argv[1] if __name__ == "__main__" else ""
import json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path.insert(0, str(EXT / "matched_whole")); PRIV = Path(os.environ.get("LX_PRIV", "/workspace/data/last_checks")); CHECK = 12


def names():
    sys.path.insert(0, str(HERE)); import lx, lx_run; m = lx_run.mods(); o, T = {}, {}
    for s in lx.SETS3:
        ids, y = [], []
        if s == "HIBA": d = lx.fc.whole_feats(); ids, y = d.ids.tolist(), d.y.tolist()
        else:
            for k in lx.Q.SPLITS[s]: R = lx.Q.full(m, s, k); ids += np.asarray(R["ids"])[R["te"]].astype(str).tolist(); y += np.asarray(R["y"])[R["te"]].tolist()
        L = dict(zip(ids, y)); u = np.array(sorted(L)); p = lx.unlinked(u); t = np.array([L[i] for i in u]); T[s] = {"test_images": len(u), "with_a_disc": int(p.sum()), "melanomas": int(t.sum()), "share_with_a_disc_melanoma": float(p[t == 1].mean()), "share_with_a_disc_other": float(p[t == 0].mean()), "assignment_sha256": lx.lc.sha_text([f"{i} {int(q)}" for i, q in zip(u, p)])}
        if s != "HIBA": old = json.load(open(lx.mw.PRIV / "names.json"))[s]["inside"]; new = sorted(set(u[p]) - set(old)); o[s] = {"new": new, "check": sorted(old, key=lambda i: lx.lc.sha_text([i]))[:CHECK]}; T[s]["disc_features_missing"] = len(new)
        print(s, json.dumps(T[s]), flush=True)
    PRIV.mkdir(parents=True, exist_ok=True); assert not (PRIV / "names.json").exists(); (PRIV / "names.json").write_text(json.dumps(o)); lx.RES.mkdir(parents=True, exist_ok=True); (lx.RES / "assignment.json").write_text(json.dumps(T, indent=1))


def loader(s, v):
    """The image with the disc at its recorded place.  PAD-UFES-20 and HAM10000: every array is compared with the hash audited by A84 (its loader refuses unmarked test images, so the hash is checked here).  BCN20000: the original study's loader."""
    import mw_feats as A86
    if s == "BCN20000": return A86.inputs(s, v)
    import cm_feats as F; P27, = F.by_path("evaluate"); R = {r.image: r for r in F.table_of(s).itertuples()}; src = F.image_of(s)
    def load(n):
        a = P27.render(src(n), F.lc.xy_of(R[n], v))
        if F.lc.sha_array(a) != getattr(R[n], "sha_" + v): raise RuntimeError(f"{n} {v}: input differs from the audited array")
        return a
    return load, A86.inputs(s, "clean")[1]


def run(s):
    import mw_feats as A86; sys.path.insert(0, str(A86.CM)); import cm_feats as F; F.by_path("evaluate", "armv3"); import torch; assert torch.cuda.is_available(); import v8feats as V; assert Path(V.__file__).resolve() == F.REP / "v8/v8feats.py"; V.OUT = PRIV / "feats"; V.OUT.mkdir(parents=True, exist_ok=True); q = json.load(open(PRIV / "names.json"))[s]
    for v in ("inside", "outside"): load, M = loader(s, v); V.run(None, "pd", ["masked", "whole"], names=q["new"] + q["check"], loader=load, M=M, tag=f"{s}_{v}"); torch.cuda.empty_cache()
    print("RUN_DONE", s, flush=True)


def hashes():
    sys.path.insert(0, str(HERE)); import lx; q = json.load(open(PRIV / "names.json")); o = {"utc": time.strftime("%F %H:%M", time.gmtime()), "recipe": "A86's: v8feats.run, PanDerm-L, 8 dihedral views, class token and mean patch token over the last four layers", "check": f"{CHECK} images per set that A86 already has were extracted again", "sets": {}, "features_sha256": {}}
    for s in lx.mw.SETS:
        n, c = q[s]["new"], q[s]["check"]; r = {"new_images": len(n), "names_sha256": lx.lc.sha_text(n)}
        for w in ("masked", "whole"):
            A = lx.mw.View(s, w)
            for v in lx.POS:
                f = PRIV / f"feats/{s}_{v}_pd_{w}.npy"; X = np.load(f).astype(float); assert X.shape == (len(n) + len(c), 2048) and np.isfinite(X).all(); B = A.get(v, c); d = float(np.abs(X[len(n):] - B).max() / np.abs(B).max()); assert d < 5e-3, (s, w, v, d); o["features_sha256"][f.name] = lx.lc.sha_file(f)
                r[f"{w}, {v}"] = {"largest_relative_difference_from_A86_on_the_check_images": d, "new_images_changed_by_the_disc": int((np.abs(X[:len(n)] - A.get("clean", n)).max(1) > 0).sum())}
        o["sets"][s] = r; print(s, json.dumps(r), flush=True)
    (lx.RES / "features.json").write_text(json.dumps(o, indent=1)); print("HASHES_DONE")


if __name__ == "__main__": globals()[STAGE](*sys.argv[2:])

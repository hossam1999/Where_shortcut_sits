"""v15 views F, Z (+ Fb, Zb for training rows) and the F224 control from the released DermFM-Zero-Open encoder
(docs/PREREGISTRATION_V15.md).  Pinned fork:
    cd /workspace/third_party/DermFM-Zero && PYTHONPATH=src:linear_probe HF_HUB_OFFLINE=1 python <this> {pad|ham}
Geometry and blur: v15core.make_views (author's prototype).  F224 = complete frame, long edge 224, same grid rule, no crop.
Output /workspace/data/v15/{set}.npz (pooled 1,024-d float32; NaN where a view is not defined) + {set}.json; no tokens saved."""
import hashlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "v13"), os.getcwd()]
import v15core as P
import v13gr as GR

W = Path("/workspace/data/v15"); W.mkdir(parents=True, exist_ok=True); BS = 8


def split_of(name):
    d = GR.e7_meta("HAM-official-7-lp" if name == "ham" else "pad-lp"); return dict(zip(d.key, d.split))


def check_g(m, tf, keys, files, sp):
    """64 training images: the existing 224 transform reproduces the cached v13 G."""
    z = np.load(Path("/workspace/data/v13") / f"{NAME}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}
    ks = [k for k in keys if sp[k] == "train"][:64]; fi = dict(zip(keys, files))
    x = torch.stack([tf(Image.open(fi[k]).convert("RGB")) for k in ks]).cuda()
    with torch.inference_mode(): g = m.encode_image(x).float().cpu().numpy()
    return float(np.abs(g - z["G"][[pos[k] for k in ks]]).max())


def run(name):
    global NAME; NAME = name
    m, tf = GR.model(); keys, files, ml = GR.sources(name); sp = split_of(name)
    gdiff = check_g(m, tf, keys, files, sp); assert gdiff < 1e-3, gdiff
    # smoke test of every grid that will occur is done implicitly by encode_batch's shape assertion; repeatability below
    if os.environ.get("V15_SMOKE"): keys, files = keys[:int(os.environ["V15_SMOKE"])], files[:int(os.environ["V15_SMOKE"])]; name = name + "_smoke"
    n = len(keys); out = {v: np.full((n, 1024), np.nan, np.float32) for v in ("F", "Z", "Fb", "Zb", "F224")}
    meta = []; groups = defaultdict(list); t0 = time.time()
    def flush(shape_view):
        items = groups.pop(shape_view); feats = P.encode_batch(m, [im for _, im in items])
        for (i, _), f in zip(items, feats): out[shape_view[1]][i] = f
    for i, (k, f) in enumerate(zip(keys, files)):
        msk, fb = ml(k); im = Image.open(f).convert("RGB")
        views, info = P.make_views(im, msk.astype(np.uint8), fallback=fb, training=(sp[k] == "train"))
        views["F224"] = im.resize(P._grid(*im.size, 224), Image.Resampling.BILINEAR)
        a = np.asarray(im, np.float32)
        ident = {v: bool(np.array_equal(np.asarray(views[v]), np.asarray(views[v + "b"]))) for v in ("F", "Z") if v + "b" in views}
        pert = float(np.abs(np.asarray(views["Fb"], np.float32) - np.asarray(views["F"], np.float32)).mean()) if "Fb" in views else np.nan
        # lesion area retained by the original G centre crop
        tfm = GR.K.mask_transform().transforms; r256 = tfm[0](Image.fromarray(msk.astype(np.uint8) * 255))
        tot = (np.asarray(r256) > 127).sum(); kept = np.asarray(tfm[1](r256)) > 127
        meta.append({"key": k, "split": sp[k], "valid": info["valid"], "fallback": bool(fb), "area": info["area"], "box": info["box"],
                     "F_size": views["F"].size, "Z_size": views["Z"].size, "g_crop_lesion_retained": float(kept.sum() / tot) if tot else np.nan,
                     "F_identical": ident.get("F"), "Z_identical": ident.get("Z"), "Fb_mean_abs_change": pert,
                     "edge_touching": bool(msk[0].any() or msk[-1].any() or msk[:, 0].any() or msk[:, -1].any())})
        for v, im_v in views.items():
            sv = (im_v.size, v); groups[sv].append((i, im_v))
            if len(groups[sv]) == BS: flush(sv)
        if i % 200 == 0: print(name, i, "/", n, f"{time.time() - t0:.0f}s", flush=True)
    for sv in list(groups): flush(sv)
    # repeatability: re-encode the first 4 F views
    rep = P.encode_batch(m, [Image.open(files[j]).convert("RGB").resize(P._grid(*Image.open(files[j]).size, 400), Image.Resampling.BILINEAR) for j in range(4)])
    rdiff = float(np.abs(rep - out["F"][:4]).max())
    tr = np.array([sp[k] == "train" for k in keys])
    assert np.isfinite(out["F"]).all() and np.isfinite(out["Z"]).all() and np.isfinite(out["F224"]).all()
    assert np.isfinite(out["Fb"][tr]).all() and np.isfinite(out["Zb"][tr]).all() and np.isnan(out["Fb"][~tr]).all()
    np.savez(W / f"{name}.npz", keys=np.array(keys), **out)
    md = pd.DataFrame(meta); md.to_csv(W / f"{name}_views.csv", index=False)
    info = {"set": name, "n": n, "g_check_max_abs_diff_64_train": gdiff, "repeat_max_abs_diff": rdiff, "seconds": round(time.time() - t0),
            "invalid_crop": int((~md.valid).sum()), "F_sizes": md.F_size.astype(str).value_counts().to_dict(),
            "Z_sizes_top": md.Z_size.astype(str).value_counts().head(5).to_dict(),
            "g_crop_lesion_retained_trainval": {"mean": float(md[md.split != "test"].g_crop_lesion_retained.mean()),
                                                "share_below_0.99": float((md[md.split != "test"].g_crop_lesion_retained < 0.99).mean())},
            "train_identical_F": float(md[md.split == "train"].F_identical.astype(float).mean()),
            "train_identical_Z": float(md[md.split == "train"].Z_identical.astype(float).mean()),
            "train_Fb_mean_abs_change_median": float(md[md.split == "train"].Fb_mean_abs_change.median()),
            "edge_touching": int(md.edge_touching.sum()), "keys_sha1": hashlib.sha1("\n".join(keys).encode()).hexdigest(),
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30, "utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    json.dump(info, open(W / f"{name}.json", "w"), indent=1, default=str); print("V15FEAT_DONE", info, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

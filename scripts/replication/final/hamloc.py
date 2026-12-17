"""A73 Amendment 3, table B: location test on HAM10000, DermLIP's split (T2), E5 protocol (label-free prep).
Binary malignant (melanoma, basal cell carcinoma, actinic keratosis = HAM's malignant / premalignant classes) vs benign.
Lesion masks: HAM10000 manual segmentations (Tschandl), resized to 224 (nearest), as E6 / the v8 'ham' lesion block.
Placement: P26 / P27 rule (disc D224 = 27 px on the 224 grid, wtss find_best_placements_for_mask; feasible = outside overlap <= 0.02
and inside >= 0.95).  Presence (wtss presence_vector, seed 0): train train_corr, val train_corr (training-environment validation, as E5),
test test_rev; clean test = the same test images without the disc.  Disc renders drawn on the native image (P27.render), lossless PNG.
Clean images = DermLIP's own files (byte-identical to HAM_clean).
Writes /workspace/data/final/hamloc/{outside,inside}/<stem>.png, clean -> DermLIP's image folder (symlink), table.csv, masks224.npz,
{pos}_{reversed,clean}.csv (image_path relative to Derm1M's root '../', through the symlink data/final_hamloc).
    python hamloc.py prep | probes"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[3]; REP = ROOT / "scripts/replication"
sys.path[:0] = [str(REP / "p27_padufes"), str(REP / "v7l_p1"), str(ROOT / "src")]
H = Path("/workspace/data/final/hamloc"); D1M = Path("/workspace/third_party/Derm1M")
MAL = {"melanoma", "basal cell carcinoma", "actinic keratosis"}


def _place(a):
    from wtss.synthetic import find_best_placements_for_mask
    import evaluate as P27
    n, m = a; p = find_best_placements_for_mask(m, n, [0.0, 1.0], P27.D224, P27.D224)
    return n, (p["0.00"]["x"], p["0.00"]["y"]), (p["1.00"]["x"], p["1.00"]["y"]), p["0.00"]["achieved"], p["1.00"]["achieved"]


def prep():
    import e6, evaluate as P27
    from wtss.synthetic import presence_vector
    from concurrent.futures import ProcessPoolExecutor
    H.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(D1M / "data/linear_probe/HAM-official-7-lp/meta.csv"); d["image"] = d.image_path.str.split("/").str[-1]; d["mal"] = d.diag.isin(MAL).astype(int)
    M = e6.masks(d); M = {n: np.asarray(Image.fromarray(m * 255).resize((224, 224), Image.NEAREST)) // 255 for n, m in M.items()}
    M = {n: (m.astype(np.uint8) if m.sum() else np.ones_like(m, np.uint8)) for n, m in M.items()}; np.savez_compressed(H / "masks224.npz", **M)
    with ProcessPoolExecutor(5) as ex: P = list(ex.map(_place, [(n, M[n]) for n in d.image], chunksize=64))
    pl = {p[0]: {"outside": p[1], "inside": p[2]} for p in P}; d["out_achieved"] = [p[3] for p in P]; d["in_achieved"] = [p[4] for p in P]
    d["feasible"] = (d.out_achieved <= 0.02) & (d.in_achieved >= 0.95); d = d[d.feasible].reset_index(drop=True); d["pres"] = False
    for s, env in (("train", "train_corr"), ("val", "train_corr"), ("test", "test_rev")):
        m = (d.split == s).to_numpy(); d.loc[m, "pres"] = presence_vector(d.image[m].tolist(), d.mal[m].tolist(), 0, env)
    pd.to_pickle(pl, H / "place.pkl"); src = D1M / "data/linear_probe/HAM-official-7-lp/images"
    if not (H / "clean").exists(): (H / "clean").symlink_to(src)
    for v in ("outside", "inside"):
        (H / v).mkdir(exist_ok=True)
        for n in d.image[d.pres]:
            a = np.asarray(Image.open(src / n).convert("RGB")); Image.fromarray(P27.render(a, pl[n][v])).save(H / v / f"{Path(n).stem}.png")
    link = D1M / "data/final_hamloc"
    if not link.exists(): link.symlink_to(H)
    for v in ("outside", "inside"):
        def path(n, p, disc): return f"data/final_hamloc/{v}/{Path(n).stem}.png" if (disc and p) else f"data/final_hamloc/clean/{n}"
        base = d[d.split != "test"]; rows = [dict(image_path=path(n, p, True), label=int(y), split=s) for n, p, y, s in zip(base.image, base.pres, base.mal, base.split)]
        t = d[d.split == "test"]
        for which, disc in (("reversed", True), ("clean", False)):
            pd.DataFrame(rows + [dict(image_path=path(n, p, disc), label=int(y), split="test") for n, p, y in zip(t.image, t.pres, t.mal)]).to_csv(H / f"{v}_{which}.csv", index=False)
    d.to_csv(H / "table.csv", index=False)
    print("HAMLOC_PREP_DONE", len(d), "disc", int(d.pres.sum()), d.groupby("split").pres.mean().round(3).to_dict(), "malignant", d.groupby("split").mal.mean().round(3).to_dict(), flush=True)


def probes():
    """Both DermLIP probes refitted with Derm1M's linear_eval.py (e7.their) on each CSV; P(class 1) per test image."""
    import e7
    for model in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B"):
        for v in ("inside", "outside"):
            for which in ("reversed", "clean"):
                out = H / f"probe_{model}_{v}_{which}.csv"
                if out.exists(): continue
                csv = H / f"{v}_{which}.csv"; _, pred = e7.their(model, str(csv), f"final_hamloc_{model}_{v}_{which}")
                t = pd.read_csv(csv); t = t[t.split == "test"]; names = [Path(p).name for p in t.image_path]
                p = pred.assign(image=pred.filename.astype(str).str.split("/").str[-1]).set_index("image").loc[names]
                p1 = p["probability"].to_numpy() if "probability" in p else p["probability_class_1"].to_numpy()
                pd.DataFrame({"image": [Path(n).stem for n in names], "p1": p1}).to_csv(out, index=False); print("HAMLOC_PROBE", model, v, which, flush=True)


if __name__ == "__main__":
    {"prep": prep, "probes": probes}[sys.argv[1]]()

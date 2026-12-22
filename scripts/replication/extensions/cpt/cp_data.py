"""A75: trap-set tables and the image cache.   python cp_data.py
Training and validation tables go to trainval/; the test tables go to sealed_test/, which only cp_score.py opens."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import cp_core as C
TRAPS = C.PRIV / "debiasing-skin/trap-sets"; RAW = Path("/root/data/isic2018/ISIC2018_Task1-2_Training_Input"); COLS = ["image", "label", "hair"]


def split_tables(k, traps=TRAPS):
    from sklearn.model_selection import train_test_split
    tr, te = (pd.read_csv(Path(traps) / f"isic_annotated_{s}{k}.csv") for s in ("train", "test")); iv, it = train_test_split(np.arange(len(te)), test_size=0.8, random_state=0); out = {}
    for s, d in (("train", tr), ("val", te.iloc[iv]), ("test", te.iloc[it])): d = d[COLS].copy(); d["image"] = d.image.str.replace(r"\.\w+$", "", regex=True); assert d.image.is_unique; out[s] = d.reset_index(drop=True)
    return out


def check_against_cbdebug(k, test, scores):
    q = scores[(scores.split == k)].drop_duplicates("image"); a = dict(zip(q.image.str.replace(r"\.\w+$", "", regex=True), q.label.astype(int))); assert a == dict(zip(test.image, test.label.astype(int))), f"split {k}: test images or labels differ from CBDebug's"


def cache(i, raw=RAW, out=None):
    from PIL import Image
    o = Path(out or C.PRIV / "images") / f"{i}.png"
    if not o.exists():
        im = Image.open(Path(raw) / f"{i}.jpg").convert("RGB"); w, h = im.size; r = C.CFG["short_side"] / min(w, h)
        if r < 1: im = im.resize((round(w * r), round(h * r)), Image.LANCZOS)
        t = o.with_suffix(".tmp"); im.save(t, format="PNG", compress_level=1); t.rename(o)
    return i


def main():
    sc = pd.read_csv(C.ROOT / "results/replication/cbdebug/cbdebug_scores.csv.gz"); ids = set()
    for d in ("trainval", "sealed_test", "images"): (C.PRIV / d).mkdir(exist_ok=True)
    for k in C.SPLITS:
        t = split_tables(k); assert [len(t[s]) for s in ("train", "val", "test")] == [1822, 154, 618]; check_against_cbdebug(k, t["test"], sc); ids |= set().union(*(set(d.image) for d in t.values()))
        assert not (set(t["test"].image) & (set(t["train"].image) | set(t["val"].image)))
        for s, d in t.items(): d.to_csv(C.PRIV / ("sealed_test" if s == "test" else "trainval") / f"split{k}_{s}.csv", index=False)
        print(k, {s: (len(d), int(d.label.sum())) for s, d in t.items()}, "train groups", np.bincount(C.group_of(t["train"].label, t["train"].hair), minlength=4).tolist(), "val groups", np.bincount(C.group_of(t["val"].label, t["val"].hair), minlength=4).tolist(), flush=True)
    with ProcessPoolExecutor(10) as ex: n = sum(1 for _ in ex.map(cache, sorted(ids), chunksize=16))
    import hashlib; h = hashlib.sha256()
    for i in sorted(ids): h.update(f"{i} {C.sha_file(C.PRIV / 'images' / f'{i}.png')}\n".encode())
    print("CACHED", n, "images; sha256 over all", h.hexdigest(), flush=True)


if __name__ == "__main__": main()

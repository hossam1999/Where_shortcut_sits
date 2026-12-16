"""Preflight for score.py on training / validation rows only (no test prediction, no marker): every block join used by T1-T5, E2 and
E5, key uniqueness, finite values, label agreement, and one small fit per test through fit_select on subsampled train / val rows."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "v8"), str(HERE.parent / "v7l_p1")]
import v11 as V
import common as C

rng = np.random.default_rng(0)


def small(i, n): return np.sort(rng.choice(i, min(n, len(i)), replace=False))


def check(tag, b, y, i, metric):
    for k, a in b.items():
        assert len(a) == len(y) and np.isfinite(a).all(), (tag, k)
    ii = {"train": small(i["train"], 800), "val": small(i["val"], 300)}
    m, Cc, s = V.fit_select(V.ARMS["A"][0](b), y, ii, 1.0, "A", metric)
    print("PREFLIGHT", tag, {k: a.shape for k, a in b.items()}, "C", Cc, metric, round(s, 3), "converged", m.converged, flush=True)


def main():
    import e6, e7
    V8 = V._v8()
    h = pd.read_csv(e6.CSV); n = list(h.image); assert h.image.is_unique
    b = {"G": V.G("ham", n), "L": V.L("ham", n)}; i = {s: np.flatnonzero((h.split == s).to_numpy()) for s in ("train", "val")}
    check("T1/T4 HAM", b, h.label.to_numpy(), i, "wf1")
    print("P ham available:", (V8.FE8 / "ham_pd_whole.npy").exists())
    d, _ = e7.ham_frame(); n = list(d.image); assert d.image.is_unique
    b = {"G": V.G("ham", n), "L": V.L("ham", n)}; i = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val")}
    check("T2 HAM", b, d.label.to_numpy(), i, "acc")
    d = pd.read_csv(e7.DATA["PAD"]); d["image"] = d.image_path.str.split("/").str[-1]; n = list(d.image); assert d.image.is_unique
    pat = d.image.str.split("_").str[1]; print("T3 test images", (d.split == "test").sum(), "patients", pat[d.split == "test"].nunique())
    tr, te = set(pat[d.split == "train"]), set(pat[d.split == "test"]); print("T3 patient overlap train/test (released split):", len(tr & te))
    b = {"G": V.G("pad_e7", n), "L": V.L("pad", n)}; i = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val")}
    check("T3 PAD (G=E7)", b, d.label.to_numpy(), i, "acc"); check("T3 PAD (G=P27)", dict(b, G=V.G("pad_p27", n)), d.label.to_numpy(), i, "acc")
    df = C.load_df(); n = list(df.image); fo = C.fold_ids(df); i = C.split_idx(df, fo, "rs0")
    check("T5 BCN", {"G": V.G("bcn", n), "L": V.L("bcn", n), "P": V.P("bcn", n)}, df.label.to_numpy(), i, "wf1")
    need, dd = V8.pad_loc_needed()
    for v in ("outside", "inside"):
        nn = list(pd.read_csv(V8.FE8 / f"padloc_{v}_names.csv").name); g, l = V.G(f"padloc_{v}", nn), V.L(f"padloc_{v}", nn)
        assert len(g) == len(l) == len(nn) and np.isfinite(g).all() and np.isfinite(l).all(); print("E5", v, g.shape, l.shape)
        nb = list(pd.read_csv(V8.FE8 / f"bcnloc_{v}_new_names.csv").name)
        if (V.GD / f"bcnloc_{v}.npy").exists():
            g, l = V.G(f"bcnloc_{v}", nb), V.L(f"bcnloc_{v}", nb); assert np.isfinite(g).all() and np.isfinite(l).all(); print("E2", v, g.shape, l.shape)
        else: print("E2", v, "G not yet extracted")
    md = dd.img_id.to_numpy(); g0 = V.G("pad_p27", list(md)); l0 = V.L("pad", list(md)); print("E5 base", g0.shape, l0.shape)
    print("PREFLIGHT_OK", flush=True)


if __name__ == "__main__":
    main()

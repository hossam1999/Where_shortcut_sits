"""A82 (docs/extensions/reader_review_20261223/PROTOCOL.md): images for a dermatologist's review.  CPU only.  No classifier score is read.
    python rr.py licences      ISIC's public metadata (licence, attribution) of every candidate
    python rr.py draw          150 images, 10 repeats, one shuffle -> private items.csv
The PDF is made by rr_pdf.py and checked by rr_check.py."""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent
for p in ("final_outputs", "loc_confirm", "natural19", "cpt", "hair_location"):
    if str(EXT / p) not in sys.path: sys.path.insert(0, str(EXT / p))
import lc, hl as H, fo_examples as FE
ROOT = lc.ROOT; DOC = ROOT / "docs/extensions/reader_review_20261223"; RES = ROOT / "results/extensions/reader_review_20261223"; WORK = Path("/workspace/data/reader_review"); HIBA = lc.PRIV / "HIBA"
SEED = 20261223; LICENCES = ("CC-0", "CC-BY", "CC-BY-NC"); GAP = 40; N_REPEAT = 10
CELLS = (("hair inside", 1, 25), ("hair inside", 0, 25), ("hair outside", 1, 25), ("hair outside", 0, 25), ("no hair", 1, 10), ("no hair", 0, 10), ("HIBA", 1, 15), ("HIBA", 0, 15))
DESCRIBED = "hair outside"                                                     # A80's six example photographs whose hair and rulers its README describes


def described(): d = pd.read_csv(ROOT / "results/extensions/final_outputs_20261223/examples/examples.csv"); s = sorted(d.isic_id[d.cell.str.startswith(DESCRIBED)].unique()); assert len(s) == 6; return s


def candidates():
    """Test images of A79's main design by hair group, and A74's eligible HIBA images.  image = key of the private files, isic_id = public ID."""
    e = pd.read_csv(H.PRIV / "design.csv", dtype={"image": str, "stratum": str}); t = set(e.image[(e.design == "main") & e.set.isin(H.TEST_SETS)]); c = pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str}); c = c[c.image.isin(t)]; g = {"inside": "hair inside", "outside": "hair outside", "free": "no hair"}
    a = pd.DataFrame({"image": c.image, "group": c.hair.map(g), "y": c.y, "row": c.row}); h = pd.read_csv(HIBA / "table.csv", dtype={"image": str}); h["row"] = np.arange(len(h)); h = h[h.feasible]; b = pd.DataFrame({"image": h.image, "group": "HIBA", "y": h.y, "row": h.row}); d = pd.concat([a, b]).reset_index(drop=True); assert d.group.notna().all()
    d["isic_id"] = d.image.str.extract(r"(ISIC_\d{7})")[0]; assert d.isic_id.notna().all() and d.isic_id.is_unique; return d


def licences(): FE.WORK = WORK; FE.lookup(candidates().isic_id)


def licence(d): m = [json.loads((WORK / f"meta/{i}.json").read_text()) if (WORK / f"meta/{i}.json").exists() else {} for i in d.isic_id]; return d.assign(licence=[q.get("copyright_license") for q in m], attribution=[q.get("attribution") for q in m])


def sample(d, rng):
    """CELLS in order, one generator, sorted IDs."""
    out = []
    for g, y, n in CELLS: p = d[(d.group == g) & (d.y == y)].sort_values("isic_id"); assert len(p) >= n, (g, y, len(p)); out.append(p.iloc[np.sort(rng.choice(len(p), n, replace=False))])
    return pd.concat(out).reset_index(drop=True)


def order(n, rep, rng, gap=GAP, batch=20000):
    """One random shuffle of n images and the repeats, drawn again until every repeat is at least `gap` items after its first showing.  Returns entries (index of image, is_repeat) in reading order."""
    N = n + len(rep)
    while True:
        P = rng.permuted(np.tile(np.arange(N), (batch, 1)), axis=1); pos = np.argsort(P, 1); ok = np.flatnonzero((pos[:, n:] - pos[:, rep] >= gap).all(1))
        if len(ok): return [(int(i), False) if i < n else (int(rep[i - n]), True) for i in P[ok[0]]]


def draw():
    d = licence(candidates()); d["allowed"] = d.licence.isin(LICENCES); d["left_out_described"] = d.isic_id.isin(described()); rep = d.groupby(["group", "y"]).agg(candidates=("image", "size"), licence_allowed=("allowed", "sum"), described_left_out=("left_out_described", "sum")); print(rep.to_string()); print(d.groupby(["group", "licence"], dropna=False).size().to_string())
    rng = np.random.default_rng(SEED); s = sample(d[d.allowed & ~d.left_out_described], rng); assert len(s) == 150 and s.isic_id.is_unique; r = np.sort(rng.choice(150, N_REPEAT, replace=False)); o = order(150, r, rng); it = s.iloc[[i for i, _ in o]].reset_index(drop=True); it.insert(0, "item", np.arange(1, 161)); it["repeat"] = [q for _, q in o]; first = it[~it.repeat].set_index("isic_id")["item"]; it["repeat_of"] = [first[q.isic_id] if q.repeat else pd.NA for q in it.itertuples()]
    q = it[it.repeat]; assert len(q) == N_REPEAT and (q["item"] - q.repeat_of >= GAP).all(); f = WORK / "items.csv"; assert not f.exists(), "drawn already"; it[["item", "image", "isic_id", "group", "y", "row", "licence", "attribution", "repeat", "repeat_of"]].to_csv(f, index=False); rep.reset_index().to_csv(WORK / "draw_counts.csv", index=False); print("DRAWN", len(it), lc.sha_file(f)); print(it.groupby(["group", "licence"]).size().to_string())


if __name__ == "__main__": {"licences": licences, "draw": draw}[sys.argv[1]]()

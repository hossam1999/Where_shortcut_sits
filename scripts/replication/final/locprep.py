"""A73 Step 1b prep (label-free renders): PAD-UFES-20 E5 location protocol (P27's split, masks, disc placements, presence seed 0;
validation presence in the training environment, as e5.py / v8conf.pad_loc_needed).  Writes lossless PNGs of P27's own images:
clean copies of every feasible image, and disc renders (P27.render, outside / inside placements) of every image that needs them.
Also writes /workspace/data/final/loc/{csv}: per position, train / val / test rows for the official probes (test = reversed or clean).
Images at /workspace/data/final/loc/{clean,outside,inside}/<stem>.png."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/replication/p27_padufes"), str(ROOT / "scripts/replication/v7l_p1"), str(ROOT / "src")]
import evaluate as P27
from wtss.synthetic import presence_vector
L = Path("/workspace/data/final/loc")


def table():
    md = pd.read_csv(P27.W / "table.csv"); d = md[md.feasible].reset_index(drop=True); pv = d.present.to_numpy().copy(); m = (d.split == "val").to_numpy()
    pv[m] = presence_vector(d.img_id[m].tolist(), d.mal[m].tolist(), 0, "train_corr"); d["present_e5"] = pv
    d["pres"] = np.where(d.split == "val", d.present_e5, d.present).astype(bool); return d


def main():
    d = table(); place = pd.read_pickle(P27.W / "place.pkl")
    for v in ("clean", "outside", "inside"): (L / v).mkdir(parents=True, exist_ok=True)
    for n, p in zip(d.img_id, d.pres):
        a = P27.load(n); st = Path(n).stem
        Image.fromarray(a).save(L / "clean" / f"{st}.png")
        if p:
            for v in ("outside", "inside"): Image.fromarray(P27.render(a, place[n][v])).save(L / v / f"{st}.png")
    for v in ("outside", "inside"):
        def path(n, p, disc): return f"data/final_loc/{v if (disc and p) else 'clean'}/{Path(n).stem}.png"
        base = d[d.split != "test"]; rows = [dict(image_path=path(n, p, True), label=int(y), split=s, diag="mal" if y else "ben") for n, p, y, s in zip(base.img_id, base.pres, base.mal, base.split)]
        t = d[d.split == "test"]
        for which, disc in (("reversed", True), ("clean", False)):
            r2 = rows + [dict(image_path=path(n, p, disc), label=int(y), split="test", diag="mal" if y else "ben") for n, p, y in zip(t.img_id, t.pres, t.mal)]
            pd.DataFrame(r2).to_csv(L / f"{v}_{which}.csv", index=False)
    d.to_csv(L / "table_e5.csv", index=False)
    print("LOCPREP_DONE", len(d), "disc images", int(d.pres.sum()), d.groupby("split").pres.mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main()

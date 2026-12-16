"""A73 Step 1b: the three paper probes refitted on the E5 disc data with their own code (DermFM-Zero-Open: v13open.their = their
linear_eval.py unchanged; DermLIP: e7.their = Derm1M's linear_eval.py unchanged), on /workspace/data/final/loc/{pos}_{which}.csv
(train / val = E5 training-environment presence; test = reversed or clean).  Saves P(class 1) per test image."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "v13"), str(HERE.parent / "v7l_p1")]
L = Path("/workspace/data/final/loc")
probe, pos, which = sys.argv[1:4]; csv = L / f"{pos}_{which}.csv"; tag = f"final_loc_{probe}_{pos}_{which}"
import v13open, e7
od = (v13open.OUT if probe == "Open" else e7.OUT) / tag; done = od / f"{csv.stem}.csv"
if done.exists() and (od / f"{tag}_results.csv").exists():                 # their run already completed: read its outputs
    res, pred = pd.read_csv(od / f"{tag}_results.csv").iloc[-1].to_dict(), pd.read_csv(done)
elif probe == "Open":
    res, pred = v13open.their(str(csv), tag)
else:
    res, pred = e7.their(probe, str(csv), tag)
t = pd.read_csv(csv); t = t[t.split == "test"]; names = [Path(p).name for p in t.image_path]
p = pred.assign(image=pred.filename.astype(str).str.split("/").str[-1]).set_index("image").loc[names]
p1 = p["probability"].to_numpy() if "probability" in p else p["probability_class_1"].to_numpy()     # binary: their 'probability' = P(class 1)
pd.DataFrame({"image": names, "p1": p1}).to_csv(L / f"probe_{probe}_{pos}_{which}.csv", index=False)
print("LOCPROBE_DONE", probe, pos, which, res, flush=True)

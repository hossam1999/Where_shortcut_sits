"""A73 Step 1b: the three paper probes refitted on the E5 disc data with their own code (DermFM-Zero-Open: v13open.their = their
linear_eval.py unchanged; DermLIP: e7.their = Derm1M's linear_eval.py unchanged), on /workspace/data/final/loc/{pos}_{which}.csv
(train / val = E5 training-environment presence; test = reversed or clean).  Saves P(class 1) per test image."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "v13"), str(HERE.parent / "v7l_p1")]
L = Path("/workspace/data/final/loc")
probe, pos, which = sys.argv[1:4]; csv = L / f"{pos}_{which}.csv"; tag = f"final_loc_{probe}_{pos}_{which}"
if probe == "Open":
    import v13open; res, pred = v13open.their(str(csv), tag)
else:
    import e7; res, pred = e7.their(probe, str(csv), tag)
import e7
t = pd.read_csv(csv); t = t[t.split == "test"]; P = e7.probs_of(pred, [Path(p).name for p in t.image_path])
pd.DataFrame({"image": [Path(p).stem + ".png" for p in t.image_path], "p1": P[:, 1]}).to_csv(L / f"probe_{probe}_{pos}_{which}.csv", index=False)
print("LOCPROBE_DONE", probe, pos, which, res, flush=True)

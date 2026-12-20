"""Clean-image PanDerm-L features for MILK10k, started early to keep the GPU busy while placement runs on the CPU.
Identical code path to milk.py feat ('milk_clean' set): pdfeat.run with the same loader; milk.py feat then skips the existing file."""
import sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["/workspace/milk10k_v1", "/workspace/wt_ext/scripts/replication/final"]
import milk as M, pdfeat
from PIL import Image
d = M.table(); assert all(Path(p).exists() for p in d.file); fm = dict(zip(d.key, d.file))
pdfeat.OUT = M.OUT / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True)
pdfeat.loaders = lambda name: (d.key.tolist(), lambda n: np.asarray(Image.open(fm[n]).convert("RGB")))
pdfeat.run("milk_clean")
M.log({"event": "milk_clean features extracted early (GPU idle during placement)", "sha256": M.sha(M.OUT / "pd" / "milk_clean.npz")})

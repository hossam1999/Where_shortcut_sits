import os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
R = Path(__file__).resolve().parents[3]
for p in ("tests/extensions/combined_method", "scripts/replication/extensions/matched_whole"): sys.path.insert(0, str(R / p))

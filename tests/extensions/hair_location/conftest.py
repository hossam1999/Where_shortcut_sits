import os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/replication/extensions/hair_location"))

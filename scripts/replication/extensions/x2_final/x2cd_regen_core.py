"""Core-only regeneration for X2-C / X2-D (author instruction 2026-12-20: optional extras cancelled; the registered `regen` would also
rebuild the cancelled optional table, so it is not used).  Rebuilds x2cd_family / results / verdict for one tag from saved private
predictions with the registered build() (no fit) and compares exactly.

    python x2cd_regen_core.py c     # X2-C tables
    python x2cd_regen_core.py cd    # X2-C + X2-D tables
"""
import sys, json, time
import importlib.util as ilu
from pathlib import Path
TAG = sys.argv[1]; sys.argv = ["x2cd_run.py", "regen_core"]
sp = ilu.spec_from_file_location("x2cd_run_frozen", Path(__file__).resolve().parent / "x2cd_run.py"); M = ilu.module_from_spec(sp); sp.loader.exec_module(M)
import pandas as pd, numpy as np
modes = {"c": ("X2-C",), "cd": ("X2-C", "X2-D")}[TAG]; keep = M.RES3; out = M.PRIV3 / "regen"; out.mkdir(parents=True, exist_ok=True)
with M.R.Lock(path=M.PRIV3 / f"run_x2cd_regen_{TAG}.lock"):
    M.RES3 = out; M.build(modes, TAG); M.RES3 = keep
chk = []
for t in (f"x2cd_family_{TAG}.csv", f"x2cd_results_{TAG}.csv"): chk.append({"table": t, **M.x1._cmp(pd.read_csv(out / t), pd.read_csv(keep / t))})
a, b = json.load(open(out / f"x2cd_verdict_{TAG}.json")), json.load(open(keep / f"x2cd_verdict_{TAG}.json"))
chk.append({"table": f"x2cd_verdict_{TAG}.json", "same_shape": a == b, "max_abs_diff": 0.0 if a == b else np.nan, "text_mismatches": 0 if a == b else 1})
d = pd.DataFrame(chk); d.insert(0, "checked_utc", time.strftime("%F %H:%M", time.gmtime())); d.to_csv(keep / f"x2cd_regen_check_{TAG}.csv", index=False); print(d.to_string())

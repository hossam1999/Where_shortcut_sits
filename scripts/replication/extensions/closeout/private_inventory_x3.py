"""Private inventory for X3 (and an environment record), reusing x2_final/private_inventory.py unchanged (loaded by path).
    python private_inventory_x3.py -> results/extensions/x3/x3_private_inventory.json, results/extensions/closeout/environment.json"""
import importlib.util as ilu, json, subprocess, sys, platform
from pathlib import Path
HERE = Path(__file__).resolve().parent
sp = ilu.spec_from_file_location("x2f_inventory", HERE.parent / "x2_final/private_inventory.py"); M = ilu.module_from_spec(sp); sp.loader.exec_module(M)
M.STORES["x3"] = (Path("/workspace/data/extensions/x3"), M.ROOT / "results/extensions/x3/x3_private_inventory.json"); M.main("x3")
pk = {p: subprocess.run([sys.executable, "-c", f"import {p};print({p}.__version__)"], capture_output=True, text=True).stdout.strip() for p in ("numpy", "scipy", "pandas", "sklearn")}
try: vol = json.loads(subprocess.run(["vast-capabilities"], capture_output=True, text=True).stdout)["instance"].get("workspace_is_volume")
except Exception as e: vol = f"unknown ({type(e).__name__})"
env = {"python": platform.python_version(), "packages": pk, "cpu_quota": open("/sys/fs/cgroup/cpu.max").read().strip(), "workspace_is_volume": vol,
       "private_stores": ["/workspace/data/extensions/x2", "/workspace/data/extensions/x2_final", "/workspace/data/extensions/x3", "/workspace/data/extensions/x1_followup", "/workspace/data/final"],
       "durable_copy": "No off-instance copy of the private stores was made or verified in this session (uploads of private data are not authorized). BACKUP GAP: if the instance is recycled or destroyed, private predictions, checkpoints and markers are lost unless the owner copies them first."}
(M.ROOT / "results/extensions/closeout").mkdir(parents=True, exist_ok=True); json.dump(env, open(M.ROOT / "results/extensions/closeout/environment.json", "w"), indent=1); print(env)

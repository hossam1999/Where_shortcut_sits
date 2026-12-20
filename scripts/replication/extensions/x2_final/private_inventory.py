"""Private artifact inventory (aggregate names, sizes, sha256 only; no content) for the X2 and X2-C/D private stores.

    python private_inventory.py x2        -> results/extensions/x2/x2_private_inventory.json
    python private_inventory.py x2_final  -> results/extensions/x2_final/x2cd_private_inventory.json
"""
import sys, json, hashlib, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
STORES = {"x2": (Path("/workspace/data/extensions/x2"), ROOT / "results/extensions/x2/x2_private_inventory.json"),
          "x2_final": (Path("/workspace/data/extensions/x2_final"), ROOT / "results/extensions/x2_final/x2cd_private_inventory.json")}


def kind(p):
    s = str(p)
    for k in ("checkpoints", "markers", "regen"):
        if f"/{k}/" in s: return k
    if p.name.startswith("preds_"): return "row-level predictions"
    if p.suffix in (".lock",): return "lock"
    if p.suffix in (".sh",): return "waiter script"
    return "record"


def main(name):
    root, out = STORES[name]; files = []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
        files.append({"path": str(p.relative_to(root)), "kind": kind(p), "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    by = {}
    for f in files: by.setdefault(f["kind"], [0, 0]); by[f["kind"]][0] += 1; by[f["kind"]][1] += f["bytes"]
    rec = {"store": name, "root": str(root), "made_utc": time.strftime("%F %H:%M", time.gmtime()), "n_files": len(files), "bytes": sum(f["bytes"] for f in files),
           "by_kind": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(by.items())}, "files": files,
           "note": "Private, not uploaded: row-level predictions, numeric model states, checkpoints, markers and logs stay on the instance. Names are split / arm / table ids; no image, feature or patient-level content."}
    out.parent.mkdir(parents=True, exist_ok=True); json.dump(rec, open(out, "w"), indent=1); print(out, rec["n_files"], rec["bytes"], rec["by_kind"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "x2")

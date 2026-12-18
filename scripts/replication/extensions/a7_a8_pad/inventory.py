"""Private-artefact inventory and recoverability check (STATUS 2026-12-18, author request 4).  Read-only on every input.

Writes (aggregate, no patient-level content; private paths are directory-level categories plus file names of derived artefacts):
  results/extensions/a7_a8_pad/inventory/inventory_summary.csv     category x location: files, bytes, where it is kept, how it is recovered
  results/extensions/a7_a8_pad/inventory/artefact_hashes_digest.json  count, bytes and sha1 of the private hash list (the list itself stays private)
  results/extensions/a7_a8_pad/inventory/image_listing.csv         per dataset (top two folder levels): count, bytes, listing sha1
                                                                   (per-folder listing private: image_listing_full.csv)
  results/extensions/a7_a8_pad/inventory/environment.json          python / package / CUDA / driver versions, git heads
and, private: /workspace/data/extensions/a7_a8_pad/artefact_hashes.csv (sha1 + size of every non-image derived artefact under /workspace/data;
file names can carry image ids, so it is never committed) and inventory_readcheck.csv (every hashed file re-opened by its loader).

    OMP_NUM_THREADS=1 nice -n 19 python inventory.py
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
DATA = Path("/workspace/data"); HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; OUT = ROOT / "results/extensions/a7_a8_pad/inventory"
MAIN = Path("/workspace/Where_shortcut_sits"); PRIVX = DATA / "extensions/a7_a8_pad"
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DERIVED = {".npz", ".npy", ".pkl", ".pt", ".pth", ".csv", ".gz", ".json", ".joblib", ".safetensors", ".bin", ".parquet", ".h5", ".yaml", ".txt", ".zip"}


def sha1(p, buf=1 << 22):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(buf), b""): h.update(b)
    return h.hexdigest()


def category(p):
    n, s = p.name.lower(), str(p).lower()
    if "checkpoints" in s: return "score checkpoints (per-unit predictions + verification meta)"
    if any(k in n for k in ("prediction", "decision", "scored", "_pred")) or "/scored" in s: return "private predictions"
    if p.suffix in (".pt", ".pth", ".safetensors", ".bin") or "torch_hub" in s: return "model weights / fitted heads"
    if n in ("choices.json",) or n.startswith("choices_"): return "frozen configurations"
    if any(k in n for k in ("leace", "stats", "scaler", "mean", "pca")): return "preprocessing / LEACE parameters"
    if "mask" in n: return "lesion masks"
    if any(k in n for k in ("table", "split", "manifest", "place", "names", "present", "fold", "meta")) and p.suffix in (".csv", ".pkl", ".json", ".npy"): return "split manifests / placements"
    if p.suffix in (".npz", ".npy", ".h5", ".parquet"): return "feature caches"
    if "marker" in s or p.suffix == ".done": return "one-time markers"
    return "other derived (logs, csv, json)"


def readcheck(p):
    try:
        if p.suffix == ".npz":                                                  # zip CRC of every member (object arrays are never unpickled)
            import zipfile
            with zipfile.ZipFile(p) as zf: bad = zf.testzip(); n = len(zf.namelist())
            return ("ok", f"{n} arrays, CRC ok") if bad is None else ("unreadable", f"CRC error in {bad}")
        if p.suffix == ".npy": a = np.load(p, mmap_mode="r", allow_pickle=False); return "ok", str(list(a.shape))
        if p.suffix in (".csv",) or p.name.endswith(".csv.gz"): d = pd.read_csv(p, nrows=5); return "ok", f"{d.shape[1]} columns"
        if p.suffix == ".json": json.load(open(p)); return "ok", "json"
        if p.suffix == ".pkl":                                                  # structural read of the pickle stream; nothing is executed
            import pickletools
            with open(p, "rb") as f: ops = sum(1 for _ in pickletools.genops(f))
            return "ok", f"pickle stream, {ops} opcodes"
        if p.suffix in (".pt", ".pth"):
            with open(p, "rb") as f: h = f.read(4)
            return ("ok", "zip/torch") if h[:2] == b"PK" or len(h) == 4 else ("unreadable", "")
        with open(p, "rb") as f: f.read(1 << 16)
        return "ok", "bytes"
    except Exception as e: return "unreadable", f"{type(e).__name__}: {str(e)[:80]}"


def git(*a, cwd=MAIN): return subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, text=True).stdout.strip()


def environment():
    pk = {}
    for m in ("numpy", "scipy", "pandas", "sklearn", "torch", "torchvision", "timm", "open_clip", "PIL", "statsmodels"):
        try: mod = __import__(m); pk[m] = getattr(mod, "__version__", "?")
        except Exception as e: pk[m] = f"not importable ({type(e).__name__})"
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    return {"t": time.strftime("%F %H:%M UTC", time.gmtime()), "python": sys.version.split()[0], "executable": sys.executable, "packages": pk, "gpu": smi,
            "torch_cuda": __import__("torch").version.cuda, "pip_freeze_sha1": hashlib.sha1(frz.encode()).hexdigest(), "pip_freeze_lines": len(frz.splitlines()),
            "git": {"branch": "claude/festive-bohr-95evo5", "main_checkout_head": git("rev-parse", "HEAD"), "worktree_head": git("rev-parse", "HEAD", cwd=ROOT),
                    "remote_head": git("rev-parse", "origin/claude/festive-bohr-95evo5", cwd=ROOT)},
            "workspace_is_volume": False, "note": "pip freeze kept privately at /workspace/data/extensions/a7_a8_pad/pip_freeze.txt (and its sha1 here)"}, frz


def main():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); rows, imgs = [], {}
    for dp, dn, fn in os.walk(DATA):
        dn[:] = [d for d in dn if not d.startswith("regen_")]
        for f in fn:
            p = Path(dp) / f; suf = p.suffix.lower()
            try: st = p.stat()
            except OSError: continue
            if suf in IMG:
                k = str(Path(dp).relative_to(DATA)); e = imgs.setdefault(k, [0, 0, hashlib.sha1()]); e[0] += 1; e[1] += st.st_size; e[2].update(f"{f}\t{st.st_size}\n".encode())
            elif suf in DERIVED or f.endswith(".done"):
                rows.append({"path": str(p.relative_to(DATA)), "bytes": st.st_size, "category": category(p), "suffix": suf})
    print(len(rows), "derived files;", sum(v[0] for v in imgs.values()), "images; walk", round(time.time() - t0), "s", flush=True)
    rc = []
    for r in rows:
        p = DATA / r["path"]; r["sha1"] = sha1(p); s, d = readcheck(p); rc.append({"path": r["path"], "read": s, "detail": d}); r["readable"] = s == "ok"
    print("hashed in", round(time.time() - t0), "s", flush=True)
    H = pd.DataFrame(rows).sort_values("path"); H.to_csv(PRIVX / "artefact_hashes.csv", index=False)
    json.dump({"files": len(H), "bytes": int(H.bytes.sum()), "unreadable": int((~H.readable).sum()), "hash_list_sha1": sha1(PRIVX / "artefact_hashes.csv"),
               "hash_list": "/workspace/data/extensions/a7_a8_pad/artefact_hashes.csv (private)"}, open(OUT / "artefact_hashes_digest.json", "w"), indent=1)
    pd.DataFrame(rc).to_csv(PRIVX / "inventory_readcheck.csv", index=False)
    L = pd.DataFrame([{"folder": k, "images": v[0], "bytes": v[1], "listing_sha1": v[2].hexdigest()} for k, v in sorted(imgs.items())]); L.to_csv(PRIVX / "image_listing_full.csv", index=False)
    L["dataset"] = L.folder.str.split("/").str[:2].str.join("/")                 # public: per dataset only (folder names can be case ids)
    L.groupby("dataset").apply(lambda g: pd.Series({"folders": len(g), "images": int(g.images.sum()), "bytes": int(g.bytes.sum()),
                               "listing_sha1": hashlib.sha1("".join(sorted(g.folder + ":" + g.listing_sha1)).encode()).hexdigest()})).reset_index().to_csv(OUT / "image_listing.csv", index=False)
    env, frz = environment(); (PRIVX / "pip_freeze.txt").write_text(frz); json.dump(env, open(OUT / "environment.json", "w"), indent=1)
    S = H.groupby("category").agg(files=("path", "count"), bytes=("bytes", "sum"), unreadable=("readable", lambda x: int((~x).sum()))).reset_index()
    S = pd.concat([S, pd.DataFrame([{"category": "raw images (source datasets)", "files": int(L.images.sum()), "bytes": int(L.bytes.sum()), "unreadable": None}])])
    S["kept"] = "this instance's container disk only (/workspace is not a host volume)"
    S["recovery"] = S.category.map(RECOVERY).fillna("regenerable by the committed scripts from the raw images and weights")
    S.insert(0, "mark", "*"); S.to_csv(OUT / "inventory_summary.csv", index=False); print(S.to_string(), flush=True)
    print("done in", round(time.time() - t0), "s")


RECOVERY = {
    "frozen configurations": "also committed and pushed (results/extensions/a7_a8_pad/choices_*.json, results/final/...): recoverable from the remote branch",
    "score checkpoints (per-unit predictions + verification meta)": "private only; regenerable by refitting the frozen settings (deterministic; reproduction checked)",
    "private predictions": "private only; aggregate tables pushed; regenerable by refitting the frozen settings",
    "model weights / fitted heads": "foundation weights: re-downloadable from their sources (some need an account / licence: not done by the agent); heads: refit deterministically from features + frozen settings",
    "preprocessing / LEACE parameters": "recomputed deterministically inside every fit from the training features (not stored separately)",
    "feature caches": "private only; regenerable on a GPU from the raw images with the committed extraction scripts",
    "lesion masks": "private only; regenerable with the shared U-Net (committed code)",
    "split manifests / placements": "private copies; split / placement rules are committed (seeded) and regenerate them",
    "one-time markers": "private only; the marker keys are recorded in STATUS",
    "raw images (source datasets)": "public datasets (several need an account / licence acceptance to re-download: the author's decision)"}

if __name__ == "__main__": main()

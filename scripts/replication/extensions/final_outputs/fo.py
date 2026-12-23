"""A80 (docs/extensions/final_outputs_20261223/PROTOCOL.md): shared code.  Column whitelist, anonymous groups, deterministic gzip, hashes."""
import gzip, hashlib, io, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; ROOT = HERE.parents[3]; PRED = ROOT / "results/predictions"; RES = ROOT / "results/extensions/final_outputs_20261223"; DOC = ROOT / "docs/extensions/final_outputs_20261223"; DATA = Path("/workspace/data")
COLUMNS = ("image", "study", "split", "fold", "model", "train_condition", "test_condition", "label", "score", "group"); REQUIRED = {"image", "study", "model", "train_condition", "test_condition", "label", "score"}
MAX_FILE, MAX_ALL = 50_000_000, 100_000_000; IMAGE_ID = re.compile(r"ISIC_\d{7}(_downsampled)?(\.\w{3,4})?")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def anonymous(groups):
    """Anonymous numbers 0..n-1 in the sort order of the original names, so that a bootstrap that sorts its units makes the same draws.  Returns {name: number}."""
    return {g: i for i, g in enumerate(sorted({str(q) for q in groups}))}


def check_table(d):
    """Only allowed columns, public image IDs, numeric anonymous groups, binary labels, finite scores."""
    extra = set(d.columns) - set(COLUMNS)
    if extra or not REQUIRED <= set(d.columns) or not ({"split", "fold"} & set(d.columns)): raise ValueError(f"columns not allowed or missing: {sorted(extra)}")
    if not all(IMAGE_ID.fullmatch(i) for i in d.image.astype(str).unique()): raise ValueError("an image ID is not a public ISIC ID")
    if "group" in d and not (pd.api.types.is_integer_dtype(d.group) and d.group.min() >= 0): raise ValueError("groups must be anonymous numbers")
    if not set(d.label.unique()) <= {0, 1} or not np.isfinite(d.score.astype(float)).all(): raise ValueError("labels or scores")
    for c in ("study", "model", "train_condition", "test_condition"):
        if d[c].astype(str).str.contains(r"/|\\|IP_|IL_|HAM_|BCN_|MSK", regex=True).any(): raise ValueError(f"{c} holds a path or an identifier")
    return d


def write_gz(d, p):
    """Deterministic csv.gz (no time stamp, no file name)."""
    b = io.BytesIO()
    with gzip.GzipFile(fileobj=b, mode="wb", mtime=0, compresslevel=9) as z: z.write(d.to_csv(index=False).encode())
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b.getvalue()); assert p.stat().st_size < MAX_FILE; return sha(p)


def git(*a): return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

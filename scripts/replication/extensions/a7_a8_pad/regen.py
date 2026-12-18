"""Regeneration check (STATUS 2026-12-18, author request 6): rebuild a scored study's aggregate tables from its saved per-unit predictions
only, and compare them with the committed tables.  No fit, no selection and no new prediction is possible here: the checkpoint reader
refuses any unit it does not already hold (and never writes), so the study's training code is never reached.  Outputs go to a scratch
copy of the results folder and a scratch private folder (symlinked inputs, copied prediction files); nothing committed or private is
overwritten, no marker is touched, nothing is pushed and STATUS is not written.

    python regen.py <study> [<study> ...]        # b2, a7, a8, a7_p3, a8_p3 (scored studies only)
"""
import os, sys, json, shutil, tempfile
from pathlib import Path
import numpy as np, pandas as pd
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R


class ReadOnlyCheckpoints(R.Checkpoints):
    """Verified saved units only: a missing unit is an error (it would need a fit), and nothing is ever written."""
    def run(self, unit, meta, fn):
        r = self.get(unit, meta)
        if r is None: raise RuntimeError(f"regen refused: unit {unit} has no saved predictions (would need a fit)")
        self.reused.append(unit); return r

    def put(self, *a, **k): raise RuntimeError("regen never writes checkpoints")


def outputs(study):
    return {"b2": ["b2_results.csv", "b2_contrasts.csv", "b2_probability_metrics.csv"], "a7": ["a7_results.csv"], "a7_p3": ["a7_p3_results.csv"],
            "a8": ["a8_results.csv"], "a8_p3": ["a8_p3_results.csv"]}[study]


PRIVATE = {"b2": ["b2_decisions.csv.gz"], "a7": ["a7_predictions.csv.gz"], "a7_p3": ["a7_p3_predictions.csv.gz"],
           "a8": ["a8_predictions_pad.csv.gz", "a8_predictions_bcn.csv.gz"], "a8_p3": ["a8_p3_predictions_ham.csv.gz", "a8_p3_predictions_cbd.csv.gz"]}


def compare(a, b):
    """(identical, max |numeric diff|, note) of two result tables (same rows, same order)."""
    if list(a.columns) != list(b.columns) or len(a) != len(b): return False, None, f"shape / columns differ ({a.shape} vs {b.shape})"
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    oth = [c for c in a.columns if c not in num]
    same_oth = all(a[c].fillna("<NA>").astype(str).equals(b[c].fillna("<NA>").astype(str)) for c in oth)
    d = 0.0
    for c in num:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float); nan = np.isnan(x) | np.isnan(y)
        if (np.isnan(x) != np.isnan(y)).any(): return False, None, f"missing values differ in {c}"
        if (~nan).any(): d = max(d, float(np.abs(x[~nan] - y[~nan]).max()))
    return bool(same_oth and d == 0.0), d, ("" if same_oth else "text columns differ")


def regen(study, keep=None):
    import stages as St, data as Dt
    ch = json.load(open(R.RESX / f"choices_{study}.json"))
    mk = R.Marker(R.marker_key(study, "all", "all", "all", ch))
    if mk.state() != "done": raise SystemExit(f"regen refused: {study} is not scored (marker {mk.state()})")
    tmp = Path(keep or tempfile.mkdtemp(prefix=f"regen_{study}_", dir="/workspace/data/extensions")); resx, priv = tmp / "resx", tmp / "priv"
    shutil.copytree(R.RESX, resx); priv.mkdir()
    for p in R.PRIV.iterdir():                                                  # directories: read-only use; top-level files: copies
        if p.is_dir(): (priv / p.name).symlink_to(p)
        elif p.suffix == ".gz": shutil.copy2(p, priv / p.name)
    for m in [R, St, Dt] + ([sys.modules["p4"]] if "p4" in sys.modules else []):
        if hasattr(m, "PRIV"): m.PRIV = priv
        if hasattr(m, "RESX"): m.RESX = resx
    R.status = lambda msg: print("(status not written)", msg[:120]); R.manifest_add = lambda *a, **k: None
    ck = ReadOnlyCheckpoints(study, root=priv / "checkpoints")
    {"b2": St._score_b2, "a7": St._score_a7, "a7_p3": St._score_a7, "a8": St._score_a8, "a8_p3": St._score_a8}[study](ch, study, ck)
    rows = []
    for f in outputs(study):
        ok, d, note = compare(pd.read_csv(ROOT_RESX / f), pd.read_csv(resx / f))
        rows.append({"study": study, "table": f, "identical": ok, "max_abs_diff": d, "note": note, "units_reused": len(ck.reused), "units_computed": 0})
    for name in PRIVATE[study]:                                                 # regenerated private prediction files vs the originals
        o, p = ROOT_PRIV / name, priv / name
        if o.exists():
            ok, d, note = compare(pd.read_csv(o), pd.read_csv(p)); rows.append({"study": study, "table": f"(private) {p.name}", "identical": ok, "max_abs_diff": d, "note": note})
    shutil.rmtree(tmp)
    return rows


ROOT_RESX, ROOT_PRIV = R.RESX, R.PRIV

if __name__ == "__main__":
    out = []
    for s in sys.argv[1:]: out += regen(s); print(pd.DataFrame(out).to_string(), flush=True)
    f = ROOT_RESX / "regeneration_check.csv"; old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    new = pd.DataFrame(out); new.insert(0, "mark", "*")
    pd.concat([old[~old.study.isin(new.study)] if len(old) else old, new]).to_csv(f, index=False); print("wrote", f)

"""A80, last step.   python fo_clone.py manifest          sha256 of every file A80 added (results/extensions/final_outputs_20261223/manifest.json)
    python fo_clone.py check <clone>      in a fresh clone: every file against its hash, and the primary contrasts of A74-A79 recomputed with the clone's own code and files; opening anything under /workspace/data is an error"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
MAN = RES / "manifest.json"; PLACES = ("results/predictions", "results/extensions/final_outputs_20261223", "scripts/replication/extensions/final_outputs", "tests/extensions/final_outputs", "docs/extensions/final_outputs_20261223/REPORT.md"); STUDIES = ("A74", "A75", "A76", "A77", "A78", "A79")
GUARD = "import sys, runpy\ndef h(e, a):\n    if e == 'open' and str(a[0]).startswith('/workspace/data'): raise PermissionError('private file: ' + str(a[0]))\nsys.addaudithook(h); s = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_path(s, run_name='__main__')\n"


def files(root): return sorted(f for f in subprocess.run(["git", "ls-files", *PLACES], cwd=root, capture_output=True, text=True, check=True).stdout.split("\n") if f and not f.endswith("final_outputs_20261223/manifest.json"))


def manifest(): F = files(ROOT); MAN.write_text(json.dumps({"files": {f: {"sha256": sha(ROOT / f), "bytes": (ROOT / f).stat().st_size} for f in F}}, indent=1)); print("MANIFEST", len(F), "files", sum((ROOT / f).stat().st_size for f in F), "bytes")


def check(clone):
    c = Path(clone).resolve(); assert str(c) != "/workspace/Where_shortcut_sits", "that is the working copy"; M = json.load(open(c / MAN.relative_to(ROOT)))["files"]; F = files(c); assert set(F) == set(M), set(F) ^ set(M); bad = [f for f in F if sha(c / f) != M[f]["sha256"]]; assert not bad, bad; print("HASHES_OK", len(F), "files")
    part, out = c.parent / "fo_part", c.parent / "recomputed.csv"; part.mkdir(exist_ok=True); s = str(c / "scripts/replication/extensions/final_outputs/fo_check.py"); env = {**os.environ, "FO_PART": str(part), "FO_OUT": str(out), "OMP_NUM_THREADS": "2"}; g = c.parent / "guard.py"; g.write_text(GUARD)
    P = [(a, subprocess.Popen([sys.executable, str(g), s, a], cwd=c, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for a in STUDIES]
    for a, p in P: t = p.communicate()[0]; assert p.returncode == 0, (a, t[-1500:]); print(a, "recomputed from the clone")
    r = subprocess.run([sys.executable, str(g), s, "merge"], cwd=c, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr; old = pd.read_csv(c / "results/predictions/recomputed_primary_contrasts.csv"); new = pd.read_csv(out); num = [q for q in old if pd.api.types.is_float_dtype(old[q])]; assert len(old) == len(new) and np.allclose(old[num], new[num], atol=1e-12, equal_nan=True); print("CLONE_OK", len(new), "rows of primary contrasts equal the committed table")
    r = subprocess.run([sys.executable, str(g), str(c / "scripts/replication/extensions/final_outputs/fo_bcn.py"), "recompute"], cwd=c, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]; print(r.stdout.strip())


if __name__ == "__main__": manifest() if sys.argv[1] == "manifest" else check(sys.argv[2])

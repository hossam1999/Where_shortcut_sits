"""A81 step 4, last part: tables from stats.json, and the check of a fresh clone.  Nothing is fitted or scored here.
    python el_report.py tables          results.csv, per_fold.csv, tables.md
    python el_report.py manifest        manifest.json: sha256 of every committed A81 file
    python el_report.py clone <dir>     in a fresh clone: every hash, then the statistics and tables rebuilt while anything under /workspace/data is blocked"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import el as L
NAME = {"PD": "PanDerm-L (A74, A79)", **{e: v["name"] for e, v in L.ENC.items()}}; ORDER = ("PD", "DL", "DINO"); PLACES = ("scripts/replication/extensions/encoder_location", "tests/extensions/encoder_location", "results/extensions/encoder_location_20261223", "results/predictions/A81_encoder_location", "docs/extensions/encoder_location_20261223"); MAN = L.RES / "manifest.json"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); ci = lambda r, a="lo95", b="hi95", s="": f"{r['estimate']:{s}.3f} [{r[a]:.3f}, {r[b]:.3f}]"
CROP = "resize 256, centre crop 224, ImageNet mean and standard deviation"
SEES = {("HIBA", "DINO"): CROP, ("hair", "DINO"): CROP, ("HIBA", "DL"): "whole image: resize 224 bicubic, no crop, CLIP mean and standard deviation (model repository)", ("hair", "DL"): "centre crop: resize 256 bilinear, crop 224, ImageNet mean, nearly the same standard deviation (authors' probe code)"}
FAMILY = {"disc": ("For the added disc in HIBA, the effect did not depend on the encoder tested", "The main claim for added marks is limited to the encoders and data sets where it held, in the abstract as well"), "hair": ("The hair claim may be made for three encoders", "The abstract says for which encoders the effect held with natural hair")}


def family(S):
    """The registered wording for each pair of tests; both encoders must be there."""
    out = {}
    for f, p in (("disc", "HIBA"), ("hair", "hair")): r = [S[p][e]["rows"][0] for e in L.ENC]; ok = all(x["n_valid"] >= L.MIN_VALID and x["lo9875"] > 0 for x in r); out[f] = FAMILY[f][0 if ok else 1]
    return out


def get(S, p, e, kind, q): r = [x for x in S[p][e]["rows"] if x["kind"] == kind and x["quantity"] == q]; assert len(r) == 1, (p, e, kind, q, len(r)); return r[0]


def grid(head, rows): return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def tables(S):
    E = [e for e in ORDER if e in S["HIBA"]]; o = ["### The four primary tests", ""]; prim = {p: S[p]["PD"]["rows"][0]["quantity"] for p in L.PARTS}
    o += grid(["Label", "Data set", "Encoder", "Input transform", "Interaction I [98.75 % interval]", "Valid draws", "Folds above 0", "Informative", "Result"], [["*", L.PLACE[p], NAME[e], SEES[p, e], ci(r, "lo9875", "hi9875"), f"{r['n_valid']:,}", f"{sum(x['value'] > 0 for x in S[p][e]['per_fold'] if x['quantity'] == q)} of 5", "**uninformative**" if S[p][e]["uninformative"] else "yes", r["result"]] for p in L.PARTS for e in E if e != "PD" for r in [S[p][e]["rows"][0]] for q in ["I" if p == "HIBA" else r["quantity"]]])
    o += ["PanDerm-L's I from the committed predictions, for comparison: " + "; ".join(f"{L.PLACE[p]} {ci(S[p]['PD']['rows'][0], 'lo9875', 'hi9875')}" for p in L.PARTS) + " (98.75 %).", "", "### PanDerm-L's interaction minus the encoder's (paired, 95 %)", ""]
    o += grid(["Label", "Data set", *(NAME[e] for e in E if e != "PD")], [["*", L.PLACE[p], *(ci(get(S, p, e, "encoder difference", "I(PanDerm-L) - I"), s="+") for e in E if e != "PD")] for p in L.PARTS])
    if "DL" in E: o += ["DermLIP's two rows use different transforms, so its HIBA and hair interactions are not compared in size. In HIBA its difference from PanDerm-L also includes the different transform (PanDerm-L sees the centre crop).", ""]
    for p in L.PARTS:
        if "DL" in E: o += [f"*{L.PLACE[p]}, tables below: DermLIP's input is the {SEES[p, 'DL']}.*", ""]
        for kind, t in (("auroc", "AUROC, mean of five folds"), ("loss", "Loss (outside minus inside)"), ("contrast", "Interaction of N0, and masking against the whole image"), ("balanced accuracy at 0.5", "Balanced accuracy at 0.5")):
            q = [x["quantity"] for x in S[p]["PD"]["rows"] if x["kind"] == kind]
            if q: o += [f"### {L.PLACE[p]}: {t} [95 % interval]", ""] + grid(["Label", "Quantity", *(NAME[e] for e in E)], [["*", n, *(ci(get(S, p, e, kind, n)) for e in E)] for n in q])
        k = "I" if p == "HIBA" else prim[p]; o += [f"### {L.PLACE[p]}: I in each test fold", ""] + grid(["Label", "Encoder", *(f"Fold {i}" for i in range(5))], [["*", NAME[e], *(f"{[x['value'] for x in S[p][e]['per_fold'] if x['fold'] == i and x['quantity'] == k][0]:.3f}" for i in range(5))] for e in E])
    return "\n".join(o)


def frames(S): f = lambda key: pd.DataFrame([{"part": p, "encoder": NAME[e], **r} for p in L.PARTS for e in ORDER if e in S[p] for r in S[p][e][key]]); return f("rows"), f("per_fold")


def build(S, out): r, f = frames(S); r.to_csv(out / "results.csv", index=False); f.to_csv(out / "per_fold.csv", index=False); (out / "tables.md").write_text(tables(S)); return [out / n for n in ("results.csv", "per_fold.csv", "tables.md")]


def files(root): return sorted(f for f in subprocess.run(["git", "ls-files", *PLACES], cwd=root, capture_output=True, text=True, check=True).stdout.split("\n") if f and f != MAN.relative_to(L.ROOT).as_posix())


def manifest(): F = files(L.ROOT); MAN.write_text(json.dumps({"files": {f: sha(L.ROOT / f) for f in F}}, indent=1)); print("MANIFEST", len(F), "files")


GUARD = "import sys, runpy\ndef h(e, a):\n    if e == 'open' and str(a[0]).startswith('/workspace/data'): raise PermissionError('private file: ' + str(a[0]))\nsys.addaudithook(h); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')\n"


def clone(d):
    import tempfile; c = Path(d).resolve(); assert str(c) != "/workspace/Where_shortcut_sits", "that is the working copy"; M = json.load(open(c / MAN.relative_to(L.ROOT)))["files"]; F = files(c); assert set(F) == set(M), set(F) ^ set(M); bad = [f for f in F if sha(c / f) != M[f]]; assert not bad, bad; print("HASHES_OK", len(F), "files")
    with tempfile.TemporaryDirectory() as t:
        g = Path(t) / "guard.py"; g.write_text(GUARD); here = c / PLACES[0]; P = [subprocess.Popen([sys.executable, str(g), *map(str, a)], cwd=c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for a in ((here / "el_run.py", "verify"), (here / "el_report.py", "rebuilt"))]; R = [(p.communicate()[0], p.returncode) for p in P]
    print(*(x[0][-600:] for x in R)); assert not any(x[1] for x in R); print("CLONE_OK, private files blocked")


def rebuilt():
    """The committed tables equal those made again from stats.json."""
    import tempfile
    with tempfile.TemporaryDirectory() as t: F = build(json.load(open(L.RES / "stats.json")), Path(t)); assert all(f.read_bytes() == (L.RES / f.name).read_bytes() for f in F)
    assert (L.RES / "tables.md").read_text().strip() in (L.DOC / "REPORT.md").read_text(); print("IDENTICAL tables rebuilt, and the report contains them")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "tables": S = json.load(open(L.RES / "stats.json")); build(S, L.RES); print(json.dumps(family(S), indent=1) if all(e in S["HIBA"] for e in L.ENC) else "one encoder so far"); print((L.RES / "tables.md").read_text())
    else: {"manifest": manifest, "clone": clone, "rebuilt": rebuilt}[a[0]](*a[1:])

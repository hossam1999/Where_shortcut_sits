"""A73 amendments 10 / 11: CBDebug rerun on this machine's rebuilt P16 data, P16 code unchanged (scripts/replication/p16_cbdebug).
  bank      rebuild concepts/texture224.npz from DISC's public concept release (Drive 1EX0MP39xvUaYprCIReuTQWVZPj7xsops): the texture
            concepts only, all images per concept, resized to 224 x 224 (PIL bilinear, as images224.npz); outside the repo.  Name check:
            exactly P16's 53 texture concept names = the 61 concept names in P16's feedback_flags.json minus cbdebug.ISIC_CONCEPTS (8).
            Writes results/final/cbdebug_rerun/bank.json (sha256, per-concept counts).
  embed     cbdebug.embed (BioMedCLIP embeddings + concept text vectors -> W/biomedclip.npz)
  check     cbdebug.run with its output directory set to results/final/cbdebug_rerun/original (P16's record untouched); pass if the
            CBDebug mean test AUROC over the 15 runs is within 0.05 of P16's 0.498 (cbdebug_summary.csv).
  feats     arms.feats (masked BioMedCLIP + DINO features, needed by location.py's feature getter)
  loc       location.embed, then location.run with its output directory set to results/final/cbdebug_rerun/location."""
import hashlib, json, sys, zipfile, tarfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; P16 = HERE.parent / "p16_cbdebug"
sys.path[:0] = [str(P16), str(ROOT / "src"), str(ROOT / "scripts/round8"), str(ROOT / "scripts/replication")]
OUT = ROOT / "results/final/cbdebug_rerun"; OUT.mkdir(parents=True, exist_ok=True)
SRC = Path("/workspace/data/p16_cbdebug/disc_src"); W = Path("/workspace/data/p16_cbdebug")


def p16_names():
    import cbdebug
    s = set()
    for r in json.load(open(ROOT / "results/replication/cbdebug/feedback_flags.json")): s |= set(r["flagged"]) | set(r["kept_used"])
    assert len(s) == 61, len(s); tex = sorted(s - set(cbdebug.ISIC_CONCEPTS)); assert len(tex) == 53, len(tex); return tex


def bank():
    from PIL import Image
    p0 = W / "concepts" / "texture224.npz"
    if p0.exists() and (OUT / "bank.json").exists():                                      # built once (am. 11): keep it, re-check its hash and names
        rec = json.load(open(OUT / "bank.json")); assert hashlib.sha256(open(p0, "rb").read()).hexdigest() == rec["bank_sha256"]
        assert sorted(k.replace("_", " ") for k in np.load(p0).files) == p16_names(); print("BANK_EXISTS", rec["bank_sha256"], flush=True); return
    arc = SRC / "texture.bin"; ex = SRC / "extracted"
    if not ex.exists():
        ex.mkdir()
        if zipfile.is_zipfile(arc): zipfile.ZipFile(arc).extractall(ex)
        else: tarfile.open(arc).extractall(ex, filter="data")
    want = p16_names(); dirs = {}
    for d in ex.rglob("*"):
        if d.is_dir() and any(f.suffix.lower() in (".png", ".jpg", ".jpeg") for f in d.iterdir()): dirs.setdefault((d.parent.name if d.name == "positives" else d.name).replace("_", " "), []).append(d)   # release layout: texture/<concept>/positives/*.png
    have = sorted(dirs); miss = [n for n in want if n not in dirs]
    texdirs = {n: dirs[n] for n in want if n in dirs}
    rec = {"source": "DISC concept release, Drive 1EX0MP39xvUaYprCIReuTQWVZPj7xsops", "archive_sha256": hashlib.sha256(open(arc, "rb").read()).hexdigest(),
           "p16_texture_names": want, "missing_in_release": miss, "dirs_with_images_in_release": len(have), "duplicate_dirs": {n: [str(x) for x in v] for n, v in texdirs.items() if len(v) > 1}}
    if miss or rec["duplicate_dirs"]:
        json.dump(rec, open(OUT / "bank.json", "w"), indent=1); sys.exit(f"NAME_CHECK_FAILED missing {miss} duplicates {list(rec['duplicate_dirs'])}")
    out = {}
    for n, (d,) in texdirs.items():
        fs = sorted(f for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        out[n.replace(" ", "_")] = np.stack([np.asarray(Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR)) for f in fs])
    (W / "concepts").mkdir(exist_ok=True); p = W / "concepts" / "texture224.npz"; np.savez(p, **out)
    rec.update({"bank_file": str(p), "bank_sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "per_concept_images": {k: int(v.shape[0]) for k, v in out.items()},
                "resize": "PIL bilinear to 224 x 224, RGB", "image_order": "sorted file names (lexicographic) within each concept"})
    json.dump(rec, open(OUT / "bank.json", "w"), indent=1); print("BANK_DONE", rec["bank_sha256"], rec["per_concept_images"], flush=True)


def embed():
    import cbdebug; cbdebug.embed(); print("EMBED_DONE", flush=True)


def check():
    import cbdebug
    cbdebug.RES = OUT / "original"; cbdebug.run()
    s = pd.read_csv(OUT / "original/cbdebug_summary.csv", index_col=0); p16 = pd.read_csv(ROOT / "results/replication/cbdebug/cbdebug_summary.csv", index_col=0)
    v, ref = float(s.loc["CBDebug", "mean"]), float(p16.loc["CBDebug", "mean"]); ok = abs(v - ref) <= 0.05
    json.dump({"cbdebug_mean_test_auroc_rebuilt_bank": v, "p16": ref, "diff": v - ref, "tolerance": 0.05, "pass": ok,
               "all_methods_rebuilt": s["mean"].to_dict(), "all_methods_p16": p16["mean"].to_dict()}, open(OUT / "bank_check.json", "w"), indent=1)
    print("BANK_CHECK", "PASS" if ok else "FAIL", round(v, 4), "vs", round(ref, 4), flush=True)
    if not ok: sys.exit(3)


def feats():
    import arms; arms.feats(); print("FEATS_DONE", flush=True)


def loc():
    import location
    assert json.load(open(OUT / "bank_check.json"))["pass"]
    location.RES = OUT / "location"; location.RES.mkdir(parents=True, exist_ok=True); location.embed(); location.run(); print("LOC_DONE", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()

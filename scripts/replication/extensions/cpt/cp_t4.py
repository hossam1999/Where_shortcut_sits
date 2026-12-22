"""A75 section 4: T4 refitted with its frozen settings through the existing code (P16 location pipeline, pdfeat, stages.fit8), with the U-Net recorded in A74.
    python cp_t4.py inputs    P16 splits, 224 images, lesion masks, disc renders (existing functions; GPU for the masks)
    python cp_t4.py feats     PanDerm-L W blocks of cbd224 / cbdloc_inside / cbdloc_outside (pdfeat.run; GPU)
    python cp_t4.py refit     five frozen fits, one scoring of the 618 test images per split behind a marker, the registered acceptance check (CPU)
Nothing is tuned.  P16's own result files are never written: its RES folders point to a private directory."""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ""
if STAGE == "refit":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import importlib.util, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import cp_core as C
REP = C.ROOT / "scripts/replication"; P16 = REP / "p16_cbdebug"; W = Path("/workspace/data/p16_cbdebug"); OUT = C.PRIV / "t4"; UNET_SHA = "e382ae8c7bf45d094f7c44a48c57cc5f65c9004e24e3375f7c0f5eda2d48626c"
COMMITTED = (0.6840076138856627, 0.691556745461669, 0.6764720374476472, 0.7082270408163265, 0.6911536972512582); LAMBDA, C_T4, LIM_SPLIT, LIM_MEAN = (1.0, 1.0, 1.0, 0.01, 0.01), 0.3, 0.02, 0.01
RAW = Path("/root/data/isic2018/ISIC2018_Task1-2_Training_Input")


def p16(name, alias=None):
    """A P16 module loaded by path (several folders contain a data.py)."""
    s = importlib.util.spec_from_file_location(alias or name, P16 / f"{name}.py"); m = importlib.util.module_from_spec(s); sys.modules[alias or name] = m; s.loader.exec_module(m); return m


def local_fetch(iid, S=224):
    """data._fetch with the machine's own copy of the image instead of the download; the geometry lines are the same."""
    from PIL import Image
    im = Image.open(RAW / f"{iid}.jpg").convert("RGB"); w, h = im.size; r = S / min(w, h); im = im.resize((max(S, round(w * r)), max(S, round(h * r))), Image.BICUBIC); w, h = im.size; l, t = (w - S) // 2, (h - S) // 2
    return iid, np.asarray(im.crop((l, t, l + S, t + S)), np.uint8)


def acceptance(auc):
    d = [abs(a - b) for a, b in zip(auc, COMMITTED)]; m = abs(float(np.mean(auc)) - float(np.mean(COMMITTED)))
    return {"per_split_difference": d, "mean_difference": m, "accepted": bool(max(d) <= LIM_SPLIT and m <= LIM_MEAN)}


def inputs():
    OUT.mkdir(parents=True, exist_ok=True); D = p16("data"); D.TRAP = str(C.PRIV / "debiasing-skin/trap-sets"); D._fetch = local_fetch; sp = D.splits()
    want = json.load(open(C.ROOT / "results/extensions/multiclass_final/t4b/input_hashes.json"))
    for k in range(1, 6):
        for s in ("train", "val", "test"): assert C.sha_file(W / f"split{k}_{s}.csv") == want[f"<WORKSPACE>/data/p16_cbdebug/split{k}_{s}.csv"]["sha256"], f"split{k}_{s} differs from the T4B input"
    print("15 split files equal the T4B inputs (sha256)", flush=True); D.images(sorted({D.image_id(n) for v in sp.values() for d in v.values() for n in d.image}))
    A = p16("arms"); assert C.sha_file(A.UNET) == UNET_SHA, "not the U-Net recorded in A74"; A.RES = OUT; A.masks(); L = p16("location"); L.RES = OUT; L.build()
    print("INPUTS_DONE", {f: C.sha_file(W / f) for f in ("images224.npz", "masks224.npy", "location/disc_images.npz", "location/presence.pkl")}, flush=True)


def feats():
    sys.path[:0] = [str(REP / "final"), str(REP / "arm_v3"), str(REP), str(C.ROOT / "src")]; import pdfeat; Path(pdfeat.OUT).mkdir(parents=True, exist_ok=True)
    assert Path(pdfeat.__file__) == REP / "final/pdfeat.py"
    for n in ("cbd224", "cbdloc_inside", "cbdloc_outside"): pdfeat.run(n)
    want = json.load(open(C.ROOT / "results/extensions/multiclass_final/t4b/input_hashes.json"))["<WORKSPACE>/data/final/pd/cbd224.npz"]["sha256"]
    print("FEATS_DONE", {n: C.sha_file(Path(pdfeat.OUT) / f"{n}.npz") for n in ("cbd224", "cbdloc_inside", "cbdloc_outside")}, "cbd224 equal to the T4B file:", C.sha_file(Path(pdfeat.OUT) / "cbd224.npz") == want, flush=True)


def refit():
    from sklearn.metrics import roc_auc_score
    ch = {q["split"]: q for q in json.load(open(C.ROOT / "results/extensions/a7_a8_pad/choices_a8_p3.json"))["choices"] if q["dataset"] == "cbd" and q["arm"] == "T4"}
    assert [(ch[f"split{k}"]["C"], ch[f"split{k}"]["lambda"]) for k in C.SPLITS] == [(C_T4, l) for l in LAMBDA], "frozen settings"
    sys.path.insert(0, str(REP / "extensions/loc_confirm")); import lc; m = lc.cpu_mods(); m.torch.set_num_threads(4); St = m.St; raw = St.a8_raw_splits("cbd"); fits = {}
    for k, r in zip(C.SPLITS, raw):
        t0 = time.time(); assert r["split"] == f"split{k}"; S = St.a8_sets("cbd", [r])[0]; h, tf, _ = St.fit8("T4", S, C_T4, LAMBDA[k - 1]); mf = m.X.material_failure(h); assert mf is None, f"split {k}: {mf}"
        fits[k] = (h, tf); print(f"fit split {k}: train {len(r['tr'])} val {len(r['va'])} test-feasible {len(r['te'])}; erased flags {list(map(int, h.used))}; iterations {h.n_iter}; {time.time() - t0:.0f}s", flush=True)
    with open(OUT / "t4_scored.started", "x") as f: f.write(time.strftime("%F %T UTC", time.gmtime()))
    P, auc = [], []
    for k in C.SPLITS:
        t = pd.read_csv(W / f"split{k}_test.csv"); ids = [Path(n).stem for n in t.image]; assert len(ids) == 618; h, tf = fits[k]; p = h.predict_proba(tf(St._w("cbd224", ids)))[:, 1]
        P.append(pd.DataFrame({"split": k, "image": ids, "label": t.label.astype(int), "p1": p})); auc.append(float(roc_auc_score(t.label, p)))
    pd.concat(P).to_csv(OUT / "t4_predictions.csv.gz", index=False); a = {"auroc": auc, "mean": float(np.mean(auc)), "committed": COMMITTED, "committed_mean": float(np.mean(COMMITTED)), **acceptance(auc), "limits": {"split": LIM_SPLIT, "mean": LIM_MEAN}, "predictions_sha256": C.sha_file(OUT / "t4_predictions.csv.gz")}
    (OUT / "acceptance.json").write_text(json.dumps(a, indent=1)); print("T4_ACCEPTANCE", json.dumps(a), flush=True)


if __name__ == "__main__": {"inputs": inputs, "feats": feats, "refit": refit}[STAGE]()

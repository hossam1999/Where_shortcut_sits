"""MILK10k with T4-11 (the T4-9 method, 11 classes). Private outputs only; no repo writes; the agent never submits.
Plan: /workspace/data/extensions/milk10k_plan/PLAN.md. Registration: /workspace/data/extensions/milk10k_v1_record/REGISTRATION.md.
    prep              (GPU) extract zips into an isolated folder, table, U-Net masks (224), P26/P27 placement + feasibility
    feat              (GPU) PanDerm-L W features (pdfeat code path, 8-view mean): clean all images; inside/outside renders (feasible training)
    dev --fold f      (CPU) one lesion-grouped fold: LEACE + six settings; validation macro F1 (official >= 0.5 rule, registered encoding)
    select            choose the setting from the five folds (validation only); OOF macro F1 with a lesion bootstrap
    final             refit on all training lesions with the chosen setting; seal the state
    predict --seal S  score the 479 test lesions once; write the submission CSV
"""
import os, sys, json, time, hashlib, argparse, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/workspace/wt_ext"); A8 = ROOT / "scripts/replication/extensions/a7_a8_pad"; KIT = Path("/workspace/t4_bench_kit/kit")
SRC = Path("/workspace/data/external/milk10k"); X = SRC / "extracted"; OUT = Path("/workspace/data/extensions/milk10k_v1"); REC = Path("/workspace/data/extensions/milk10k_v1_record")
REG = "MILK-T4-20261220-v1"; CAP, RATE, T0 = 25.0, 0.1865, 1797341493; END = 1797804000          # 2026-12-20 22:00 UTC
CLS = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]; K = 11; D224 = 27
FLAGS = ["MONET_hair", "MONET_gel_water_drop_fluid_dermoscopy_liquid", "MONET_skin_markings_pen_ink_purple_pen"]
GRID = tuple((la, c) for la in (0.01, 0.1) for c in (0.3, 3.0, 30.0)); NFOLD = 5; SEED = 20261220
STAGE_H = {"prep": 0.5, "feat": 1.0, "dev": 0.6, "select": 0.2, "final": 0.3, "predict": 0.2}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def spend(): return (time.time() - T0) / 3600 * RATE


def log(rec):
    REC.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(REC / "run_log.jsonl", "a") as f: f.write(json.dumps({"utc": time.strftime("%F %T", time.gmtime()), **rec}, default=str) + "\n")


def guard(stage, remaining_h):
    f = remaining_h * RATE; s = spend(); ok = s + f + max(1.0, 0.15 * f) <= CAP and time.time() + STAGE_H[stage] * 3600 <= END
    log({"event": f"gate {stage}", "spend": round(s, 4), "forecast_usd": round(f, 3), "ok": ok})
    if not ok: raise SystemExit(f"blocked: budget/time gate for {stage}")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".partial")
    with open(tmp, "xb") as f:
        if path.suffix == ".json": f.write(json.dumps(obj, sort_keys=True, allow_nan=False, indent=1, default=float).encode())
        else:
            if any(np.asarray(v).dtype.hasobject for v in obj.values()): raise TypeError("object arrays forbidden")
            np.savez(f, **obj)
        f.flush(); os.fsync(f.fileno())
    os.link(tmp, path); tmp.unlink()


def marker(name):
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(OUT / f"{name}.started.json", "x") as f: json.dump({"t": time.strftime("%F %T", time.gmtime()), "registration": REG}, f)


def table():
    """Image table: train + test, lesion, modality, class (train only), MONET flags, file path. Test labels do not exist locally."""
    m = pd.read_csv(SRC / "MILK10k_Training_Metadata.csv"); t = pd.read_csv(SRC / "MILK10k_Test_Metadata.csv"); g = pd.read_csv(SRC / "MILK10k_Training_GroundTruth.csv")
    assert list(g.columns[1:]) == CLS and (g[CLS].sum(1) == 1).all()
    lab = dict(zip(g.lesion_id, g[CLS].to_numpy().argmax(1)))
    m["part"] = "train"; t["part"] = "test"; d = pd.concat([m, t], ignore_index=True)
    d["y"] = d.lesion_id.map(lab).fillna(-1).astype(int); assert ((d.part == "train") == (d.y >= 0)).all()
    d["file"] = [str(X / ("MILK10k_Training_Input" if p == "train" else "MILK10k_Test_Input") / l / f"{i}.jpg") for p, l, i in zip(d.part, d.lesion_id, d.isic_id)]
    d["key"] = d.isic_id.astype(str); assert d.key.is_unique
    for c in FLAGS: assert d[c].between(0, 1).all()
    return d


# ------------------------------------------------------------------ GPU: prep and features
def prep():
    guard("prep", 4.0); marker("prep")
    X.mkdir(exist_ok=True, mode=0o700)
    for z in ("MILK10k_Training_Input.zip", "MILK10k_Test_Input.zip"):
        with zipfile.ZipFile(SRC / z) as f:
            for n in f.namelist(): assert not n.startswith("/") and ".." not in Path(n).parts, "unsafe path in zip"
            f.extractall(X)
    d = table(); assert all(Path(p).exists() for p in d.file), "missing image file"
    sys.path[:0] = [str(ROOT / "scripts/replication/p27_padufes"), str(ROOT / "src")]
    import evaluate as P27
    from wtss.synthetic import find_best_placements_for_mask
    from PIL import Image
    P27.IM = None
    md = pd.DataFrame({"img_id": d.file})                                      # P27.masks reads IM / stem.jpg: point it at each file
    class _IM:
        def __truediv__(self, name): return Path(dict(zip([Path(f).stem + ".jpg" for f in d.file], d.file))[name])
    P27.IM = _IM(); M = P27.masks(md)
    tr = (d.part == "train").to_numpy(); place, ok, area = {}, np.zeros(len(d), bool), M.reshape(len(d), -1).mean(1)
    for i in np.flatnonzero(tr):
        n = d.key[i]; p = find_best_placements_for_mask(M[i], n, [0.0, 1.0], D224, D224)
        place[n] = {"outside": (p["0.00"]["x"], p["0.00"]["y"]), "inside": (p["1.00"]["x"], p["1.00"]["y"])}
        ok[i] = p["0.00"]["achieved"] <= 0.02 and p["1.00"]["achieved"] >= 0.95
    d["feasible"] = ok; d["mask_area"] = area
    save(OUT / "masks224.npz", {"keys": d.key.to_numpy().astype(str), "M": M.astype(np.uint8)})
    pd.to_pickle(place, OUT / "place.pkl"); d.to_csv(OUT / "table.csv", index=False)
    s = d[tr].groupby(["y", "image_type"]).feasible.agg(["sum", "size"]).reset_index()
    log({"event": "prep complete", "feasible_train_images": int(ok.sum()), "train_images": int(tr.sum()),
         "feasible_by_class_modality": s.to_dict("records"), "mean_mask_area": float(area.mean())}); print(s.to_string())


def feat():
    guard("feat", 3.5); marker("feat")
    from PIL import Image
    sys.path[:0] = [str(ROOT / "scripts/replication/p27_padufes"), str(ROOT / "scripts/replication/final")]
    import evaluate as P27, pdfeat
    d = pd.read_csv(OUT / "table.csv"); place = pd.read_pickle(OUT / "place.pkl"); fm = dict(zip(d.key, d.file))
    load = lambda n: np.asarray(Image.open(fm[n]).convert("RGB"))
    need = d[(d.part == "train") & d.feasible].key.tolist()
    # render audit (300 images): the render differs from the clean image only inside the disc footprint
    bad = 0
    for n in need[:300]:
        a0 = load(n)
        for v in ("inside", "outside"): bad += int(((a0 != P27.render(a0, place[n][v])).any(2) & ~disc_footprint(a0.shape, place[n][v])).sum())
    assert bad == 0, f"render audit: {bad} pixels changed outside the disc"
    pdfeat.OUT = OUT / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True)
    sets = {"milk_clean": (d.key.tolist(), load),
            "milk_inside": (need, lambda n: P27.render(load(n), place[n]["inside"])),
            "milk_outside": (need, lambda n: P27.render(load(n), place[n]["outside"]))}
    pdfeat.loaders = lambda name: sets[name]
    for s in sets: pdfeat.run(s)
    log({"event": "features complete", "render_audit_images": 300, "pixels_changed_outside_disc": bad,
         **{s: sha(OUT / "pd" / f"{s}.npz") for s in sets}})


def disc_footprint(shape, xy, d224=D224):
    """Same as a7_a8_pad stages.disc_footprint (P27.render's ellipse; identical float operations), copied to avoid importing run.py,
    whose CPU-lane guard would hide the GPU in this process."""
    from PIL import Image, ImageDraw
    H, Wd = shape[:2]; x, y = xy; sx, sy = Wd / 224, H / 224; im = Image.new("L", (Wd, H), 0)
    ImageDraw.Draw(im).ellipse([x * sx, y * sy, (x + d224) * sx - 1, (y + d224) * sy - 1], fill=255); return np.asarray(im) > 127


# ------------------------------------------------------------------ CPU: development
def cpu_ctx():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(k, "3")
    sys.argv = [sys.argv[0], "milk"] + sys.argv[1:]; sys.path.insert(0, str(A8)); sys.path.insert(0, str(KIT))
    import core, bench as Bm, adapters as Ad
    sys.path.insert(0, str(ROOT / "scripts/replication/v7l_p1")); import common
    core.assert_cpu(); return core, Bm, Ad, common


def W(set_, keys):
    z = np.load(OUT / "pd" / f"{set_}.npz", allow_pickle=False); pos = {k: i for i, k in enumerate(z["keys"])}
    F = z["F"][[pos[k] for k in keys]].astype(np.float64); return [F[:, j] for j in range(4)]


def folds(d):
    from sklearn.model_selection import StratifiedGroupKFold
    tr = d[d.part == "train"].reset_index(drop=True); f = np.empty(len(tr), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=NFOLD, shuffle=True, random_state=0).split(tr, tr.y, tr.lesion_id)): f[te] = k
    assert tr.groupby("lesion_id").apply(lambda g: f[g.index].min() == f[g.index].max()).all(), "lesion split across folds"
    return tr, f


def encode(p):
    """Registered submission encoding: argmax class -> max(p, 0.5); every other class -> min(p, 0.499)."""
    q = np.minimum(p, 0.499); j = p.argmax(1); q[np.arange(len(p)), j] = np.maximum(p[np.arange(len(p)), j], 0.5); return q


def macro_f1(y, q):
    from sklearn.metrics import f1_score
    return float(f1_score(y, (q >= 0.5).argmax(1), labels=list(range(K)), average="macro", zero_division=0))


def lesion_probs(keys, lesions, P):
    df = pd.DataFrame(P, columns=CLS); df["lesion"] = lesions; m = df.groupby("lesion", sort=True)[CLS].mean()
    assert (df.groupby("lesion").size() == 2).all(), "each lesion must have two images"; return m.index.to_numpy(), m.to_numpy()


def fit_state(rows, tr, core, Bm, Ad, common, settings, val=None, save_trial=None):
    """T4 head on training images `rows` (index into tr); returns state (LEACE + stats) and fitted matrices per setting."""
    y = tr.y.to_numpy()[rows]; feas = tr.feasible.to_numpy(bool)[rows]; keys = tr.key.to_numpy()[rows]
    orig, w, pairs = Bm.prepare(y, feas)
    flags = (tr[FLAGS].to_numpy()[rows] >= 0.5).astype(int)
    A = np.column_stack((np.arange(len(orig)) >= len(rows), flags[orig])).astype(int)
    used = common.eligible(A, y[orig]); assert 0 in used, "presence column ineligible"
    cl = W("milk_clean", list(keys)); di = W("milk_inside", list(keys[feas])); do = W("milk_outside", list(keys[feas]))
    blocks = [np.concatenate(t) for t in zip(cl, di, do)]; del cl, di, do
    state = Ad.leace_state(np.concatenate(blocks, 1), y[orig], A[:, used])
    state.update(cuts=np.cumsum([0] + [b.shape[1] for b in blocks]), flags=np.asarray(used), n_triplets=np.array(len(pairs)))
    x = Ad.transform(blocks, state, core, train=True); del blocks
    out = {}
    for la, c in settings:
        try: mat, steps = Bm.fit(x, y[orig], w, pairs, len(rows), K, c, la); out[(la, c)] = (mat, steps)
        except ArithmeticError as e: out[(la, c)] = (None, str(e))
        if save_trial: save_trial(la, c, out[(la, c)])
    return state, out


def dev(fold):
    core, Bm, Ad, common = cpu_ctx(); guard("dev", 2.5); marker(f"dev_f{fold}"); t = time.time()
    d = pd.read_csv(OUT / "table.csv"); tr, f = folds(d)
    rows, vrows = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    assert set(tr.lesion_id[rows]).isdisjoint(set(tr.lesion_id[vrows]))
    xv_blocks = W("milk_clean", list(tr.key.to_numpy()[vrows]))
    res = []
    def save_trial(la, c, r):
        mat, info = r
        if mat is None: res.append({"lambda": la, "C": c, "failed": info}); return
        P = Bm.predict(Ad.transform(xv_blocks, state_box[0], core), mat)
        les, Pl = lesion_probs(tr.key.to_numpy()[vrows], tr.lesion_id.to_numpy()[vrows], P)
        yl = tr.drop_duplicates("lesion_id").set_index("lesion_id").loc[les].y.to_numpy()
        res.append({"lambda": la, "C": c, "n_iter": info, "macro_f1": macro_f1(yl, encode(Pl))})
        save(OUT / "dev" / f"f{fold}_oof_{la}_{c}.npz", {"lesion": les.astype(str), "y": yl, "P": Pl})
    # LEACE / stats are needed for validation transforms before the fits finish: fit_state calls save_trial after each fit
    state_box = [None]
    y = tr.y.to_numpy()[rows]; feas = tr.feasible.to_numpy(bool)[rows]; keys = tr.key.to_numpy()[rows]
    orig, w, pairs = Bm.prepare(y, feas); flags = (tr[FLAGS].to_numpy()[rows] >= 0.5).astype(int)
    A = np.column_stack((np.arange(len(orig)) >= len(rows), flags[orig])).astype(int); used = common.eligible(A, y[orig]); assert 0 in used
    cl = W("milk_clean", list(keys)); di = W("milk_inside", list(keys[feas])); do = W("milk_outside", list(keys[feas]))
    blocks = [np.concatenate(t) for t in zip(cl, di, do)]; del cl, di, do
    state = Ad.leace_state(np.concatenate(blocks, 1), y[orig], A[:, used]); state.update(cuts=np.cumsum([0] + [b.shape[1] for b in blocks]), flags=np.asarray(used))
    x = Ad.transform(blocks, state, core, train=True); del blocks; state_box[0] = state
    for la, c in GRID:
        guard("dev", 2.0)
        try: mat, steps = Bm.fit(x, y[orig], w, pairs, len(rows), K, c, la); save_trial(la, c, (mat, steps))
        except ArithmeticError as e: save_trial(la, c, (None, str(e)))
    save(OUT / "dev" / f"f{fold}.json", {"fold": fold, "trials": res, "flags_used": np.asarray(used).tolist(), "n_train_images": int(len(rows)),
                                         "n_val_lesions": int(tr.lesion_id[vrows].nunique()), "n_triplets": int(len(pairs)), "minutes": round((time.time() - t) / 60, 1)})
    log({"event": f"dev fold {fold} complete", "trials": res, "flags_used": np.asarray(used).tolist()}); print(json.dumps(res, indent=1))


def select():
    guard("select", 1.0)
    R = [json.loads((OUT / "dev" / f"f{k}.json").read_text()) for k in range(NFOLD)]; rows = []
    for la, c in GRID:
        v = [next(t for t in r["trials"] if t["lambda"] == la and t["C"] == c) for r in R]
        ok = all("macro_f1" in t for t in v); rows.append({"lambda": la, "C": c, "valid": ok, "mean_macro_f1": float(np.mean([t["macro_f1"] for t in v])) if ok else None})
    valid = [r for r in rows if r["valid"]]; assert 2 * len(valid) >= len(GRID), "majority of settings failed"
    ch = min(valid, key=lambda r: (-r["mean_macro_f1"], r["lambda"], r["C"]))
    # out-of-fold macro F1 of the chosen setting, lesion bootstrap 10,000 (optimistic: the setting was chosen on these folds)
    Z = [np.load(OUT / "dev" / f"f{k}_oof_{ch['lambda']}_{ch['C']}.npz") for k in range(NFOLD)]
    y = np.concatenate([z["y"] for z in Z]); q = encode(np.concatenate([z["P"] for z in Z])); pred = (q >= 0.5).argmax(1)
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(10000):
        b = rng.integers(0, len(y), len(y)); bs.append(f1_score(y[b], pred[b], labels=list(range(K)), average="macro", zero_division=0))
    pc = f1_score(y, pred, labels=list(range(K)), average=None, zero_division=0)
    out = {"grid": rows, "choice": ch, "oof_macro_f1": float(f1_score(y, pred, labels=list(range(K)), average="macro", zero_division=0)),
           "oof_ci95": np.percentile(bs, [2.5, 97.5]).tolist(), "per_class_f1": dict(zip(CLS, pc.tolist())), "n_lesions": int(len(y))}
    save(OUT / "selection.json", out); log({"event": "selection complete", **{k: out[k] for k in ("choice", "oof_macro_f1", "oof_ci95")}}); print(json.dumps(out, indent=1))


def final():
    core, Bm, Ad, common = cpu_ctx(); guard("final", 0.8); marker("final")
    ch = json.loads((OUT / "selection.json").read_text())["choice"]; d = pd.read_csv(OUT / "table.csv"); tr, _ = folds(d)
    state, out = fit_state(np.arange(len(tr)), tr, core, Bm, Ad, common, [(ch["lambda"], ch["C"])])
    mat, info = out[(ch["lambda"], ch["C"])]; assert mat is not None, f"final fit failed: {info}"
    state.update(mat=mat, C=np.array(ch["C"]), lam=np.array(ch["lambda"])); save(OUT / "final_state.npz", state)
    s = sha(OUT / "final_state.npz"); log({"event": "final state SEALED before test prediction", "sha256": s, "n_iter": info}); print("seal sha256:", s)


def predict(seal):
    core, Bm, Ad, common = cpu_ctx(); guard("predict", 0.3)
    assert sha(OUT / "final_state.npz") == seal, "seal mismatch"; marker("predict")
    d = pd.read_csv(OUT / "table.csv"); te = d[d.part == "test"]
    with np.load(OUT / "final_state.npz", allow_pickle=False) as z:
        P = Bm.predict(Ad.transform(W("milk_clean", list(te.key)), z, core), z["mat"])
    les, Pl = lesion_probs(te.key.to_numpy(), te.lesion_id.to_numpy(), P); q = encode(Pl)
    sub = pd.DataFrame(q, columns=CLS); sub.insert(0, "lesion", les)
    assert len(sub) == 479 and sub.lesion.is_unique and ((sub[CLS] >= 0) & (sub[CLS] <= 1)).all().all() and ((sub[CLS] >= 0.5).sum(1) == 1).all()
    save(OUT / "test_probs.npz", {"lesion": les.astype(str), "P": Pl}); sub.to_csv(OUT / "submission_milk10k_t4.csv", index=False, float_format="%.6f")
    log({"event": "test predicted once; submission CSV written", "csv_sha256": sha(OUT / "submission_milk10k_t4.csv"),
         "predicted_class_counts": dict(zip(CLS, np.bincount(q.argmax(1), minlength=K).tolist()))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--fold", type=int); ap.add_argument("--seal"); a = ap.parse_args()
    {"prep": prep, "feat": feat, "select": select, "final": final}.get(a.stage, lambda: None)()
    if a.stage == "dev": dev(a.fold)
    if a.stage == "predict": predict(a.seal)

"""A73 am. 17 P4 — registered transfer and negative controls (PROTOCOL.md §7) and the A7 timing (§4).  Run only after P1 / P2 are scored
and only within the budget margin (run.gate).  Every row is marked "*"; nothing here is tuned on a test set.

  P4.1 unseen artifact family (synthetic stress test): a filled axis-aligned black square of the disc's area (side 27*sqrt(pi)/2 px on
       the 224 grid) centred on the registered disc placement.  Frozen disc-trained heads A1, A4, A7, T1-T4 are applied.
  P4.2 occlusion control: the same disc in the pipeline's neutral fill (MEAN_RGB) at the same placement, and a no-change render through
       the identical pipeline (identity control).  Prediction shifts and AUROC are compared.
  P4.3 DermLIP transfer (PAD E5, DermLIP PanDerm-B): official probe (saved), matched whole-image probe with / without within-class LEACE,
       triplet augmentation with / without the A8 penalty (needs DermLIP features of the 772 PAD extension renders: locfeat.dl, private).
       Masked-only DermLIP arms: deferred (masked-view extraction cost item).
  P4.4 artifact-label sensitivity (PAD E5): A7 and T4 with 10 % noisy training flags (seeds 0-2) and with the am. 12 10 %-labelled
       detector's flags (seeds 0-2), reusing the am. 12 generators; alpha / C (and lambda) reselected on validation as am. 12 did.
  A7 timing: masked-view inference time per image, measured after the official timing (separately from it).

Scope: P4.1 / P4.2 run on PAD E5 (169 disc-present reversed-test images).  BCN E2 is listed as deferred (cost) in the registry."""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import run as R, core as X
PRIV = R.PRIV; RESX = R.RESX; ROOT = R.ROOT; P4 = PRIV / "p4"
POS = ("inside", "outside"); MEAN_RGB = (124, 116, 104); D224 = 27
SQUARE_SIDE = D224 * math.sqrt(math.pi) / 2                                             # equal area to the 27 px disc on the 224 grid
P4_BCN_EXTRACT_H = 5.3      # 12,131 images x 5 variants at the measured 0.28-0.35 s per image-variant (STATUS 2026-12-18 14:55); was 1.5 (4,392 images)


# ------------------------------------------------------------------ renders (pure; tested on synthetic images)
def render_disc(a, xy, fill=(0, 0, 0), d224=D224):
    """P27.render's ellipse (same geometry), with a configurable fill (black = the registered disc; MEAN_RGB = the neutral occluder)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(a)); W, H = im.size; x, y = xy; sx, sy = W / 224, H / 224
    ImageDraw.Draw(im).ellipse([x * sx, y * sy, (x + d224) * sx - 1, (y + d224) * sy - 1], fill=tuple(fill)); return np.asarray(im)


def render_square(a, xy, fill=(0, 0, 0), d224=D224):
    """Filled axis-aligned square of the disc's area, centred on the disc's centre (same placement rule, same fill)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(a)); W, H = im.size; x, y = xy; sx, sy = W / 224, H / 224; cx, cy = x + d224 / 2, y + d224 / 2; h = SQUARE_SIDE / 2
    ImageDraw.Draw(im).rectangle([(cx - h) * sx, (cy - h) * sy, (cx + h) * sx - 1, (cy + h) * sy - 1], fill=tuple(fill)); return np.asarray(im)


def render_nochange(a, xy=None):
    """Identity control: the same decode -> PIL -> array path as the renders, with nothing drawn."""
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(a)))


VARIANTS = {"square": lambda a, xy: render_square(a, xy), "neutral": lambda a, xy: render_disc(a, xy, MEAN_RGB), "nochange": lambda a, xy: render_nochange(a, xy)}


# ------------------------------------------------------------------ plan / registry hooks
def _done(name): return (P4 / f"{name}.done").exists()


def plan_steps():
    E = R.EST_H
    return [("P4-extract", "P4.1 / P4.2 PAD E5 square / neutral-disc / no-change renders (on the fly) + W and lesion features; DermLIP features of the PAD extension renders; A7 timing (GPU)",
             ["p4_extract", "pad"], lambda: _done("extract_pad"), "A8-score (P1 / P2 secured); A8-PAD-extract", E["p4_extract"]),
            ("P4-score", "P4.1-P4.4 on PAD E5: frozen-head stress tests, occlusion / identity controls, DermLIP transfer, artifact-label sensitivity, A7 timing",
             ["p4_score", "pad"], lambda: _done("score_pad"), "P4-extract; A7-score; A8-score", E["p4"]),
            ("P4-BCN-extract", "P4.1 / P4.2 on BCN E2: all 12,131 feasible images (label-free superset of the disc-present test images) x (square, neutral) x 2 positions + no-change, W + lesion features (GPU)",
             ["p4_extract", "bcn"], lambda: _done("extract_bcn"), "P4-score (PAD first); budget margin", P4_BCN_EXTRACT_H),
            ("P4-BCN-score", "P4.1 / P4.2 on BCN E2 with the frozen A1 / A4 / A7 / T1-T4 heads (5 splits)", ["p4_score", "bcn"], lambda: _done("score_bcn"), "P4-BCN-extract", 1.5),
            ("P4.3-masked-extract", "DermLIP PanDerm-B masked-view features, PAD E5 clean + inside + outside images (GPU)", ["p4_dlm_extract"], lambda: _done("extract_dlm"),
             "P4-score; budget margin", 0.4),
            ("P4.3-masked-score", "DermLIP masked-only arms (with / without within-class LEACE) beside the official and matched whole-image probes", ["p4_dlm_score"],
             lambda: _done("score_dlm"), "P4.3-masked-extract", 0.3)]


def deferred():
    """Registered items not runnable within the current scope / budget: (id, description, dependency, est. hours).  None at present:
    the two former deferred items (BCN P4.1 / P4.2; DermLIP masked-only) are plan steps since 2026-12-18 (author: run if affordable)."""
    return []


# ------------------------------------------------------------------ per-dataset P4 setup (pure lookups; renders are made on the fly, never stored)
def setup(ds):
    from PIL import Image
    if ds == "pad":
        sys.path.insert(0, str(ROOT / "scripts/replication/p27_padufes")); import evaluate as P27
        place = pd.read_pickle(P27.W / "place.pkl"); md = pd.read_csv(P27.W / "table.csv"); M = np.load(P27.W / "masks224.npy"); Mp = {n: M[i] for i, n in enumerate(md.img_id)}
        d = pd.read_csv("/workspace/data/final/loc/table_e5.csv", usecols=["img_id", "split"]); names = list(d[d.split == "test"].img_id)   # GPU lane: no labels, no presence
        return dict(ds=ds, tag="p4", names=names, wkey=lambda n: Path(n).stem + ".png", src=P27.load, place=lambda n, v: place[n][v], M=Mp,
                    registered=lambda n, xy: P27.render(P27.load(n), xy))
    if ds == "bcn":
        sys.path[:0] = [str(ROOT / "scripts/replication/v7l_p1"), str(ROOT / "scripts/replication/p26_panderm"), str(ROOT / "src")]
        import common as C, location as LOC
        tab = pd.read_csv(C.FE / "disc_table.csv"); names = sorted(tab.image[tab.feasible])   # GPU lane: every feasible image (no labels, no split, no presence)
        Mb = dict(np.load(C.W / "masks224.npz"))
        pl = {"inside": dict(zip(tab.image, zip(tab.ix, tab.iy))), "outside": dict(zip(tab.image, zip(tab.ox, tab.oy)))}
        return dict(ds=ds, tag="p4b", names=names, wkey=lambda n: n, src=lambda n: np.asarray(Image.open(LOC.IMG / n).convert("RGB")), place=lambda n, v: pl[v][n],
                    M={n: Mb[n] for n in names}, registered=lambda n, xy: LOC.render(n, xy))
    raise KeyError(ds)


def variant_loader(cfg, var, v):
    return (lambda n: render_nochange(cfg["src"](n))) if var == "nochange" else (lambda n: VARIANTS[var](cfg["src"](n), cfg["place"](n, v)))


def variant_tags(cfg):
    return [(var, v, f"{cfg['tag']}_{var}_{v}") for var in VARIANTS for v in (POS if var != "nochange" else ("any",))]


# ------------------------------------------------------------------ extraction (GPU; after the queue and the exclusive timing)
def p4_extract(ds="pad"):
    R.gate("p4_extract", R.EST_H["p4_extract"] if ds == "pad" else P4_BCN_EXTRACT_H)
    with R.Lock():
        from PIL import Image
        sys.path[:0] = [str(ROOT / "scripts/replication/final"), str(ROOT / "scripts/replication/v8"), str(ROOT / "scripts/replication/v7l_p1")]
        import pdfeat, v8feats as VF
        R.gpu_lane_start(); cfg = setup(ds); names = cfg["names"]; audit = []
        for n in names[:20]:                                                          # the shared geometry reproduces the registered disc renders exactly
            for v in POS: assert (render_disc(cfg["src"](n), cfg["place"](n, v)) == cfg["registered"](n, cfg["place"](n, v))).all(), ("disc geometry != registered render", ds, n, v)
        for var, v, tag in variant_tags(cfg):                                         # pixel audit before any feature or score
            ld = variant_loader(cfg, var, v)
            for n in names[:60]:
                a = cfg["src"](n); b = ld(n); ch = (a != b).any(2)
                fp = np.zeros(ch.shape, bool) if var == "nochange" else footprint(var, a.shape, cfg["place"](n, v))
                audit.append({"dataset": ds, "variant": var, "position": v, "image": n, "changed_px": int(ch.sum()), "outside_footprint": int((ch & ~fp).sum()), "footprint_px": int(fp.sum())})
        A = pd.DataFrame(audit); assert (A.outside_footprint == 0).all(), "P4 render audit: changes outside the shape footprint"
        RESX.mkdir(parents=True, exist_ok=True)
        A.groupby(["dataset", "variant", "position"]).agg(images=("image", "count"), changed_px=("changed_px", "mean"), footprint_px=("footprint_px", "mean"),
                                                         outside=("outside_footprint", "sum")).reset_index().to_csv(RESX / f"p4_render_audit_{ds}.csv", index=False)
        P4.mkdir(parents=True, exist_ok=True); pd.DataFrame({"name": names}).to_csv(P4 / f"{cfg['tag']}_names.csv", index=False)
        pdfeat.OUT = P4 / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True); orig = pdfeat.loaders; VF.OUT = P4 / "v8"; VF.OUT.mkdir(parents=True, exist_ok=True)
        keys = [cfg["wkey"](n) for n in names]; byk = dict(zip(keys, names)); lds = {tag: variant_loader(cfg, var, v) for var, v, tag in variant_tags(cfg)}
        pdfeat.loaders = lambda name: (keys, (lambda k, f=lds[name]: f(byk[k]))) if name in lds else orig(name)
        for var, v, tag in variant_tags(cfg):
            pdfeat.run(tag)
            if not (VF.OUT / f"{tag}_pd_ring.npy").exists(): VF.run(None, "pd", ["masked", "ring"], names=list(names), loader=lds[tag], M=cfg["M"], tag=tag)
        if ds == "pad":
            for v in POS:                                                             # DermLIP PanDerm-B features of the PAD extension renders (P4.3 triplets)
                if not (PRIV / "padx" / f"feat_DermLIP_PanDerm-B_{v}.npz").exists(): _dl_extract(PRIV / "padx", v)
        outs = [P4 / "pd" / f"{tag}.npz" for _, _, tag in variant_tags(cfg)] + [P4 / "v8" / f"{tag}_pd_{w}.npy" for _, _, tag in variant_tags(cfg) for w in ("masked", "ring")]
        if ds == "pad": outs += [PRIV / "padx" / f"feat_DermLIP_PanDerm-B_{v}.npz" for v in POS]
        R.manifest_add({"stage": f"p4_extract {ds}", "images": len(names), "files": R.file_hashes(outs), "render_audit": R.file_hashes([RESX / f"p4_render_audit_{ds}.csv"])})
        (P4 / f"extract_{ds}.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        if ds == "pad": (P4 / "extract.done").write_text((P4 / "extract_pad.done").read_text())   # name read by a resume process started before 2026-12-18 10:35
        R.status(f"P4 extraction ({ds}, GPU lane): {len(names)} images (label-free superset of the disc-present test images) x (square, neutral) x 2 positions + no-change, rendered on the fly (geometry == registered "
                 "disc render; audit: 0 changed pixels outside the shape footprint), PanDerm-L W + lesion features (private).")


def _dl_extract(root, set_):
    """DermLIP PanDerm-B features of root/<set_>/*.png through locfeat.dl (Derm1M's own dataloader / extractor), written to root.
    GPU lane: 2 threads, DataLoader workers capped at 2, its CUDA process registered as the lane's own."""
    n = R.GPU_LANE_THREADS
    code = (f"# extensions/a7_a8_pad gpu-lane\nimport sys, torch, torch.utils.data as tud; torch.set_num_threads({n})\n"
            f"class Capped(tud.DataLoader):\n    def __init__(self, *a, **k):\n        k['num_workers'] = min(int(k.get('num_workers', 0)), {n}); super().__init__(*a, **k)\n"
            f"tud.DataLoader = Capped\nsys.path.insert(0, '{ROOT / 'scripts/replication/final'}'); import locfeat; from pathlib import Path\n"
            f"locfeat.L = Path('{root}'); locfeat.dl('DermLIP_PanDerm-B', '{set_}')")
    env = {**os.environ, "PYTHONPATH": "../src", **{v: str(n) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    p = R.register_gpu_process(lambda: subprocess.Popen([sys.executable, "-c", code], cwd="/workspace/third_party/Derm1M/linear_probe", env=env),
                               poll=None)
    assert p.wait() == 0, f"DermLIP extraction failed: {root} {set_}"


def footprint(var, shape, xy):
    """Boolean pixel footprint of a P4 shape (square or disc), for the render audit."""
    a = np.zeros(shape[:2] + (3,), np.uint8); r = render_square(a, xy, (255, 255, 255)) if var == "square" else render_disc(a, xy, (255, 255, 255)); return r.any(2)


# ------------------------------------------------------------------ mask-overlap audit (label-free; STATUS 2026-12-18 author request, before any P4 score)
IN_MIN, OUT_MAX = 0.95, 0.02        # registered placement thresholds (wtss.synthetic.find_best_placements_for_mask on masks224; P26 / P27 setup)


def _box_frac(m, xy, d=D224):
    x, y = int(xy[0]), int(xy[1]); return float(m[y:y + d, x:x + d].astype(np.float64).sum() / (d * d))


def _ring(m, k=2):
    """Pixels within k px (4-neighbour steps) of the lesion boundary on the 224 grid."""
    b = m.astype(bool); e = b.copy(); g = b.copy()
    for _ in range(k):
        e[1:] &= b[:-1]; e[:-1] &= b[1:]; e[:, 1:] &= b[:, :-1]; e[:, :-1] &= b[:, 1:]
        g2 = g.copy(); g2[1:] |= g[:-1]; g2[:-1] |= g[1:]; g2[:, 1:] |= g[:, :-1]; g2[:, :-1] |= g[:, 1:]; g = g2; b = e.copy()
    return g & ~e


def overlap_row(m, xy, size, var):
    """Actual lesion overlap of one shape footprint: on the 224 mask grid and at native resolution (mask nearest-upsampled)."""
    fp = footprint(var, (224, 224), xy); m = np.asarray(m).astype(bool); W, H = size
    ov224 = float(m[fp].mean()); bnd = float(_ring(m)[fp].mean())
    from PIL import Image, ImageDraw
    x, y = xy; sx, sy = W / 224, H / 224; im = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(im)
    if var == "square":
        cx, cy, h = x + D224 / 2, y + D224 / 2, SQUARE_SIDE / 2; dr.rectangle([(cx - h) * sx, (cy - h) * sy, (cx + h) * sx - 1, (cy + h) * sy - 1], fill=1)
    else: dr.ellipse([x * sx, y * sy, (x + D224) * sx - 1, (y + D224) * sy - 1], fill=1)
    yy, xx = np.nonzero(np.asarray(im)); ovn = float(m[np.minimum(yy * 224 // H, 223), np.minimum(xx * 224 // W, 223)].mean())
    edge = bool(fp[0].any() or fp[-1].any() or fp[:, 0].any() or fp[:, -1].any())
    return {"fp_px224": int(fp.sum()), "overlap224": ov224, "overlap_native": ovn, "fp_px_native": int(len(yy)), "boundary_frac": bnd, "touches_edge": edge}


def overlap_audit(ds):
    """Every applicable image of the P4 cohort (the label-free extraction superset): actual square / disc footprint overlap with the lesion
    mask for each registered placement, against the registered thresholds (inside >= 0.95, outside <= 0.02).  The neutral disc and the
    registered black disc share one footprint (same geometry).  Report-only: the cohort is not changed.  Per-image rows stay private."""
    from PIL import Image
    cfg = setup(ds); rows = []
    if ds == "pad":
        sys.path.insert(0, str(ROOT / "scripts/replication/p27_padufes")); import evaluate as P27; size = lambda n: Image.open(P27.IM / (Path(n).stem + ".jpg")).size
        feas = dict(zip(*[pd.read_csv(P27.W / "table.csv", usecols=["img_id", "feasible"])[c] for c in ("img_id", "feasible")]))
    else:
        import location as LOC; size = lambda n: Image.open(LOC.IMG / n).size; feas = {n: True for n in cfg["names"]}
    for n in cfg["names"]:
        sz = size(n); m = cfg["M"][n]
        for v in POS:
            xy = cfg["place"](n, v); box = _box_frac(m, xy)
            for var in ("disc", "square"):
                r = overlap_row(m, xy, sz, var); ok = (lambda f: f >= IN_MIN) if v == "inside" else (lambda f: f <= OUT_MAX)
                rows.append({"dataset": ds, "image": n, "registered_feasible": bool(feas.get(n, False)), "position": v, "shape": var, "width": sz[0], "height": sz[1],
                             "registered_box_frac": box, "box_ok": ok(box), **r, "ok224": ok(r["overlap224"]), "ok_native": ok(r["overlap_native"])})
    A = pd.DataFrame(rows); P4.mkdir(parents=True, exist_ok=True); A.to_csv(P4 / f"overlap_audit_{ds}.csv.gz", index=False)     # private (image names)
    return A, overlap_summary(A)


def overlap_summary(A, cohort="extraction superset (every applicable image)"):
    g = A.groupby(["dataset", "registered_feasible", "position", "shape"])
    S = g.agg(images=("image", "count"), box_violations=("box_ok", lambda x: int((~x).sum())), violations224=("ok224", lambda x: int((~x).sum())),
              violations_native=("ok_native", lambda x: int((~x).sum())), overlap224_mean=("overlap224", "mean"), overlap224_min=("overlap224", "min"),
              overlap224_max=("overlap224", "max"), overlap_native_min=("overlap_native", "min"), overlap_native_max=("overlap_native", "max"),
              boundary_frac_mean=("boundary_frac", "mean"), boundary_frac_max=("boundary_frac", "max"), touches_edge=("touches_edge", "sum"),
              fp_px224=("fp_px224", "mean")).reset_index()
    S.insert(0, "cohort", cohort); S.insert(0, "mark", "*"); S["threshold"] = np.where(S.position == "inside", f">= {IN_MIN}", f"<= {OUT_MAX}"); return S


SCORED = {}                         # position -> image names P4.1 / P4.2 score (filled by frozen_controls)
EVLOG = []                          # every P4 statistics input (folds + per-image predictions) and a digest of its output, saved privately


def ev_digest(E):
    """sha1 over every point value and bootstrap distribution of an Ev (key order fixed)."""
    import hashlib
    h = hashlib.sha1()
    for k in sorted(E.P, key=repr):
        h.update(repr(k).encode()); h.update(json.dumps({m: float(v) for m, v in sorted(E.pts[k].items())}, sort_keys=True).encode())
        for m in sorted(E.D[k]): h.update(np.ascontiguousarray(np.asarray(E.D[k][m], np.float64)).tobytes())
    return h.hexdigest()


def _Ev(folds, P):
    import stages as St
    E = St.Ev(folds, P); EVLOG.append({"folds": folds, "P": dict(P), "digest": ev_digest(E), "summary": ev_summary(E)}); return E


def ev_summary(E):
    """Point value and 95 % interval of every (key, metric): what the P4 tables report."""
    out = {}
    for k in sorted(E.P, key=repr):
        for m in X.BIN_METRICS:
            d = np.asarray(E.d(k, m), np.float64); out[f"{json.dumps(k if isinstance(k, str) else list(k))}|{m}"] = [float(E.pt(k, m)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
    return out


def save_evlog(name):
    """Private: P4 / preds_<name>.npz (labels, groups, predictions; no pickle) + .json (keys, digests).  Report-only addition (STATUS
    2026-12-18): lets the aggregate P4 statistics be regenerated from saved predictions without any fit."""
    arr, idx = {}, []
    for i, e in enumerate(EVLOG):
        for j, (y, g) in enumerate(e["folds"]):
            g = np.asarray(g); arr[f"{i}|f{j}|y"] = np.asarray(y); arr[f"{i}|f{j}|g"] = g if g.dtype.kind in "iufb" else g.astype(str)   # numeric groups keep their order
        keys = []
        for q, k in enumerate(sorted(e["P"], key=repr)):
            keys.append(json.dumps(k if isinstance(k, str) else list(k)))
            for j, p in enumerate(e["P"][k]): arr[f"{i}|k{q}|f{j}"] = np.asarray(p, np.float64)
        idx.append({"n_folds": len(e["folds"]), "keys": keys, "digest": e["digest"], "summary": e["summary"]})
    P4.mkdir(parents=True, exist_ok=True); np.savez_compressed(P4 / f"preds_{name}.npz", **arr); json.dump(idx, open(P4 / f"preds_{name}.json", "w"), indent=0)
    EVLOG.clear(); return P4 / f"preds_{name}.npz"


def regen_evlog(name):
    """Recompute every saved P4 Ev from the saved predictions: (n, n bitwise identical, max |diff| of the reported points / 95 % bounds)."""
    import stages as St
    idx = json.load(open(P4 / f"preds_{name}.json")); ok = 0; mx = 0.0
    with np.load(P4 / f"preds_{name}.npz", allow_pickle=False) as z:
        for i, e in enumerate(idx):
            folds = [(z[f"{i}|f{j}|y"], z[f"{i}|f{j}|g"]) for j in range(e["n_folds"])]
            P = {}
            for q, kj in enumerate(e["keys"]):
                k = json.loads(kj); k = k if isinstance(k, str) else tuple(k); P[k] = [z[f"{i}|k{q}|f{j}"] for j in range(e["n_folds"])]
            E = St.Ev(folds, P); ok += ev_digest(E) == e["digest"]; new = ev_summary(E)
            for k, v in e["summary"].items():
                for a, b in zip(v, new[k]):
                    if a is not None and b is not None and np.isfinite(a) and np.isfinite(b): mx = max(mx, abs(a - b))
    return len(idx), ok, mx


def overlap_for_scoring(ds):
    """Before any P4 score: the label-free overlap audit (rerun if its private file is missing), aggregate written to the results."""
    f = P4 / f"overlap_audit_{ds}.csv.gz"
    if f.exists(): A = pd.read_csv(f, dtype={"image": str}); S = overlap_summary(A)
    else: A, S = overlap_audit(ds)
    out = RESX / f"p4_overlap_audit_{ds}.csv"; RESX.mkdir(parents=True, exist_ok=True); S.to_csv(out, index=False)
    R.manifest_add({"stage": f"p4_overlap_audit {ds}", "files": R.file_hashes([f, out])})
    R.status(f"P4 mask-overlap audit ({ds}, before any P4 score): {S.images.max()} images per position / shape; violations of the registered thresholds "
             f"(inside >= {IN_MIN}, outside <= {OUT_MAX}) on the 224 grid: {int(S.violations224.sum())}, at native resolution: {int(S.violations_native.sum())}; "
             f"cohort unchanged ({out.relative_to(ROOT)}).")
    return A


def overlap_scored_subset(ds, A):
    """The same audit restricted to the images P4.1 / P4.2 actually scored (per position); appended to the aggregate file."""
    parts = [A[(A.position == v) & A.image.isin(SCORED.get(v, set()))] for v in POS]; B = pd.concat(parts)
    if not len(B): return
    out = RESX / f"p4_overlap_audit_{ds}.csv"; pd.concat([pd.read_csv(out), overlap_summary(B, "scored disc-present reversed-test images")]).to_csv(out, index=False)


# ------------------------------------------------------------------ scoring helpers
class VarFeats:
    """W (4 blocks) and lesion (masked || ring) features of one P4 variant, looked up by image name."""
    def __init__(self, cfg, tag):
        z = np.load(P4 / "pd" / f"{tag}.npz"); kp = {str(k): i for i, k in enumerate(z["keys"])}; self.F = z["F"]; self.wi = {n: kp[str(cfg["wkey"](n))] for n in cfg["names"]}
        self.li = {n: i for i, n in enumerate(pd.read_csv(P4 / f"{cfg['tag']}_names.csv").name)}; assert list(self.li) == list(cfg["names"])
        self.L = [np.load(P4 / "v8" / f"{tag}_pd_{v}.npy", mmap_mode="r") for v in ("masked", "ring")]

    def w(self, names): F = self.F[[self.wi[n] for n in names]].astype(np.float64); return [F[:, j] for j in range(4)]

    def l(self, names): ix = [self.li[n] for n in names]; return np.concatenate([np.asarray(a[ix], np.float64) for a in self.L], 1)


def variant_blocks(Btest, pres, vblocks):
    """Reversed-test blocks with the disc-present rows replaced by the variant's blocks (rows in the same order)."""
    out = [np.array(b, np.float64, copy=True) for b in Btest]; pres = np.asarray(pres, bool)
    assert all(len(v) == int(pres.sum()) for v in vblocks), "variant rows misaligned"
    for j in range(len(out)): out[j][pres] = vblocks[j]
    return out


EXPERIMENT = {"square": "P4.1 unseen artifact (square)", "neutral": "P4.2 neutral occluder", "nochange": "P4.2 no-change render"}


def control_rows(base, folds, P, IV):
    """P[(arm, position, kind)] = per-split probability arrays, kind in disc / clean / square / neutral / nochange; IV[position] = per-split
    intervened masks.  AUROC per variant; paired differences vs the registered disc and vs clean; clean -> variant shifts; identity check."""
    import stages as St
    rows = []
    for v in POS:
        Pv = {k: [np.c_[1 - p, p] for p in ps] for k, ps in P.items() if k[1] == v}
        if not Pv: continue
        E = _Ev(folds, Pv); iv = np.concatenate(IV[v]); y = np.concatenate([f[0] for f in folds])
        for arm in sorted({k[0] for k in Pv}):
            for var in ("square", "neutral", "nochange"):
                k = (arm, v, var)
                if k not in Pv: continue
                b = {**base, "experiment": EXPERIMENT[var], "arm": arm, "position": v, "variant": var}
                rows.append({**b, "metric": "auroc", "value": E.pt(k), **{q: X.interval(E.d(k))[q] for q in ("lo95", "hi95")}})
                for o, nm_ in (("disc", "registered disc"), ("clean", "clean")):
                    rows.append({**b, "metric": f"auroc difference vs {nm_}", "value": E.pt(k) - E.pt((arm, v, o)), **{q: X.interval(E.d(k) - E.d((arm, v, o)))[q] for q in ("lo95", "hi95", "p")}})
                pc = np.concatenate(P[(arm, v, "clean")]); pv = np.concatenate(P[k])
                rows += [{**r, "reference": "clean"} for r in X.sensitivity_rows(pc, pv, y, iv, **b, metric="shift")]
                if var == "nochange": rows.append({**b, "metric": "max |p(no-change) - p(clean)| on intervened images", "value": float(np.abs(pv - pc)[iv].max())})
    return rows


def frozen_controls(ds, a7, a8):
    """P4.1 / P4.2 rows for one dataset: the frozen A1 / A4 / A7 heads (5 blocks) and T1-T4 heads (W), each asserted to reproduce its scored
    test predictions, applied to the variant renders of the disc-present reversed-test rows of every split."""
    import data as Dt, stages as St, ablate
    VFm = Dt.cpu_leace(); from probe import BlockProbe
    cfg = setup(ds); FV = {(var, v): VarFeats(cfg, tag) for var, v, tag in variant_tags(cfg)}; base = {"mark": "*", "dataset": ds}; rows = []
    saved7 = St.accepted_reference_predictions(ds); D, _ = Dt.LOC[ds](); P, IV, folds, skip = {}, {v: [] for v in POS}, None, {}
    for v in POS:
        fl = []
        for s, S in enumerate(D[v]):
            B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr = ix["train"]; pres = np.asarray(S["pres_test"], bool); ids = np.asarray(S["test_ids"]).astype(str); pn = list(ids[pres]); SCORED.setdefault(v, set()).update(pn)
            c7 = next(c for c in a7["choices"] if c["dataset"] == ds and c["position"] == v and c["split"] == S["split"]); heads = {}
            if c7["A7"] is not None: heads["A7"] = X.A7(c7["A7"]["alpha"], c7["A7"]["C"], True, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], A[tr])
            else: skip[("A7", v)] = "stopped in development"
            for arm in ("A1", "A4"):
                if saved7.get(arm) is None: skip[(arm, v)] = "reference not accepted"; continue
                a_, c_ = Dt.locked(ds, arm, v)[0][s]; heads[arm] = ablate.Arm(arm, a_, c_).fit([b[tr] for b in B], yy[tr], A[tr])
            Bt = [b[ix["test"]] for b in B]; Bc = [b[ix["clean"]] for b in B]
            for arm, h in heads.items():
                pdisc = h.predict_proba(Bt)[:, 1]; ref = saved7.get(arm)
                if ref is None or not ((ref.split == S["split"]) & (ref.position == v)).any(): skip[(arm, v)] = "no saved scored predictions"; continue
                q = ref[(ref.split == S["split"]) & (ref.position == v) & (ref.test == "reversed")].set_index("image").loc[ids].p1.to_numpy()
                assert np.abs(pdisc - q).max() < 1e-9, ("P4 head != scored head", ds, arm, v, S["split"], float(np.abs(pdisc - q).max()))
                P.setdefault((arm, v, "disc"), []).append(pdisc); P.setdefault((arm, v, "clean"), []).append(h.predict_proba(Bc)[:, 1])
                for var in ("square", "neutral", "nochange"):
                    f = FV[(var, v if var != "nochange" else "any")]; P.setdefault((arm, v, var), []).append(h.predict_proba(variant_blocks(Bt, pres, f.w(pn) + [f.l(pn)]))[:, 1])
            IV[v].append(pres); fl.append((S["y_test"], S["groups_test"]))
        folds = folds or fl
    n_split = len(folds); P = {k: p for k, p in P.items() if len(p) == n_split}           # an arm missing in any split is reported unavailable, not partially
    for (arm, v), why in skip.items(): rows.append({**base, "experiment": "P4.1/P4.2", "arm": arm, "position": v, "status": f"unavailable ({why})"})
    rows += control_rows(base, folds, P, IV)
    C8 = {(c["split"], c["arm"]): c for c in a8["choices"] if c.get("dataset") == ds and "arm" in c}; P8, IV8, f8 = {}, {v: [] for v in POS}, []
    r8f = PRIV / f"a8_predictions_{ds}.csv.gz"; r8 = pd.read_csv(r8f, dtype={"image": str, "split": str}) if r8f.exists() else None
    for S8 in St.a8_sets(ds):
        ids8 = np.asarray(S8["test"]["clean"][3]).astype(str)
        for arm in ("T1", "T2", "T3", "T4"):
            c = C8.get((S8["split"], arm))
            if c is None or c.get("status") != "ok": skip[(arm, "both")] = "A8 arm stopped or not frozen"; continue
            h, tf, _ = St.fit8(arm, S8, c["C"], c["lambda"]); mf = X.material_failure(h)
            if mf: skip[(arm, "both")] = f"stopped at scoring: {mf}"; continue
            for v in POS:
                pres = S8["test"][v][4]; pn = list(ids8[pres]); pdisc = h.predict_proba(tf(S8["test"][v][0]))[:, 1]
                if r8 is not None:
                    q = r8[(r8.split == S8["split"]) & (r8.arm == arm) & (r8.position == v)].set_index("image").loc[ids8].p1.to_numpy()
                    assert np.abs(q - pdisc).max() < 1e-9, ("P4 A8 head != scored head", ds, arm, v, S8["split"])
                P8.setdefault((arm, v, "disc"), []).append(pdisc); P8.setdefault((arm, v, "clean"), []).append(h.predict_proba(tf(S8["test"]["clean"][0]))[:, 1])
                for var in ("square", "neutral", "nochange"):
                    f = FV[(var, v if var != "nochange" else "any")]; P8.setdefault((arm, v, var), []).append(h.predict_proba(tf(variant_blocks(S8["test"][v][0], pres, f.w(pn))))[:, 1])
        for v in POS: IV8[v].append(S8["test"][v][4])
        f8.append((S8["test"]["clean"][1], S8["test"]["clean"][2]))
    P8 = {k: p for k, p in P8.items() if len(p) == len(f8) and k[0] not in {a for a, _ in skip if _ == "both"}}
    for (arm, v), why in skip.items():
        if v == "both": rows.append({**base, "experiment": "P4.1/P4.2", "arm": arm, "status": f"unavailable ({why})"})
    return rows + control_rows(base, f8, P8, IV8)


def p4_score(ds="pad"):
    R.gate("p4", R.EST_H["p4"] if ds == "pad" else 1.5)
    with R.Lock():
        import data as Dt
        VFm = Dt.cpu_leace(); from probe import BlockProbe
        a7 = R.frozen("a7"); a8 = R.frozen("a8")
        if a7 is None or a8 is None: sys.exit("refused: P4 needs the frozen A7 and A8 choices")
        if not (P4 / f"extract_{ds}.done").exists(): sys.exit(f"refused: P4 renders / features missing (p4_extract {ds})")
        mk = R.Marker(R.marker_key("p4", ds, "all", "all", {"a7": a7, "a8": a8, "renders": (P4 / f"extract_{ds}.done").read_text()}))   # one-time P4 score
        if mk.begin({"study": f"p4_{ds}"}) == "resume": print("resuming an interrupted P4 score (same frozen inputs)", flush=True)
        ov = overlap_for_scoring(ds); rows = frozen_controls(ds, a7, a8); overlap_scored_subset(ds, ov)
        if ds == "pad":
            import stages as St
            D, _ = Dt.pad_e5(); S8 = St.a8_sets("pad")[0]
            rows += dermlip_transfer(D, S8); rows += label_sensitivity(D, S8, a7, VFm, BlockProbe); rows += a7_timing()
        out = RESX / ("p4_results.csv" if ds == "pad" else f"p4_results_{ds}.csv"); pd.DataFrame(rows).to_csv(out, index=False)
        save_evlog(ds)
        (P4 / f"score_{ds}.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime())); mk.finish({"study": f"p4_{ds}", "rows": len(rows)})
        if ds == "pad": (P4 / "score.done").write_text((P4 / "score_pad.done").read_text())        # legacy name (see p4_extract)
        R.status(f"P4 scored (*) on {ds}: {len(rows)} rows in {out.relative_to(ROOT)}.")
        import stages as St; St.push_results("A73 am. 17: P4 scored (*), aggregate results")


# ------------------------------------------------------------------ P4.3 DermLIP transfer (PAD E5)
def _dl(set_, keys, root=Path("/workspace/data/final/loc")):
    z = np.load(root / f"feat_DermLIP_PanDerm-B_{set_}.npz"); pos = {str(k): i for i, k in enumerate(z["keys"])}; return np.asarray(z["X"][[pos[str(k)] for k in keys]], np.float64)


def probe_select(Xtr, ytr, Xva, yva, A=None, erase=False):
    """One-block probe (BlockProbe, as the registered heads), C on validation AUROC under the author's grid-failure rule; optional
    within-class LEACE over the eligible training flags.  Returns (predict(X) or None, report)."""
    import data as Dt; VFm = Dt.cpu_leace(); from probe import BlockProbe
    from sklearn.metrics import roc_auc_score
    f = VFm.leace_map(Xtr, ytr, A) if (erase and A is not None and VFm.eligible(A, ytr)) else None; t = (lambda Z: f(Z).astype(np.float64)) if f else (lambda Z: Z)
    sc, fails, ms = {}, {}, {}
    for c in (0.3, 1.0, 3.0, 10.0, 30.0):
        m = BlockProbe([1.0], c, maxiter=500, device="cpu").fit([t(Xtr)], ytr); sc[(0.0, c)] = roc_auc_score(yva, m.predict_proba([t(Xva)])[:, 1]); ms[c] = X.fit_message(m)["message"]
        if X.material_failure(m): fails[(0.0, c)] = f"{X.material_failure(m)} | {ms[c]}"
    k, st, guard = X.guarded_select(sc, fails); rep = {"grid": f"{len(fails)} of {len(sc)} failed; guard {'fired' if guard else 'not fired'}", "status": st,
                                                        "failed": json.dumps({str(q[1]): r for q, r in fails.items()}), "erased": bool(f)}
    if k is None: return None, rep
    m = BlockProbe([1.0], k[1], maxiter=500, device="cpu").fit([t(Xtr)], ytr)
    if X.material_failure(m): return None, {**rep, "status": f"stopped at scoring: {X.material_failure(m)}"}
    return (lambda Z: m.predict_proba([t(Z)])[:, 1]), {**rep, "C": k[1]}


def _e5():
    d = pd.read_csv("/workspace/data/final/loc/table_e5.csv"); st = np.array([Path(n).stem + ".png" for n in d.img_id])
    idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}
    return d, st, d.pres.to_numpy().astype(bool), d.mal.to_numpy().astype(int), idx


def dl_arms(root, label, rows, base):
    """Per position: predictions of the whole-image (root = loc) or masked-only (root = masked features) DermLIP probe, with and without
    within-class LEACE (presence flag of the correlated training environment), selected on that position's validation environment."""
    d, st, pres, y, idx = _e5(); Xc = _dl("clean", st, root); preds = {}
    def env(r, v):
        o = Xc[r].copy(); pr = pres[r]
        if pr.any(): o[pr] = _dl(v, st[r][pr], root)
        return o
    for v in POS:
        tr, va, te = idx["train"], idx["val"], idx["test"]
        for erase in (False, True):
            name = label + (" + within-class LEACE" if erase else "")
            f, rep = probe_select(env(tr, v), y[tr], env(va, v), y[va], pres[tr][:, None].astype(int), erase)
            rows.append({**base, "arm": name, "position": v, "metric": "selection", "value": rep.get("C"), **{k: rep[k] for k in ("grid", "status", "failed", "erased")}})
            if f is not None: preds[(name, v, "reversed")] = f(env(te, v)); preds[(name, v, "clean")] = f(Xc[te])
    return preds


def official_probe():
    d, st, pres, y, idx = _e5(); te = idx["test"]; out = {}
    for v in POS:
        for w in TESTS4:
            q = pd.read_csv(Path("/workspace/data/final/loc") / f"probe_DermLIP_PanDerm-B_{v}_{w}.csv").set_index("image").loc[st[te]]; out[("official probe", v, w)] = q.p1.to_numpy()
    return out


TESTS4 = ("reversed", "clean")


def dl_rows(base, preds, pairs):
    import stages as St
    d, st, pres, y, idx = _e5(); te = idx["test"]; folds = [(y[te], d.patient_id.to_numpy()[te])]; rows = []
    E = _Ev(folds, {k: [np.c_[1 - p, p]] for k, p in preds.items()})
    for k in preds: rows.append({**base, "arm": k[0], "position": k[1], "variant": k[2], "metric": "auroc", "value": E.pt(k), **{q: X.interval(E.d(k))[q] for q in ("lo95", "hi95")}})
    for a, b in pairs:
        for v in POS:
            for w in TESTS4:
                if (a, v, w) in preds and (b, v, w) in preds:
                    rows.append({**base, "arm": f"{a} - {b}", "position": v, "variant": w, "metric": "auroc difference", "value": E.pt((a, v, w)) - E.pt((b, v, w)),
                                 **{q: X.interval(E.d((a, v, w)) - E.d((b, v, w)))[q] for q in ("lo95", "hi95", "p")}})
                else: rows.append({**base, "arm": f"{a} - {b}", "position": v, "variant": w, "status": "unavailable (an arm stopped)"})
    return rows


def dermlip_transfer(D, S8):
    """P4.3 (PAD E5, DermLIP PanDerm-B): official probe (saved), matched whole-image probe with / without within-class LEACE, triplet
    augmentation with / without the A8 penalty.  Selections on validation under the author's grid-failure rule."""
    from sklearn.metrics import roc_auc_score
    d, st, pres, y, idx = _e5(); te = idx["test"]; rows = []; base = {"mark": "*", "experiment": "P4.3 DermLIP transfer", "dataset": "pad"}
    Xc = _dl("clean", st); folds = [(y[te], d.patient_id.to_numpy()[te])]
    def env(rows_, v):
        o = Xc[rows_].copy(); pr = pres[rows_]
        if pr.any(): o[pr] = _dl(v, st[rows_][pr])
        return o
    preds = {**official_probe(), **dl_arms(Path("/workspace/data/final/loc"), "matched whole-image probe", rows, base)}
    rows += dl_rows(base, preds, [("matched whole-image probe", "official probe"), ("matched whole-image probe + within-class LEACE", "official probe")])
    if not all((PRIV / "padx" / f"feat_DermLIP_PanDerm-B_{v}.npz").exists() for v in POS):
        return rows + [{**base, "arm": "triplet augmentation (+/- A8 penalty)", "status": "deferred: DermLIP features of the PAD extension renders missing (P4-extract)"}]
    # triplets on DermLIP features: every training original clean / inside / outside (registered renders for disc-present, extension renders otherwise)
    tr = idx["train"]; n = len(tr)
    def disc(v):
        o = np.zeros((n, Xc.shape[1])); pr = pres[tr]; o[pr] = _dl(v, st[tr][pr]); o[~pr] = _dl(v, st[tr][~pr], PRIV / "padx"); return o
    Bt = [np.concatenate([Xc[tr], disc("inside"), disc("outside")])]; yt = np.tile(y[tr], 3); orig = np.tile(np.arange(n), 3); var = np.repeat([0, 1, 2], n)
    val = {v: env(idx["val"], v) for v in POS}; tst = {v: env(te, v) for v in POS}; P = {}
    for name, pen in (("triplet augmentation", False), ("triplet augmentation + A8 penalty", True)):
        sc, fails = {}, {}
        for l in ((0.0,) if not pen else (0.01, 0.1, 1.0)):
            for c in (0.3, 1.0, 3.0, 10.0, 30.0):
                h = X.PairHead(c, l).fit(Bt, yt, orig, var); mf = X.material_failure(h)
                if mf: fails[(l, c)] = f"{mf} | {h.message}"
                sc[(l, c)] = np.mean([roc_auc_score(y[idx["val"]], h.predict_proba([val[v]])[:, 1]) for v in POS])
        k, gst, guard = X.guarded_select(sc, fails)                                    # author's grid-failure rule
        rows.append({**base, "arm": name, "metric": "grid", "value": f"{len(fails)} of {len(sc)} failed; guard {'fired' if guard else 'not fired'}", "status": gst, "failed": json.dumps({str(q): r for q, r in fails.items()})})
        if k is None: continue
        h = X.PairHead(k[1], k[0]).fit(Bt, yt, orig, var); rows.append({**base, "arm": name, "metric": "selected (lambda, C)", "value": str(k)})
        if X.material_failure(h): rows.append({**base, "arm": name, "status": f"stopped at scoring: {X.material_failure(h)}"}); continue
        for v in POS:
            p = h.predict_proba([tst[v]])[:, 1]; q = h.predict_proba([Xc[te]])[:, 1]; P[(name, v, "reversed")] = [np.c_[1 - p, p]]; P[(name, v, "clean")] = [np.c_[1 - q, q]]
    E = _Ev(folds, P)
    for k_ in P: rows.append({**base, "arm": k_[0], "position": k_[1], "variant": k_[2], "metric": "auroc", "value": E.pt(k_), **{q: X.interval(E.d(k_))[q] for q in ("lo95", "hi95")}})
    if all(("triplet augmentation + A8 penalty", v, "reversed") in P and ("triplet augmentation", v, "reversed") in P for v in POS):
        a, b = "triplet augmentation + A8 penalty", "triplet augmentation"
        rows.append({**base, "arm": f"{a} - {b}", "metric": "worse-position reversed AUROC difference", "value": min(E.pt((a, v, "reversed")) for v in POS) - min(E.pt((b, v, "reversed")) for v in POS),
                     **{q: X.worse_position_contrast(E.d((a, "inside", "reversed")), E.d((a, "outside", "reversed")), E.d((b, "inside", "reversed")), E.d((b, "outside", "reversed")))[q] for q in ("lo95", "hi95", "p")}})
    return rows


# ------------------------------------------------------------------ P4.4 artifact-label sensitivity (PAD E5), am. 12 generators
def noisy_flags(At, p, seed, k):
    """am. 12 (abl12.run) noisy-flag generator: each training flag flipped with probability p; rng [seed, round(100 p), k]."""
    rng = np.random.default_rng([seed, int(round(p * 100)), k]); flip = rng.random(At.shape) < p; return np.where(flip, 1 - At, At), float(flip.mean())


def predicted_flags(Xw, At, seed, k):
    """am. 12 (abl12.run) detector: logistic regression on the standardised W blocks, trained on a random 10 % of the training rows (rng
    [seed, k]); constant prediction if the 10 % sample has one class."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ntr = len(At); rng = np.random.default_rng([seed, k]); sub = np.zeros(ntr, bool); sub[rng.permutation(ntr)[:int(np.ceil(0.10 * ntr))]] = True; Ap = At.copy(); accs = []
    for j in range(At.shape[1]):
        t = At[sub, j]
        if len(np.unique(t)) < 2: pred = np.full(ntr, int(t[0])); note = "single class in the 10 % sample: constant prediction"
        else: pred = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xw[sub], t).predict_proba(Xw)[:, 1] >= 0.5).astype(int); note = ""
        Ap[:, j] = pred; accs.append({"flag": j, "acc_heldout": float((pred[~sub] == At[~sub, j]).mean()), "note": note})
    return Ap, accs


def label_sensitivity(D, S8, a7, VFm, BlockProbe):
    import stages as St
    from sklearn.metrics import roc_auc_score
    rows = []; base = {"mark": "*", "experiment": "P4.4 artifact-label sensitivity", "dataset": "pad"}
    for v in POS:                                                                      # A7: flags of the correlated training environment, reselected on validation
        S = D[v][0]; B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr, va = ix["train"], ix["val"]; At = A[tr]; y = S["y_test"]; folds = [(y, S["groups_test"])]
        Xw = np.concatenate([b[tr] for b in B[:4]], 1); settings = [("true flags", 0, At, {})]
        for seed in range(3):
            An, sh = noisy_flags(At, 0.1, seed, 0); settings.append(("noisy flags p=0.1", seed, An, {"flags_flipped_share": sh}))
            Ap, acc = predicted_flags(Xw, At, seed, 0); settings.append(("predicted flags (10 % labelled)", seed, Ap, {"detector": json.dumps(acc)}))
        P = {}
        for name, seed, Af, extra in settings:
            sc, fails = {}, {}
            for a in VFm.ALPHAS:
                for c in VFm.CS:
                    m = X.A7(a, c, True, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], Af); sc[(a, c)] = VFm.score("auroc", yy[va], m.predict_proba([b[va] for b in B]))
                    if X.material_failure(m): fails[(a, c)] = X.material_failure(m)
            k, st, guard = X.guarded_select(sc, fails)                                 # author's grid-failure rule
            if k is None: rows.append({**base, "arm": "A7", "position": v, "variant": f"{name} (seed {seed})", "status": st, "failed": json.dumps({str(q): r for q, r in fails.items()})}); continue
            m = X.A7(k[0], k[1], True, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], Af)
            if X.material_failure(m): rows.append({**base, "arm": "A7", "position": v, "variant": f"{name} (seed {seed})", "status": f"stopped at scoring: {X.material_failure(m)}"}); continue
            for w, r in (("reversed", ix["test"]), ("clean", ix["clean"])): P[(f"A7 | {name} | {seed}", v, w)] = [m.predict_proba([b[r] for b in B])]
            rows.append({**base, "arm": "A7", "position": v, "variant": f"{name} (seed {seed})", "metric": "selected (alpha, C); flags used", "value": f"{k}; {m.used}", **extra})
        E = _Ev(folds, P)
        for key in P:
            rows.append({**base, "arm": "A7", "position": v, "variant": key[0].split(" | ", 1)[1], "test": key[2], "metric": "auroc", "value": E.pt(key), **{q: X.interval(E.d(key))[q] for q in ("lo95", "hi95")}})
            t0 = (f"A7 | true flags | 0", v, key[2])
            if key != t0 and t0 in P: rows.append({**base, "arm": "A7", "position": v, "variant": key[0].split(" | ", 1)[1], "test": key[2], "metric": "auroc difference vs true flags", "value": E.pt(key) - E.pt(t0),
                                       **{q: X.interval(E.d(key) - E.d(t0))[q] for q in ("lo95", "hi95", "p")}})
    # T4: triplet flags (presence 0 / 1 / 1), the same generators on the triplet rows
    At = S8["trip"][4]; Xw = np.concatenate(S8["trip"][0], 1); settings = [("true flags", 0, At, {})]
    for seed in range(3):
        An, sh = noisy_flags(At, 0.1, seed, 0); settings.append(("noisy flags p=0.1", seed, An, {"flags_flipped_share": sh}))
        Ap, acc = predicted_flags(Xw, At, seed, 0); settings.append(("predicted flags (10 % labelled)", seed, Ap, {"detector": json.dumps(acc)}))
    y8 = S8["test"]["clean"][1]; folds = [(y8, S8["test"]["clean"][2])]; P = {}
    for name, seed, Af, extra in settings:
        c, diag = St.select8(S8, "T4", fit=lambda arm, S, C, lam, Af=Af: St.fit8(arm, S, C, lam, flags=Af))
        if c["status"] != "ok": rows.append({**base, "arm": "T4", "variant": f"{name} (seed {seed})", "status": c["status"]}); continue
        h, tf, _ = St.fit8("T4", S8, c["C"], c["lambda"], flags=Af)
        for v in POS: P[(f"T4 | {name} | {seed}", v, "reversed")] = [h.predict_proba(tf(S8["test"][v][0]))]
        P[(f"T4 | {name} | {seed}", "both", "clean")] = [h.predict_proba(tf(S8["test"]["clean"][0]))]
        rows.append({**base, "arm": "T4", "variant": f"{name} (seed {seed})", "metric": "selected (lambda, C)", "value": f"({c['lambda']}, {c['C']})", **extra})
    E = _Ev(folds, P)
    for key in P:
        rows.append({**base, "arm": "T4", "position": key[1], "variant": key[0].split(" | ", 1)[1], "test": key[2], "metric": "auroc", "value": E.pt(key), **{q: X.interval(E.d(key))[q] for q in ("lo95", "hi95")}})
        t0 = ("T4 | true flags | 0", key[1], key[2])
        if key != t0 and t0 in P: rows.append({**base, "arm": "T4", "position": key[1], "variant": key[0].split(" | ", 1)[1], "test": key[2], "metric": "auroc difference vs true flags",
                                               "value": E.pt(key) - E.pt(t0), **{q: X.interval(E.d(key) - E.d(t0))[q] for q in ("lo95", "hi95", "p")}})
    return rows


# ------------------------------------------------------------------ A7 timing (after the official timing; separate from it)
def a7_timing(need=None):
    """Masked-view-only (A7) vs masked + ring (A1-A6 lesion block) PanDerm-L lesion-feature time per image (8 D4 views each), measured in
    p4_extract on the same 96 PAD images and code path, after the official timing.  Includes model loading (one-off) in both."""
    f = RESX / "p4_timing.json"
    if not f.exists(): return [{"mark": "*", "experiment": "A7 timing", "status": "not measured yet (p4_extract)"}]
    return [{"mark": "*", "experiment": "A7 timing", "arm": "A7 (masked only)" if r["views"] == "masked" else "A1-A6 lesion block (masked + ring)", "metric": "s per image (lesion features)",
             "value": r["s_per_image"], "n": r["images"]} for r in json.load(open(f))]


# ------------------------------------------------------------------ P4.3 masked-only DermLIP arms (PAD E5; formerly deferred cost item)
DLM = P4 / "dlm"


def p4_dlm_extract():
    """Masked views (armv3.mask_image: the lesion mask resized to the image, background = MEAN_RGB, as the PanDerm-L masked view) of every
    PAD E5 clean image and registered inside / outside render, then DermLIP PanDerm-B features via locfeat.dl.  Private."""
    R.gate("p4_extract", 0.4)
    with R.Lock():
        from PIL import Image
        sys.path[:0] = [str(ROOT / "scripts/replication/arm_v3"), str(ROOT / "src"), str(ROOT / "scripts/replication/p27_padufes")]
        import armv3, evaluate as P27
        R.gpu_lane_start()
        md = pd.read_csv(P27.W / "table.csv"); M = np.load(P27.W / "masks224.npy"); Mp = {Path(n).stem: M[i] for i, n in enumerate(md.img_id)}; n_img = {}
        for set_ in ("clean",) + POS:
            src = Path("/workspace/data/final/loc") / set_; out = DLM / set_; out.mkdir(parents=True, exist_ok=True); fl = sorted(src.glob("*.png")); n_img[set_] = len(fl)
            for f in fl:
                g = out / f.name
                if not g.exists():
                    a = np.asarray(Image.open(f).convert("RGB")); tmp = g.with_name(g.stem + ".tmp.png"); Image.fromarray(armv3.mask_image(a, Mp[f.stem])).save(tmp); os.replace(tmp, g)
            if not (DLM / f"feat_DermLIP_PanDerm-B_{set_}.npz").exists(): _dl_extract(DLM, set_)
        R.manifest_add({"stage": "p4_dlm_extract", "images": n_img, "files": R.file_hashes([DLM / f"feat_DermLIP_PanDerm-B_{s_}.npz" for s_ in ("clean",) + POS])})
        (P4 / "extract_dlm.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        R.status(f"P4.3 masked-only DermLIP extraction: masked views of {n_img} PAD E5 images (clean / inside / outside), DermLIP PanDerm-B features (private).")


def p4_dlm_score():
    R.gate("p4", 0.3)
    with R.Lock():
        if not (P4 / "extract_dlm.done").exists(): sys.exit("refused: masked DermLIP features missing (p4_dlm_extract)")
        mk = R.Marker(R.marker_key("p4", "pad", "dlm", "all", {"features": (P4 / "extract_dlm.done").read_text(), "protocol": R.proto_hash()}))   # one-time score
        if mk.begin({"study": "p4_dlm"}) == "resume": print("resuming an interrupted masked-DermLIP score", flush=True)
        rows = []; base = {"mark": "*", "experiment": "P4.3 DermLIP masked-only", "dataset": "pad"}
        preds = {**official_probe(), **dl_arms(Path("/workspace/data/final/loc"), "matched whole-image probe", rows, base), **dl_arms(DLM, "masked-only probe", rows, base)}
        rows += dl_rows(base, preds, [("masked-only probe", "official probe"), ("masked-only probe + within-class LEACE", "official probe"),
                                      ("masked-only probe", "matched whole-image probe"), ("masked-only probe + within-class LEACE", "matched whole-image probe + within-class LEACE"),
                                      ("masked-only probe + within-class LEACE", "masked-only probe")])
        pd.DataFrame(rows).to_csv(RESX / "p4_dermlip_masked.csv", index=False)
        save_evlog("dlm")
        (P4 / "score_dlm.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime())); mk.finish({"study": "p4_dlm", "rows": len(rows)})
        R.status(f"P4.3 masked-only DermLIP scored (*): {len(rows)} rows in results/extensions/a7_a8_pad/p4_dermlip_masked.csv.")
        import stages as St; St.push_results("A73 am. 17: P4 scored (*), aggregate results")


# ------------------------------------------------------------------ A7 timing (§4): alone, both lanes idle, after the official timing
def p4_timing():
    """Masked-view-only (A7) vs masked + ring (A1-A6 lesion block) PanDerm-L lesion-feature time per image on the same 96 PAD E5 test images
    and code path.  Holds both lane locks (nothing else runs), 3 threads as the official cost timing."""
    R.gate("p4_timing", 0.15)
    with R.Lock(lane="both"):
        sys.path[:0] = [str(ROOT / "scripts/replication/v8"), str(ROOT / "scripts/replication/v7l_p1")]
        import v8feats as VF
        cfg = setup("pad"); names = cfg["names"][:96]; VF.OUT = P4 / "timing"; VF.OUT.mkdir(parents=True, exist_ok=True); tm = []
        R.register_gpu_process(lambda: __import__("torch").zeros(1, device="cuda"))
        for views in (["masked"], ["masked", "ring"]):
            t0 = time.perf_counter(); VF.run(None, "pd", views, names=list(names), loader=cfg["src"], M=cfg["M"], tag=f"timing_{'_'.join(views)}_{int(t0)}")
            tm.append({"views": "+".join(views), "images": len(names), "s_per_image": (time.perf_counter() - t0) / len(names), "threads": 3, "alone": True})
        RESX.mkdir(parents=True, exist_ok=True); json.dump(tm, open(RESX / "p4_timing.json", "w"), indent=1)
        (P4 / "timing.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        R.status(f"A7 timing measured alone (both lanes idle): {tm}")

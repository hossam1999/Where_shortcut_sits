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
    return [("P4-extract", "P4.1 / P4.2 PAD E5 renders (square, neutral disc, no-change) + W and lesion features; DermLIP features of the PAD extension renders (GPU)",
             ["p4_extract"], lambda: _done("extract"), "A8-score (P1 / P2 secured); A8-PAD-extract", E["p4_extract"]),
            ("P4-score", "P4.1-P4.4 frozen-head stress tests, occlusion / identity controls, DermLIP transfer, artifact-label sensitivity; A7 timing",
             ["p4_score"], lambda: _done("score"), "P4-extract; A7-score; A8-score", E["p4"])]


def deferred():
    """Registered items not runnable within the current scope / budget: (id, description, dependency, est. hours)."""
    return [("P4.1/4.2-BCN", "P4.1 square and P4.2 neutral / no-change controls on BCN E2 (frozen A1 / A4 / A7 / T1-T4 heads)",
             "cost: ~6,000 disc-present test images x 5 renders, W + lesion features (~3 GPU-h); run only if the budget allows after PAD", 3.5),
            ("P4.3-masked", "DermLIP masked-only arms (PAD E5)", "new DermLIP masked-view extraction for every PAD E5 image and render (cost item, ~0.5 GPU-h); run only if the budget allows", 0.7)]


# ------------------------------------------------------------------ extraction (GPU; after the queue and the exclusive timing)
def _pad_test_present():
    d = pd.read_csv("/workspace/data/final/loc/table_e5.csv"); t = d[(d.split == "test") & d.pres.astype(bool)]; return list(t.img_id)


def p4_extract():
    R.gate("p4_extract", R.EST_H["p4_extract"])
    with R.Lock():
        from PIL import Image
        sys.path.insert(0, str(ROOT / "scripts/replication/p27_padufes")); import evaluate as P27
        sys.path[:0] = [str(ROOT / "scripts/replication/final"), str(ROOT / "scripts/replication/v8"), str(ROOT / "scripts/replication/v7l_p1")]
        import pdfeat, v8feats as VF
        place = pd.read_pickle(P27.W / "place.pkl"); md = pd.read_csv(P27.W / "table.csv"); M = np.load(P27.W / "masks224.npy"); Mp = {n: M[i] for i, n in enumerate(md.img_id)}
        need = _pad_test_present(); audit = []
        for var in VARIANTS:
            for v in (POS if var != "nochange" else ("any",)):
                out = P4 / "png" / f"{var}_{v}"; out.mkdir(parents=True, exist_ok=True)
                for n in need:
                    f = out / f"{Path(n).stem}.png"
                    if not f.exists():
                        a = P27.load(n); r = VARIANTS[var](a, place[n][v if v != "any" else "inside"]); tmp = f.with_name(f.stem + ".tmp.png"); Image.fromarray(r).save(tmp); os.replace(tmp, f)
                for n in need[:60]:                                                   # pixel audit before any score
                    a = P27.load(n); b = np.asarray(Image.open(out / f"{Path(n).stem}.png").convert("RGB")); ch = (a != b).any(2)
                    if var == "nochange": audit.append({"variant": var, "position": v, "image": n, "changed_px": int(ch.sum()), "outside_footprint": int(ch.sum())})
                    else:
                        fp = footprint(var, a.shape, place[n][v]); audit.append({"variant": var, "position": v, "image": n, "changed_px": int(ch.sum()), "outside_footprint": int((ch & ~fp).sum()),
                                                                                  "footprint_px": int(fp.sum())})
        A = pd.DataFrame(audit); assert (A.outside_footprint == 0).all(), "P4 render audit: changes outside the shape footprint"
        RESX.mkdir(parents=True, exist_ok=True); A.groupby(["variant", "position"]).agg(images=("image", "count"), changed_px=("changed_px", "mean"), outside=("outside_footprint", "sum")).reset_index().to_csv(RESX / "p4_render_audit.csv", index=False)
        pdfeat.OUT = P4 / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True); orig = pdfeat.loaders; VF.OUT = P4 / "v8"; VF.OUT.mkdir(parents=True, exist_ok=True)
        keys = [Path(n).stem + ".png" for n in need]
        def loaders(name):
            if name.startswith("p4_"):
                d_ = P4 / "png" / name[3:]; return keys, (lambda k: np.asarray(Image.open(d_ / k).convert("RGB")))
            return orig(name)
        pdfeat.loaders = loaders
        for var in VARIANTS:
            for v in (POS if var != "nochange" else ("any",)):
                tag = f"p4_{var}_{v}"; pdfeat.run(tag); d_ = P4 / "png" / f"{var}_{v}"
                if not (VF.OUT / f"{tag}_pd_ring.npy").exists():
                    VF.run(None, "pd", ["masked", "ring"], names=list(need), loader=(lambda n, d_=d_: np.asarray(Image.open(d_ / f"{Path(n).stem}.png").convert("RGB"))), M=Mp, tag=tag)
        for v in POS:                                                                 # DermLIP PanDerm-B features of the PAD extension renders (P4.3 triplets)
            if not (PRIV / "padx" / f"feat_DermLIP_PanDerm-B_{v}.npz").exists():
                code = (f"import sys; sys.path.insert(0, '{ROOT / 'scripts/replication/final'}'); import locfeat; from pathlib import Path; "
                        f"locfeat.L = Path('{PRIV / 'padx'}'); locfeat.dl('DermLIP_PanDerm-B', '{v}')")
                r = subprocess.run([sys.executable, "-c", code], cwd="/workspace/third_party/Derm1M/linear_probe", env={**os.environ, "PYTHONPATH": "../src"})
                assert r.returncode == 0, "DermLIP extraction of the PAD extension renders failed"
        tm = []                                                                       # A7 timing: after the official timing (the queue gate), separately from it
        for views in (["masked"], ["masked", "ring"]):
            t0 = time.perf_counter(); VF.run(None, "pd", views, names=list(need[:96]), loader=(lambda n: P27.load(n)), M=Mp, tag=f"p4_timing_{'_'.join(views)}_{int(t0)}")
            tm.append({"views": "+".join(views), "images": len(need[:96]), "s_per_image": (time.perf_counter() - t0) / len(need[:96])})
        json.dump(tm, open(RESX / "p4_timing.json", "w"), indent=1)
        (P4 / "extract.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        R.status(f"P4 extraction: {len(need)} PAD E5 disc-present test images x (square, neutral) x 2 positions + no-change rendered (audit: 0 changed pixels outside the "
                 "shape footprint), PanDerm-L W + lesion features; DermLIP PanDerm-B features of the PAD extension renders (private).")


def footprint(var, shape, xy):
    """Boolean pixel footprint of a P4 shape (square or disc), for the render audit."""
    a = np.zeros(shape[:2] + (3,), np.uint8); r = render_square(a, xy, (255, 255, 255)) if var == "square" else render_disc(a, xy, (255, 255, 255)); return r.any(2)


# ------------------------------------------------------------------ scoring helpers
def _p4w(tag, keys):
    z = np.load(P4 / "pd" / f"{tag}.npz"); pos = {str(k): i for i, k in enumerate(z["keys"])}; F = z["F"][[pos[str(k)] for k in keys]].astype(np.float64); return [F[:, j] for j in range(4)]


def _p4l(tag, names, all_names):
    pos = {n: i for i, n in enumerate(all_names)}; idx = [pos[n] for n in names]
    return np.concatenate([np.load(P4 / "v8" / f"{tag}_pd_{v}.npy", mmap_mode="r")[idx].astype(np.float64) for v in ("masked", "ring")], 1)


def variant_blocks(Btest, pres, vblocks):
    """Reversed-test blocks with the disc-present rows replaced by the variant's blocks (rows in the same order)."""
    out = [np.array(b, np.float64, copy=True) for b in Btest]; pres = np.asarray(pres, bool)
    assert all(len(v) == int(pres.sum()) for v in vblocks), "variant rows misaligned"
    for j in range(len(out)): out[j][pres] = vblocks[j]
    return out


def _shift_rows(base, p_ref, p_var, y, iv, ref_name):
    return [{**r, "reference": ref_name} for r in X.sensitivity_rows(p_ref, p_var, y, iv, **base)]


def p4_score():
    R.gate("p4", R.EST_H["p4"])
    with R.Lock():
        import data as Dt, stages as St, ablate, boot
        VFm = Dt.cpu_leace(); from probe import BlockProbe
        a7 = R.frozen("a7"); a8 = R.frozen("a8")
        if a7 is None or a8 is None: sys.exit("refused: P4 needs the frozen A7 and A8 choices")
        if not (P4 / "extract.done").exists(): sys.exit("refused: P4 renders / features missing (p4_extract)")
        mk = R.Marker(R.marker_key("p4", "pad", "all", "all", {"a7": a7, "a8": a8, "renders": (P4 / "extract.done").read_text()}))   # one-time P4 score
        if mk.begin({"study": "p4"}) == "resume": print("resuming an interrupted P4 score (same frozen inputs)", flush=True)
        need = _pad_test_present(); keys = [Path(n).stem + ".png" for n in need]; rows = []; D, _ = Dt.pad_e5(); saved7 = St.accepted_reference_predictions("pad")
        base0 = {"mark": "*", "dataset": "pad"}
        # ---------------- P4.1 / P4.2 with A1 / A4 / A7 (5-block heads) and T1-T4 (W heads)
        for v in POS:
            S = D[v][0]; B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr = ix["train"]; te = ix["test"]; pres = np.asarray(S["pres_test"], bool); y = S["y_test"]
            assert list(np.asarray(S["test_ids"])[pres]) == need, "P4 rows != disc-present reversed-test rows"
            heads = {}
            c7 = next(c for c in a7["choices"] if c["dataset"] == "pad" and c["position"] == v)
            heads["A7"] = X.A7(c7["A7"]["alpha"], c7["A7"]["C"], True, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], A[tr])
            for arm in ("A1", "A4"):
                if saved7.get(arm) is None: rows.append({**base0, "experiment": "P4.1/P4.2", "arm": arm, "position": v, "status": "unavailable (reference not accepted)"}); continue
                a_, c_ = Dt.locked("pad", arm, v)[0][0]; heads[arm] = ablate.Arm(arm, a_, c_).fit([b[tr] for b in B], yy[tr], A[tr])
            Bt = [b[te] for b in B]; Bc = [b[ix["clean"]] for b in B]
            for arm, h in heads.items():                                               # the head is the frozen one: it reproduces its saved test predictions
                ref = saved7[arm]; ref = ref[(ref.position == v) & (ref.test == "reversed")].set_index("image").loc[np.asarray(S["test_ids"]).astype(str)].p1.to_numpy()
                dev = float(np.abs(h.predict_proba(Bt)[:, 1] - ref).max()); assert dev < 1e-9, ("P4 head != scored head", arm, v, dev)
            for var in ("square", "neutral", "nochange"):
                tag = f"p4_{var}_{v if var != 'nochange' else 'any'}"; Wv = _p4w(tag, keys); Lv = _p4l(tag, need, need); Bv = variant_blocks(Bt, pres, Wv + [Lv])
                for arm, h in heads.items():
                    pv = h.predict_proba(Bv)[:, 1]; pd_ = h.predict_proba(Bt)[:, 1]; pc = h.predict_proba(Bc)[:, 1]; b = {**base0, "experiment": {"square": "P4.1 unseen artifact (square)", "neutral": "P4.2 neutral occluder", "nochange": "P4.2 no-change render"}[var], "arm": arm, "position": v, "variant": var}
                    E = St.Ev([(y, S["groups_test"])], {("v",): [np.c_[1 - pv, pv]], ("d",): [np.c_[1 - pd_, pd_]], ("c",): [np.c_[1 - pc, pc]]})
                    rows.append({**b, "metric": "auroc", "value": E.pt(("v",)), **{k: X.interval(E.d(("v",)))[k] for k in ("lo95", "hi95")}})
                    for o, nm_ in ((("d",), "registered disc"), (("c",), "clean")):
                        rows.append({**b, "metric": f"auroc difference vs {nm_}", "value": E.pt(("v",)) - E.pt(o), **{k: X.interval(E.d(("v",)) - E.d(o))[k] for k in ("lo95", "hi95", "p")}})
                    rows += _shift_rows({**b, "metric": "shift"}, pc, pv, y, pres, "clean")
                    if var == "nochange": rows.append({**b, "metric": "max |p(no-change) - p(clean)| on intervened images", "value": float(np.abs(pv - pc)[pres].max())})
        sets = St.a8_sets("pad"); S8 = sets[0]; C8 = {c["arm"]: c for c in a8["choices"] if c.get("dataset") == "pad"}; ref8 = PRIV / "a8_predictions_pad.csv.gz"
        r8 = pd.read_csv(ref8, dtype={"image": str}) if ref8.exists() else None
        pres8 = S8["test"]["inside"][4]; y8 = S8["test"]["clean"][1]; ids8 = np.asarray(S8["test"]["clean"][3]).astype(str); assert list(ids8[pres8]) == need
        for arm in ("T1", "T2", "T3", "T4"):
            c = C8.get(arm)
            if c is None or c.get("status") != "ok": rows.append({**base0, "experiment": "P4.1/P4.2", "arm": arm, "status": "unavailable (A8 arm stopped or not frozen)"}); continue
            h, tf, _ = St.fit8(arm, S8, c["C"], c["lambda"]); mf = X.material_failure(h)
            if mf: rows.append({**base0, "experiment": "P4.1/P4.2", "arm": arm, "status": f"stopped: {mf}"}); continue
            for v in POS:
                pd_ = h.predict_proba(tf(S8["test"][v][0]))[:, 1]
                if r8 is not None:
                    q = r8[(r8.arm == arm) & (r8.position == v)].set_index("image").loc[ids8].p1.to_numpy(); assert np.abs(q - pd_).max() < 1e-9, ("P4 A8 head != scored head", arm, v)
                pc = h.predict_proba(tf(S8["test"]["clean"][0]))[:, 1]
                for var in ("square", "neutral", "nochange"):
                    Wv = _p4w(f"p4_{var}_{v if var != 'nochange' else 'any'}", keys); pv = h.predict_proba(tf(variant_blocks(S8["test"][v][0], pres8, Wv)))[:, 1]
                    b = {**base0, "experiment": {"square": "P4.1 unseen artifact (square)", "neutral": "P4.2 neutral occluder", "nochange": "P4.2 no-change render"}[var], "arm": arm, "position": v, "variant": var}
                    E = St.Ev([(y8, S8["test"]["clean"][2])], {("v",): [np.c_[1 - pv, pv]], ("d",): [np.c_[1 - pd_, pd_]], ("c",): [np.c_[1 - pc, pc]]})
                    rows.append({**b, "metric": "auroc", "value": E.pt(("v",)), **{k: X.interval(E.d(("v",)))[k] for k in ("lo95", "hi95")}})
                    for o, nm_ in ((("d",), "registered disc"), (("c",), "clean")):
                        rows.append({**b, "metric": f"auroc difference vs {nm_}", "value": E.pt(("v",)) - E.pt(o), **{k: X.interval(E.d(("v",)) - E.d(o))[k] for k in ("lo95", "hi95", "p")}})
                    rows += _shift_rows({**b, "metric": "shift"}, pc, pv, y8, pres8, "clean")
        rows += dermlip_transfer(D, S8)
        rows += label_sensitivity(D, S8, a7, VFm, BlockProbe)
        rows += a7_timing()
        pd.DataFrame(rows).to_csv(RESX / "p4_results.csv", index=False); (P4 / "score.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        mk.finish({"study": "p4", "rows": len(rows)})
        R.status(f"P4 scored (*): {len(rows)} rows in results/extensions/a7_a8_pad/p4_results.csv.")


# ------------------------------------------------------------------ P4.3 DermLIP transfer (PAD E5)
def _dl(set_, keys, root=Path("/workspace/data/final/loc")):
    z = np.load(root / f"feat_DermLIP_PanDerm-B_{set_}.npz"); pos = {str(k): i for i, k in enumerate(z["keys"])}; return np.asarray(z["X"][[pos[str(k)] for k in keys]], np.float64)


def dermlip_transfer(D, S8):
    import data as Dt, stages as St
    VFm = Dt.cpu_leace(); from probe import BlockProbe
    from sklearn.metrics import roc_auc_score
    d = pd.read_csv("/workspace/data/final/loc/table_e5.csv"); st = np.array([Path(n).stem + ".png" for n in d.img_id]); pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int)
    idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; te = idx["test"]; rows = []; base = {"mark": "*", "experiment": "P4.3 DermLIP transfer", "dataset": "pad"}
    Xc = _dl("clean", st); folds = [(y[te], d.patient_id.to_numpy()[te])]
    def env(rows_, v):
        o = Xc[rows_].copy(); pr = pres[rows_]
        if pr.any(): o[pr] = _dl(v, st[rows_][pr])
        return o
    for v in POS:
        Xtr, Xva, Xte = env(idx["train"], v), env(idx["val"], v), env(te, v); Xcl = Xc[te]; A = pres[idx["train"]][:, None].astype(int); preds = {}
        for w, f in (("reversed", f"probe_DermLIP_PanDerm-B_{v}_reversed.csv"), ("clean", f"probe_DermLIP_PanDerm-B_{v}_clean.csv")):
            q = pd.read_csv(Path("/workspace/data/final/loc") / f); q = q.set_index(q.columns[0]).loc[st[te]] if q.columns[0] != "image" else q.set_index("image").loc[st[te]]
            preds[("official probe", w)] = q.p1.to_numpy()
        for name, erase in (("matched whole-image probe", False), ("matched whole-image probe + within-class LEACE", True)):
            f = VFm.leace_map(Xtr, y[idx["train"]], A) if (erase and VFm.eligible(A, y[idx["train"]])) else None; t = (lambda Z: f(Z).astype(np.float64)) if f else (lambda Z: Z)
            sc = {c: roc_auc_score(y[idx["val"]], BlockProbe([1.0], c, maxiter=500, device="cpu").fit([t(Xtr)], y[idx["train"]]).predict_proba([t(Xva)])[:, 1]) for c in St.CS}
            c = min(k for k, s in sc.items() if s == max(sc.values())); m = BlockProbe([1.0], c, maxiter=500, device="cpu").fit([t(Xtr)], y[idx["train"]])
            preds[(name, "reversed")] = m.predict_proba([t(Xte)])[:, 1]; preds[(name, "clean")] = m.predict_proba([t(Xcl)])[:, 1]
            rows.append({**base, "arm": name, "position": v, "metric": "selected C (validation AUROC)", "value": c})
        P = {(k[0], v, k[1]): [np.c_[1 - p, p]] for k, p in preds.items()}; E = St.Ev(folds, P)
        for k in P: rows.append({**base, "arm": k[0], "position": v, "variant": k[2], "metric": "auroc", "value": E.pt(k), **{q: X.interval(E.d(k))[q] for q in ("lo95", "hi95")}})
        for a in ("matched whole-image probe", "matched whole-image probe + within-class LEACE"):
            for w in ("reversed", "clean"):
                rows.append({**base, "arm": f"{a} - official probe", "position": v, "variant": w, "metric": "auroc difference", "value": E.pt((a, v, w)) - E.pt(("official probe", v, w)),
                             **{q: X.interval(E.d((a, v, w)) - E.d(("official probe", v, w)))[q] for q in ("lo95", "hi95", "p")}})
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
        k, st, guard = X.guarded_select(sc, fails)                                     # author's grid-failure rule
        rows.append({**base, "arm": name, "metric": "grid", "value": f"{len(fails)} of {len(sc)} failed; guard {'fired' if guard else 'not fired'}", "status": st, "failed": json.dumps({str(q): r for q, r in fails.items()})})
        if k is None: continue
        h = X.PairHead(k[1], k[0]).fit(Bt, yt, orig, var); rows.append({**base, "arm": name, "metric": "selected (lambda, C)", "value": str(k)})
        if X.material_failure(h): rows.append({**base, "arm": name, "status": f"stopped at scoring: {X.material_failure(h)}"}); continue
        for v in POS:
            p = h.predict_proba([tst[v]])[:, 1]; q = h.predict_proba([Xc[te]])[:, 1]; P[(name, v, "reversed")] = [np.c_[1 - p, p]]; P[(name, v, "clean")] = [np.c_[1 - q, q]]
    E = St.Ev(folds, P)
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
        E = St.Ev(folds, P)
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
    E = St.Ev(folds, P)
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

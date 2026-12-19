"""A73 am. 17 extension stages after development: A8 extractions (PAD, HAM), A8 development, one-time scores (checkpointed), report,
resume, registry.  Called by run.py only (after its queue / budget / lock checks).  Per-image predictions and checkpoints go to
/workspace/data/extensions/a7_a8_pad (private); the repository gets aggregates only.

Studies (run.STUDIES): b2 (PAD six-class), a7 / a8 (PAD E5, BCN E2: P1 / P2), a7_p3 / a8_p3 (corrected HAM, rebuilt CBDebug: P3)."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import run as R, core as X
PRIV = R.PRIV; RESX = R.RESX; ROOT = R.ROOT
POS = ("inside", "outside"); TESTS = ("reversed", "clean")


# ================================================================== A8 extraction: renders + PanDerm-L W features for training originals without a disc
def _extract_spec(ds):
    sys.path.insert(0, str(ROOT / "scripts/replication/p27_padufes")); import evaluate as P27
    from PIL import Image
    if ds == "pad":
        d = pd.read_csv("/workspace/data/final/loc/table_e5.csv", usecols=["img_id", "split", "pres"]); place = pd.read_pickle(P27.W / "place.pkl")   # GPU lane: no labels
        need = d[(d.split == "train") & (~d.pres.astype(bool))].img_id.tolist()
        src = lambda n: P27.load(n)                                                            # = the registered disc renders' source (locprep / v8conf)
        clean = lambda n: np.asarray(Image.open(f"/workspace/data/final/loc/clean/{Path(n).stem}.png").convert("RGB"))
        return dict(tag="padx", need=need, place=place, src=src, clean=clean, render=P27.render)
    if ds == "ham":
        H = Path("/workspace/data/final/hamloc"); d = pd.read_csv(H / "table.csv", usecols=["image", "split", "pres"]); place = pd.read_pickle(H / "place.pkl")   # no labels
        need = d[(d.split == "train") & (~d.pres.astype(bool))].image.tolist()
        src = lambda n: np.asarray(Image.open(H / "clean" / n).convert("RGB"))                 # = hamloc.prep's source for the disc renders
        clean = lambda n: np.asarray(Image.open(H / "clean_png" / f"{Path(n).stem}.png").convert("RGB"))   # am. 16 lossless copy
        return dict(tag="hamx", need=need, place=place, src=src, clean=clean, render=P27.render)
    raise KeyError(ds)


def disc_footprint(shape, xy, d224=27):
    """Boolean footprint of the registered disc (P27.render's ellipse on the 224 grid, scaled to the image)."""
    from PIL import Image, ImageDraw
    # Same floating-point operations, in the same order, as P27.render (sx, sy = Wd / 224, H / 224; x * sx, ...) for all four coordinates.
    # The earlier version computed x * W / 224, which rounds differently when an edge falls on an integer (600 x 450 HAM, x = 57, 84; A8-HAM-extract audit failure 2026-12-19 01:06).
    H, Wd = shape[:2]; x, y = xy; sx, sy = Wd / 224, H / 224; im = Image.new("L", (Wd, H), 0)
    ImageDraw.Draw(im).ellipse([x * sx, y * sy, (x + d224) * sx - 1, (y + d224) * sy - 1], fill=255); return np.asarray(im) > 127


def _extract(ds, stage):
    R.gate(stage, R.EST_H[stage])
    with R.Lock():
        from PIL import Image
        R.gpu_lane_start(); sp = _extract_spec(ds); out = PRIV / sp["tag"]; bad = mism = 0; n_audit = 0
        for v in POS:
            (out / v).mkdir(parents=True, exist_ok=True)
            for n in sp["need"]:
                f = out / v / f"{Path(n).stem}.png"
                if not f.exists():
                    tmp = f.with_name(f.stem + ".tmp.png"); Image.fromarray(sp["render"](sp["src"](n), sp["place"][n][v])).save(tmp); os.replace(tmp, f)
        for n in sp["need"][:300]:                    # audit: the source equals the clean copy, and the render differs from it only inside the disc
            a0 = sp["src"](n); c0 = sp["clean"](n); mism += int(a0.shape != c0.shape or (a0 != c0).any()); n_audit += 1
            for v in POS:
                a1 = np.asarray(Image.open(out / v / f"{Path(n).stem}.png").convert("RGB")); bad += int(((a0 != a1).any(2) & ~disc_footprint(a0.shape, sp["place"][n][v])).sum())
        assert mism == 0, f"{ds}: render source differs from the clean copy for {mism} audited images"
        assert bad == 0, f"{ds}: render audit: {bad} changed pixels outside the disc"
        sys.path.insert(0, str(ROOT / "scripts/replication/final")); import pdfeat
        pdfeat.OUT = PRIV / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True); orig = pdfeat.loaders; keys = [Path(n).stem + ".png" for n in sp["need"]]
        def loaders(name):
            if name.startswith(sp["tag"] + "_"):
                v = name.split("_")[1]; return keys, (lambda k: np.asarray(Image.open(out / v / k).convert("RGB")))
            return orig(name)
        pdfeat.loaders = loaders
        for v in POS: pdfeat.run(f"{sp['tag']}_{v}")
        R.manifest_add({"stage": stage, "images": len(sp["need"]), "files": R.file_hashes([pdfeat.OUT / f"{sp['tag']}_{v}.npz" for v in POS]),
                        "render_audit": {"audited": n_audit, "source_mismatch": mism, "pixels_changed_outside_disc": bad}})
        R.status(f"A8 {ds} extraction: {len(sp['need'])} training originals without a disc x 2 positions rendered (P27.render on the registered source; "
                 f"audit of {n_audit}: source == clean copy, 0 pixels changed outside the disc) and PanDerm-L W features extracted (pdfeat code path, 8-view mean).")


def a8_pad_extract(): _extract("pad", "a8_pad_extract")


def a8_ham_extract(): _extract("ham", "a8_ham_extract")


# ================================================================== A8 data: triplets, T0 rows, validation and test sets (W blocks only)
def _w(set_, keys, root=None):
    z = np.load((root or Path("/workspace/data/final/pd")) / f"{set_}.npz", allow_pickle=True); pos = {str(k): i for i, k in enumerate(z["keys"])}
    F = z["F"][[pos[str(k)] for k in keys]].astype(np.float64); return [F[:, j] for j in range(4)]


def split_from_table(ids, y, groups, pres, split_col, nat, clean, disc_present, disc_ext, name):
    """One split from a table.  clean(rows) / disc_present(rows, v) / disc_ext(rows, v) return the 4 W blocks; the extension render is
    used only for training rows without a disc (asserted)."""
    tr = np.flatnonzero(split_col == "train"); va = np.flatnonzero(split_col == "val"); te = np.flatnonzero(split_col == "test"); trset = set(tr.tolist())
    def disc(rows, v):
        rows = np.asarray(rows); pr = pres[rows]; P = None
        if not all(int(r) in trset for r in rows[~pr]): raise ValueError("extension renders exist only for training originals")
        for m, load in ((pr, disc_present), (~pr, disc_ext)):
            if m.any():
                bl = load(rows[m], v); P = P or [np.zeros((len(rows), b.shape[1])) for b in bl]
                for j, b in enumerate(bl): P[j][m] = b
        return P if P is not None else [np.zeros((0, b.shape[1])) for b in clean(rows[:0])]
    return dict(split=name, tr=tr, va=va, te=te, y=y, ids=ids, groups=groups, nat=nat, clean=clean, disc=disc, pres_tr=pres[tr], pres_va=pres[va], pres_te=pres[te])


def a8_raw_splits(ds):
    if ds == "pad":
        d = pd.read_csv("/workspace/data/final/loc/table_e5.csv"); st = np.array([Path(n).stem + ".png" for n in d.img_id]); pres = d.pres.to_numpy().astype(bool)
        return [split_from_table(d.img_id.to_numpy(), d.mal.to_numpy().astype(int), d.patient_id.to_numpy(), pres, d.split.to_numpy(), np.zeros((len(d), 0), int),
                                 lambda r: _w("padloc_clean", list(st[r])), lambda r, v: _w(f"padloc_{v}", list(st[r])), lambda r, v: _w(f"padx_{v}", list(st[r]), PRIV / "pd"), "E5")]
    if ds == "ham":
        from v13 import e7_meta
        H = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H / "table.csv"); nm = t.image.to_numpy(); st = np.array([Path(n).stem for n in nm]); pres = t.pres.to_numpy().astype(bool)
        cl = e7_meta("HAM").set_index("image").loc[list(nm)].cluster.astype(str).to_numpy()
        return [split_from_table(st, t.mal.to_numpy().astype(int), cl, pres, t.split.to_numpy(), np.zeros((len(t), 0), int),
                                 lambda r: _w("ham", list(nm[r])), lambda r, v: _w(f"hamloc_{v}", list(nm[r])), lambda r, v: _w(f"hamx_{v}", [s + ".png" for s in st[r]], PRIV / "pd"), "T2")]
    if ds == "bcn":
        import common as C
        from wtss.synthetic import presence_vector
        df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); names = df.image.to_numpy(); les = df.lesion_id.to_numpy()
        tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); out = []
        for k in range(5):
            idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, f"rs{k}").items()}
            out.append(dict(split=f"rs{k}", tr=idx["train"], va=idx["val"], te=idx["test"], y=Yb, ids=names, groups=les, nat=Aall,
                            clean=lambda r: _w("bcn", list(names[r])), disc=lambda r, v: _w(f"bcnloc_{v}", list(names[r])),
                            pres_tr=presence_vector(names[idx["train"]], Yb[idx["train"]], 0, "train_corr"), pres_va=presence_vector(names[idx["val"]], Yb[idx["val"]], 0, "train_corr"),
                            pres_te=presence_vector(names[idx["test"]], Yb[idx["test"]], 0, "test_rev")))
        return out
    if ds == "cbd":
        import data as Dt, ablate
        D16 = Dt.p16_data(); PR = ablate._cbd_pres(); out = []
        disc_ids = set(np.load(ablate.CBD / "location/disc_images.npz")["ids"].astype(str))
        for k in range(1, 6):
            ii, y, pp = PR[k]; ids = np.concatenate([np.asarray(ii[s], str) for s in ("train", "val", "test")]); n = {s: len(ii[s]) for s in ii}
            sc = np.array(["train"] * n["train"] + ["val"] * n["val"] + ["test"] * n["test"]); yv = np.concatenate([y[s] for s in ("train", "val", "test")]).astype(int)
            pres = np.concatenate([np.asarray(pp[s], bool) for s in ("train", "val", "test")])
            tr = pd.read_csv(ablate.CBD / f"split{k}_train.csv"); tr = tr.assign(iid=[D16.image_id(x) for x in tr["image"]]).set_index("iid").loc[ii["train"]]
            nat = np.zeros((len(ids), len(D16.ARTS)), int); nat[:n["train"]] = (tr[D16.ARTS].to_numpy() > 0.5).astype(int)
            assert set(map(str, ii["train"])) <= disc_ids, "CBDebug: a training original lacks its registered disc renders"
            out.append(split_from_table(ids, yv, ids, pres, sc, nat, lambda r, ids=ids: _w("cbd224", list(ids[r])), lambda r, v, ids=ids: _w(f"cbdloc_{v}", list(ids[r])),
                                        lambda r, v, ids=ids: _w(f"cbdloc_{v}", list(ids[r])), f"split{k}"))
        return out
    raise KeyError(ds)


def a8_sets(ds, raw=None):
    """List of splits; each: dict(trip=(blocks, y, orig, var, flags), t0=(blocks, y), val={pos: (blocks, y)},
    test={pos|clean: (blocks, y, groups, ids, intervened)})."""
    out = []
    for S in (raw if raw is not None else a8_raw_splits(ds)):
        tr, va, te, y = S["tr"], S["va"], S["te"], S["y"]; c = S["clean"](tr); di, do = S["disc"](tr, "inside"), S["disc"](tr, "outside"); n = len(tr)
        trip = ([np.concatenate([a, b, e]) for a, b, e in zip(c, di, do)], np.tile(y[tr], 3), np.tile(np.arange(n), 3), np.repeat([0, 1, 2], n),
                np.c_[np.repeat([0, 1, 1], n), np.tile(S["nat"][tr], (3, 1))] if S["nat"].shape[1] else np.repeat([0, 1, 1], n)[:, None])
        side = np.array([X.t0_position(i) for i in S["ids"][tr]]); t0 = [a.copy() for a in c]; ptr = np.asarray(S["pres_tr"], bool)
        for j in range(4):
            m_in, m_out = ptr & (side == "inside"), ptr & (side == "outside"); t0[j][m_in] = di[j][m_in]; t0[j][m_out] = do[j][m_out]
        env = lambda rows, pres, v, S=S: X.env_blocks(S["clean"], S["disc"], rows, pres, v)      # disc features only for rows[pres]
        pte = np.asarray(S["pres_te"], bool)
        out.append(dict(split=S["split"], trip=trip, t0=(t0, y[tr]), val={v: (env(va, np.asarray(S["pres_va"], bool), v), y[va]) for v in POS},
                        test={**{v: (env(te, pte, v), y[te], S["groups"][te], S["ids"][te], pte) for v in POS},
                              "clean": (S["clean"](te), y[te], S["groups"][te], S["ids"][te], np.zeros(len(te), bool))},
                        n_orig=n, train_class=np.bincount(y[tr], minlength=2).tolist(), train_pres=int(ptr.sum())))
    return out


ARMS8 = {"T0": (False, False), "T1": (False, False), "T2": (True, False), "T3": (False, True), "T4": (True, True)}
LAMS = (0.01, 0.1, 1.0); CS = (0.3, 1.0, 3.0, 10.0, 30.0)


_PREP = {"S": None, "items": {}}


def _prep(S, key, make):
    """Engineering cache (2026-12-18, bitwise-identical; test_a8_speed.py): values that depend only on the split's training data and the
    flag columns (never on C or lambda) are computed once per split instead of once per grid setting.  One split at a time; the cache holds
    a reference to S, so an id is never reused while cached."""
    if _PREP["S"] is not S: _PREP.update(S=S, items={})
    if key not in _PREP["items"]: _PREP["items"][key] = make()
    return _PREP["items"][key]


def _feat(blocks):
    h = X.PairHead(1.0).fit_stats(blocks); return h.stats, h.features(blocks)


def fit8(arm, S, C, lam, flags=None):
    """One A8 head; flags (optional) replaces the triplet flag matrix (P4 artifact-label sensitivity)."""
    from sklearn.metrics import roc_auc_score
    import hashlib, vf as VFm
    erase, pen = ARMS8[arm]
    if arm == "T0":
        Bt, yt = S["t0"]; h = X.PairHead(C).fit(Bt, yt, np.arange(len(yt)), -np.ones(len(yt), int), prep=_prep(S, ("feat", "t0"), lambda: _feat(Bt)))
        f = None; h.used = []; Vb = {v: S["val"][v][0] for v in POS}
    else:
        Bt, yt, orig, var, A = S["trip"]; A = A if flags is None else flags; f = None; used = VFm.eligible(A, yt) if erase else []
        fk = "trip" if flags is None else hashlib.sha1(np.ascontiguousarray(flags).tobytes() + str(flags.shape).encode()).hexdigest(); key = (fk, tuple(used))
        if used:
            def make():
                cut = np.cumsum([0] + [b.shape[1] for b in Bt]); fm = X.leace_dxd(np.concatenate(Bt, 1), yt, A[:, used])
                g = lambda B: (lambda Z: [Z[:, cut[i]:cut[i + 1]] for i in range(4)])(fm(np.concatenate(B, 1)))
                return g, g(Bt), {v: g(S["val"][v][0]) for v in POS}
            f, Bt, Vb = _prep(S, ("leace",) + key, make)
        else:
            Vb = {v: S["val"][v][0] for v in POS}
        h = X.PairHead(C, lam if pen else 0.0).fit(Bt, yt, orig, var, prep=_prep(S, ("feat",) + key, lambda: _feat(Bt))); h.used = used
    tf = f or (lambda B: B)
    return h, tf, {v: float(roc_auc_score(S["val"][v][1], h.predict_proba(Vb[v])[:, 1])) for v in POS}


def select8(S, arm, fit=fit8):
    """Validation-only selection for one arm and split under the author's grid-failure rule (core.guarded_select).
    Returns (choice dict incl. settings tried / failed / guard, grid diagnostics)."""
    grid = [(l, c) for l in ((0.0,) if not ARMS8[arm][1] else LAMS) for c in CS]; sc, diag, fails = {}, {}, {}
    for l, c in grid:
        h, _, v = fit(arm, S, c, l); mf = X.material_failure(h); sc[(l, c)] = (v["inside"] + v["outside"]) / 2
        diag[f"{l}|{c}"] = {"val": v, **X.fit_message(h), "material_failure": mf, **getattr(h, "components", {})}
        if mf: fails[(l, c)] = mf; print("material failure (never chosen)", S["split"], arm, c, l, mf, flush=True)
    k, status, guard = X.guarded_select(sc, fails)
    rep = {"n_tried": len(grid), "n_failed_candidates": len(fails), "guard_fired": guard,
           "failed": [{"lambda": l, "C": c, "reason": r, "message": diag[f"{l}|{c}"]["message"]} for (l, c), r in fails.items()]}
    if k is None: return {"C": None, "lambda": None, "status": status, **rep}, diag
    return {"C": k[1], "lambda": k[0], "val_mean_auroc": sc[k], "status": "ok", **rep}, diag


def grid_report(study, choices):
    """For every arm and split: settings tried, failed (with C, lambda / alpha and the optimiser message), whether the guard fired.
    Aggregate only (no test data); written at development and included in the report."""
    rows = []
    for c in choices:
        for arm, ch in ([(c["arm"], c)] if "arm" in c else [("A7", c.get("A7_status", {}))]):
            if "n_tried" not in ch: continue
            base = {"mark": "*", "study": study, "dataset": c["dataset"], "split": c.get("split"), "position": c.get("position", "both"), "arm": arm,
                    "n_tried": ch["n_tried"], "n_failed": ch["n_failed_candidates"], "guard_fired": ch["guard_fired"], "status": ch["status"]}
            rows.append({**base, "failed_setting": "", "message": ""})
            for f in ch["failed"]: rows.append({**base, "failed_setting": json.dumps({k: v for k, v in f.items() if k not in ("reason", "message")}), "message": f"{f['reason']} | {f['message']}"})
    df = pd.DataFrame(rows); RESX.mkdir(parents=True, exist_ok=True); df.to_csv(RESX / f"{study}_grid_report.csv", index=False); return df


def a8_dev(study="a8"):
    assert study in ("a8", "a8_p3"), study
    R.gate(study, R.EST_H[study])
    if R.frozen(study): sys.exit(f"refused: choices_{study} already frozen")
    with R.Lock():
        import data as Dt; Dt.cpu_leace(); out = []
        for ds in R.STUDIES[study]:
            need = {"pad": "padx_outside", "ham": "hamx_outside"}.get(ds)
            if need and not (PRIV / f"pd/{need}.npz").exists(): out.append({"dataset": ds, "status": f"deferred: {ds} extension renders / W features missing (run a8_{ds}_extract)"}); continue
            for S in a8_sets(ds):
                for arm in ARMS8:
                    c, diag = select8(S, arm)
                    out.append({"dataset": ds, "split": S["split"], "arm": arm, **c, "grid": diag, "n_originals": S["n_orig"], "train_class": S["train_class"], "train_pres": S["train_pres"]})
                    print("a8", ds, S["split"], arm, c, flush=True)
        RESX.mkdir(parents=True, exist_ok=True)
        json.dump({"study": study, "protocol_sha1": R.proto_hash(), "choices": out}, open(RESX / f"choices_{study}.json", "w"), indent=1, default=str); grid_report(study, out)
        R.status(f"{study} development choices written (validation only; author's grid-failure rule incl. the more-than-half guard; {study}_grid_report.csv). Not yet frozen.")


# ================================================================== one-time scores (frozen choices only; per-unit verified checkpoints)
def score(study):
    R.gate(study, R.EST_H.get(study, 1.0)); ch = R.frozen(study)
    if ch is None: sys.exit(f"refused: choices_{study} not frozen on the remote")
    if ch["protocol_sha1"] != R.proto_hash(): sys.exit("refused: protocol changed after the freeze")
    with R.Lock():
        mk = R.Marker(R.marker_key(study, "all", "all", "all", ch)); st = mk.begin({"study": study})
        if st == "resume": print("resuming an interrupted score: verified per-unit checkpoints are reused, nothing completed is recomputed", flush=True)
        ck = R.Checkpoints(study)
        {"b2": _score_b2, "a7": _score_a7, "a7_p3": _score_a7, "a8": _score_a8, "a8_p3": _score_a8}[study](ch, study, ck)
        mk.finish({"study": study, "units_computed": len(ck.computed), "units_reused": len(ck.reused)})
        R.status(f"{study} scored once (marker {mk.done.name}; {len(ck.computed)} units computed, {len(ck.reused)} reused from verified checkpoints).")
        push_results(f"A73 am. 17: {study} scored (*), aggregate results")


def push_results(msg):
    """Push every aggregate result file now (never PRIV); a failed push is reported, not fatal (the report step pushes again)."""
    files = report_files(); assert not [p for p in files if str(PRIV) in str(p.resolve())]
    r = subprocess.run([str(R.HERE / "push.sh"), msg, *[str(p.relative_to(ROOT)) for p in files], str(R.STATUS.relative_to(ROOT))], cwd=ROOT)
    if r.returncode != 0: print("WARN: results push failed (rc", r.returncode, "); the report step pushes again", flush=True)


def unit_meta(features, split, config):
    """Checkpoint verification record of one scoring unit: protocol, input-feature hash, split hash, frozen-configuration hash."""
    return {"protocol": R.proto_hash(), "features": features, "split": split, "config": X.hash_arrays(json.loads(json.dumps(config, sort_keys=True, default=str)))}


class Ev:
    """Paired evaluation over the test folds of one dataset: point values (equal split means) and the shared FoldBoot draws."""
    def __init__(self, folds, P, FB=None):
        import boot
        self.folds, self.P = folds, dict(P); FB = FB or boot.FoldBoot(folds)
        self.D = {k: FB.dist(p) for k, p in self.P.items()}; self.pts = {k: X.binary_point(folds, p) for k, p in self.P.items()}

    def has(self, k): return k in self.D

    def pt(self, k, m="auroc"): return self.pts[k][m]

    def d(self, k, m="auroc"): return self.D[k][X.BIN_METRICS[m]]

    def alias(self, new, old): self.P[new], self.D[new], self.pts[new] = self.P[old], self.D[old], self.pts[old]


def arm_rows(base, E, info=None):
    """AUROC / BACC / sensitivity / specificity (threshold 0.5) per (arm, position, test), 95 % intervals; clean - reversed degradation."""
    rows = []
    for k in E.P:
        r = {**base, "kind": "arm", "arm": k[0], "position": k[1], "test": k[2], **(info(k) if info else {})}
        for m in X.BIN_METRICS:
            iv = X.interval(E.d(k, m)); r[m] = E.pt(k, m); r[f"{m}_lo95"] = iv["lo95"]; r[f"{m}_hi95"] = iv["hi95"]
        rows.append(r)
    for k in E.P:
        c = (k[0], k[1], "clean")
        if k[2] == "reversed" and E.has(c):
            for m in X.BIN_METRICS:
                rows.append({**base, "kind": "degradation (clean - reversed)", "arm": k[0], "position": k[1], "metric": m, "diff": E.pt(c, m) - E.pt(k, m), **X.interval(E.d(c, m) - E.d(k, m))})
    return rows


def contrast(base, E, a, b, v, w, k=1, primary=False, status=None):
    """Paired a - b at position v, test w: AUROC with its interval (Bonferroni k), plus point differences of BACC / sensitivity / specificity."""
    if status or not (E.has((a, v, w)) and E.has((b, v, w))):
        return {**base, "kind": "contrast", "arm": f"{a} - {b}", "position": v, "test": w, "status": status or "unavailable (missing predictions)"}
    out = {**base, "kind": "contrast", "arm": f"{a} - {b}", "position": v, "test": w, "primary": bool(primary), "diff": E.pt((a, v, w)) - E.pt((b, v, w)),
           **X.interval(E.d((a, v, w)) - E.d((b, v, w)), k)}
    for m in ("bacc", "sensitivity", "specificity"): out[f"diff_{m}"] = E.pt((a, v, w), m) - E.pt((b, v, w), m)
    return out


def interactions(base, E, arms, ref, a0="A0"):
    """(gain over A0 with the disc outside) - (gain over A0 inside), reversed AUROC, per arm; each arm's paired difference from ref's."""
    rows, it = [], {}
    for a in arms:
        if not all(E.has((x, v, "reversed")) for x in (a, a0) for v in POS): continue
        p = lambda v: E.pt((a, v, "reversed")) - E.pt((a0, v, "reversed")); g = lambda v: E.d((a, v, "reversed")) - E.d((a0, v, "reversed"))
        it[a] = (p("outside") - p("inside"), g("outside") - g("inside"))
        rows.append({**base, "kind": "interaction (outside - inside gain over A0)", "arm": a, "diff": it[a][0], **X.interval(it[a][1])})
    for a in it:
        if a != ref and ref in it: rows.append({**base, "kind": f"interaction difference vs {ref}", "arm": f"{a} - {ref}", "diff": it[a][0] - it[ref][0], **X.interval(it[a][1] - it[ref][1])})
    return rows


def worse(base, E, arms):
    return [{**base, "kind": "worse position (reversed)", "arm": a, "auroc": min(E.pt((a, v, "reversed")) for v in POS),
             **X.interval(np.minimum(E.d((a, "inside", "reversed")), E.d((a, "outside", "reversed"))))} for a in arms if all(E.has((a, v, "reversed")) for v in POS)]


# ------------------------------------------------------------------ A7 (P1: PAD / BCN; P3: corrected HAM / rebuilt CBDebug)
A7_CONTRASTS = (("A7", "A1", "inside", True), ("A7", "A4", "outside", True), ("A7", "A1", "outside", False), ("A7", "A4", "inside", False), ("A7", "A0", "inside", False),
                ("A7", "A0", "outside", False), ("A7", "A5", "inside", False), ("A7", "A5", "outside", False), ("A7", "A6", "inside", False), ("A7", "A6", "outside", False),
                ("A7", "A7@A1", "inside", False), ("A7", "A7@A1", "outside", False), ("A7@A1", "A1", "inside", False), ("A7@A1", "A1", "outside", False))


def _score_a7(ch, study, ck):
    import data as Dt, ablate
    VFm = Dt.cpu_leace(); from probe import BlockProbe
    C = {(c["dataset"], c["position"], c["split"]): c for c in ch["choices"]}; rows, saved = [], []; stopped7 = {}
    for ds in R.STUDIES[study]:
        D_, meta = Dt.LOC[ds](); P = {}; folds = None; status = {}; conv = {}; frames = []
        href, hpub = Dt.ham_saved_references() if ds == "ham" else ({}, {})
        for v in POS:
            fl = []
            for s, S in enumerate(D_[v]):
                B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr = ix["train"]; c = C[(ds, v, S["split"])]; ev = {"reversed": ix["test"], "clean": ix["clean"]}
                fh = X.hash_arrays(B, A, yy); sh = X.hash_arrays(S["split_ids"], S["y_test"], S["groups_test"], S["pres_test"]); here = {}
                def unit(name, cfg, make):
                    def fn():
                        m = make(); inner = getattr(m, "m", m)
                        return ({w: m.predict_proba([b[r] for b in B])[:, 1] for w, r in ev.items()},
                                {"converged": bool(getattr(inner, "converged", True)), "n_iter": int(getattr(inner, "n_iter", -1)), "message": str(getattr(inner, "message", "")),
                                 "material_failure": X.material_failure(m) if hasattr(inner, "converged") else None})
                    arr, info = ck.run((ds, S["split"], v, name), unit_meta(fh, sh, cfg), fn); conv[(name, v, S["split"])] = info; here[name] = {w: arr[w] for w in TESTS}
                for name in ("A7", "A7@A1"):
                    cfg = c[name]
                    if cfg is None: stopped7[(ds, v)] = f"{S['split']}: {c['A7_status']['status']} (development)"; continue
                    unit(name, {"arm": name, **cfg}, lambda cfg=cfg: X.A7(cfg["alpha"], cfg["C"], True, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], A[tr]))
                    if name == "A7" and conv[(name, v, S["split"])].get("material_failure"):          # the chosen setting must pass again at scoring
                        stopped7[(ds, v)] = f"{S['split']}: stopped at scoring: {conv[(name, v, S['split'])]['material_failure']}"
                if ds == "ham":                                      # saved am. 16 predictions (A1 / A3 / A4 / A6); A2 / A5 not refitted (am. 16 restriction)
                    for arm in ("A1", "A3", "A4", "A6"):
                        here[arm] = {}
                        for w in TESTS:
                            g = href[(arm, v, w)].set_index("image").loc[S["test_ids"]]; assert (g.y.to_numpy() == S["y_test"]).all(); here[arm][w] = g.p1.to_numpy()
                else:
                    for arm in ablate.ARMS:                          # declared locked-setting control refits (CPU float64; accepted if |dAUROC| <= 0.005)
                        (a_, c_) = Dt.locked(ds, arm, v)[0][s]
                        unit(arm, {"arm": arm, "alpha": a_, "C": c_}, lambda arm=arm, a_=a_, c_=c_: ablate.Arm(arm, a_, c_).fit([b[tr] for b in B], yy[tr], A[tr]))
                here["A0"] = {w: np.asarray(S["A0"][w], float) for w in TESTS}
                for arm, pw in here.items():
                    for w in TESTS:
                        P.setdefault((arm, v, w), []).append(np.c_[1 - pw[w], pw[w]])
                        frames.append(pd.DataFrame({"dataset": ds, "split": S["split"], "image": np.asarray(S["test_ids"]).astype(str), "group": np.asarray(S["groups_test"]).astype(str),
                                                    "label": S["y_test"], "position": v, "intervened": (S["pres_test"] if w == "reversed" else np.zeros(len(S["y_test"]), bool)).astype(int),
                                                    "arm": arm, "test": w, "p1": pw[w]}))
                fl.append((S["y_test"], S["groups_test"]))
            if folds is None: folds = fl
            else: assert all((a[0] == b[0]).all() and (np.asarray(a[1]) == np.asarray(b[1])).all() for a, b in zip(folds, fl)), "test folds differ between positions"
        st7 = {v: stopped7[(ds, v)] for v in POS if (ds, v) in stopped7}                 # A7 stopped at a position (dev guard / no usable setting / scoring re-check)
        P = {k: p for k, p in P.items() if not (k[0] == "A7" and k[1] in st7)}; frames = [f for f in frames if not (f.arm.iloc[0] == "A7" and f.position.iloc[0] in st7)]
        X.check_aligned_by_split(pd.concat(frames)); saved += frames                     # within each split: every arm / position / test lists the same images
        E = Ev(folds, P)
        if ds == "ham":
            for arm in ("A1", "A3", "A4", "A6"):
                d_ = max(abs(E.pt((arm, v, w)) - hpub[(arm, v, w)]) for v in POS for w in TESTS); assert d_ < 1e-9, ("HAM saved predictions != am. 16 rows", arm, d_)
                status[arm] = ("accepted (saved am. 16 predictions)", {(v, w): {"published": hpub[(arm, v, w)], "refit": hpub[(arm, v, w)], "delta": 0.0} for v in POS for w in TESTS})
            for arm in ("A2", "A5"): status[arm] = ("unavailable (not refitted; am. 16 restriction)", {})
        else:
            ref = pd.read_csv(ROOT / f"results/final/ablation_rows/{ds}.csv")
            for arm in ablate.ARMS:
                pub = {(v, w): float(ref[(ref.kind == "arm") & (ref.arm == arm) & (ref.position == v) & (ref.test == w)].value.iloc[0]) for v in POS for w in TESTS}
                ok, rr = X.ref_accept(pub, {k: E.pt((arm,) + k) for k in pub})
                status[arm] = ("accepted" if ok else "unavailable (|delta AUROC| > 0.005 vs published)", {(r["position"], r["test"]): r for r in rr})
        avail = lambda a, v=None: ((a == "A7" and not (st7 if v is None else v in st7)) or a in ("A0", "A7@A1") or status.get(a, ("",))[0].startswith("accepted"))
        why = lambda a, v: f"stopped: {st7[v]}" if (a == "A7" and v in st7) else status.get(a, ("missing predictions",))[0]
        base = {"mark": "*", "study": study, "dataset": ds}
        for v_, t_ in st7.items(): rows.append({**base, "kind": "arm status", "arm": "A7", "position": v_, "status": f"stopped: {t_}"})
        def info(k):
            st = status.get(k[0]); r = st[1].get((k[1], k[2]), {}) if st else {}
            cv = [conv[(k[0], k[1], S_["split"])]["converged"] for S_ in D_[k[1]] if (k[0], k[1], S_["split"]) in conv]
            return {"published": r.get("published"), "delta_vs_published": r.get("delta"), "reference_status": st[0] if st else "new arm / saved predictions",
                    "fits_converged": "" if not cv else f"{sum(cv)}/{len(cv)}"}
        rows += arm_rows(base, E, info)
        prim_ok = study == "a7" and ds in ("pad", "bcn")
        for a, b, v, prim in A7_CONTRASTS:
            for w in TESTS:
                if not (avail(a, v) and avail(b, v)): rows.append(contrast(base, E, a, b, v, w, status=f"unavailable ({why(a, v) if not avail(a, v) else why(b, v)})")); continue
                pr = prim and prim_ok and w == "reversed"; rows.append(contrast(base, E, a, b, v, w, 4 if pr else 1, pr))
        rows += worse(base, E, [a for a in ("A7", "A7@A1", "A1", "A4", "A6") if avail(a)])
        rows += interactions(base, E, [a for a in ("A7", "A7@A1", "A1", "A4", "A5", "A6") if avail(a)], ref="A1")
        for a in [a for a in ("A7", "A1", "A4") if avail(a)]:            # paired clean -> position decision flips / probability shifts
            for v in POS:
                pc = np.concatenate([p[:, 1] for p in P[(a, v, "clean")]]); pv = np.concatenate([p[:, 1] for p in P[(a, v, "reversed")]])
                rows += X.sensitivity_rows(pc, pv, np.concatenate([f[0] for f in folds]), np.concatenate([S_["pres_test"] for S_ in D_[v]]), **base, kind="clean -> position change", arm=a, test=v)
    PRIV.mkdir(parents=True, exist_ok=True); pd.concat(saved).to_csv(PRIV / f"{study}_predictions.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(RESX / f"{study}_results.csv", index=False); print(pd.DataFrame(rows).round(4).head(60).to_string(), flush=True)


def accepted_reference_predictions(ds):
    """The only route by which A8 or P4 comparisons may use A1 / A4 / A5 / A6: the A7 stage's saved per-image predictions, and only where
    its results mark the reference accepted (same-device refit, every |dAUROC| <= 0.005; HAM: the saved am. 16 predictions).  A0 and A7
    come from the same file.  Others -> None ('unavailable')."""
    study = "a7" if ds in ("pad", "bcn") else "a7_p3"; f = RESX / f"{study}_results.csv"; p = PRIV / f"{study}_predictions.csv.gz"
    if not (f.exists() and p.exists()): return {}
    r = pd.read_csv(f); r = r[(r.dataset == ds) & (r.kind == "arm")]; P = pd.read_csv(p, dtype={"image": str, "group": str, "split": str}); P = P[P.dataset == ds]; out = {}
    for arm in ("A0", "A1", "A4", "A5", "A6", "A7"):
        st = set(r[r.arm == arm].reference_status.astype(str))
        ok = arm in ("A0", "A7") or (len(st) == 1 and next(iter(st)).startswith("accepted"))
        out[arm] = P[P.arm == arm] if ok and (P.arm == arm).any() else None
    return out


# ------------------------------------------------------------------ A8
def _score_a8(ch, study, ck):
    import data as Dt
    Dt.cpu_leace(); C = {(c["dataset"], c["split"], c["arm"]): c for c in ch["choices"] if "arm" in c}; rows = []; repro = []
    for ds in R.STUDIES[study]:
        base = {"mark": "*", "study": study, "dataset": ds}
        if not any(k[0] == ds for k in C): rows.append({**base, "status": "deferred (no frozen choices)"}); continue
        P, folds, IV, frames, stopped = {}, [], {}, [], {}
        sets = a8_sets(ds)
        for S in sets:
            fh = X.hash_arrays(S["trip"], S["t0"], {v: S["val"][v] for v in POS}, {k: S["test"][k][0] for k in S["test"]})
            sh = X.hash_arrays([S["test"][k][1:] for k in ("inside", "outside", "clean")], S["n_orig"], S["train_class"], S["train_pres"])
            for arm in ARMS8:
                c = C[(ds, S["split"], arm)]
                if c.get("status", "ok") != "ok": stopped[arm] = f"{S['split']}: {c['status']}"; continue
                def fn(arm=arm, c=c):
                    h, tf, vv = fit8(arm, S, c["C"], c["lambda"]); mf = X.material_failure(h)
                    info = {"converged": h.converged, "n_iter": h.n_iter, "message": h.message, "material_failure": mf, **h.components,
                            "val_auroc": vv, "val_mean_auroc_scoring": (vv["inside"] + vv["outside"]) / 2}   # same fit as the test scores: no extra fit, no extra test use
                    if mf: return {}, info
                    return {v: h.predict_proba(tf(S["test"][v][0]))[:, 1] for v in ("inside", "outside", "clean")}, info
                arr, info = ck.run((ds, S["split"], "all", arm), unit_meta(fh, sh, {"arm": arm, "C": c["C"], "lambda": c["lambda"]}), fn)
                repro.append(val_repro_row(ds, S["split"], arm, c, info))
                if info.get("material_failure"): stopped[arm] = f"{S['split']}: stopped at scoring: {info['material_failure']}"; continue
                for v in POS: P.setdefault((arm, v, "reversed"), []).append(np.c_[1 - arr[v], arr[v]]); P.setdefault((arm, v, "clean"), []).append(np.c_[1 - arr["clean"], arr["clean"]])
                for v in ("inside", "outside", "clean"):
                    _, yv, gv, iv, ivm = S["test"][v]
                    frames.append(pd.DataFrame({"dataset": ds, "split": S["split"], "image": np.asarray(iv).astype(str), "group": np.asarray(gv).astype(str), "label": yv, "arm": arm,
                                                "position": v, "test": "reversed" if v != "clean" else "clean", "intervened": ivm.astype(int), "p1": arr[v]}))
            folds.append((S["test"]["clean"][1], S["test"]["clean"][2])); IV[S["split"]] = {v: S["test"][v][4] for v in POS}
            for v in POS: assert (S["test"][v][1] == S["test"]["clean"][1]).all() and (np.asarray(S["test"][v][3]) == np.asarray(S["test"]["clean"][3])).all()
        P = {k: p for k, p in P.items() if k[0] not in stopped}                         # an arm stopped in any split is stopped for the dataset
        frames = [f for f in frames if f.arm.iloc[0] not in stopped]
        X.check_aligned_by_split(pd.concat(frames))                                     # within each split, across every arm, position and test
        PRIV.mkdir(parents=True, exist_ok=True); pd.concat(frames).to_csv(PRIV / f"{study}_predictions_{ds}.csv.gz", index=False)
        for arm, df in accepted_reference_predictions(ds).items():                     # A0 / A1 / A4 / A5 / A7 aligned to the A8 folds by (split, image)
            if df is None: continue
            for v in POS:
                for w in TESTS:
                    L = []
                    for S, f in zip(sets, folds):
                        g = df[(df.split == S["split"]) & (df.position == v) & (df.test == w)].set_index("image").loc[np.asarray(S["test"]["clean"][3]).astype(str)]
                        assert (g.label.to_numpy() == f[0]).all(), ("reference labels differ", arm, v, w); L.append(np.c_[1 - g.p1.to_numpy(), g.p1.to_numpy()])
                    P[(f"ref:{arm}", v, w)] = L
        E = Ev(folds, P); live = [a for a in ARMS8 if a not in stopped]
        rows += arm_rows(base, E, lambda k: {"note": "reference (A7 stage predictions)" if k[0].startswith("ref:") else "one frozen head scores both positions and the clean test"})
        prim_ok = study == "a8" and ds in ("pad", "bcn")
        for a, b, prim in (("T3", "T1", True), ("T4", "T2", True), ("T4", "T3", False), ("T2", "T1", False), ("T1", "T0", False)):
            if a in stopped or b in stopped:
                rows.append({**base, "kind": "worse-position contrast", "arm": f"{a} - {b}", "status": f"unavailable ({stopped.get(a) or stopped.get(b)})"}); continue
            pr = prim and prim_ok
            rows.append({**base, "kind": "worse-position contrast", "arm": f"{a} - {b}", "primary": pr,
                         "diff": min(E.pt((a, v, "reversed")) for v in POS) - min(E.pt((b, v, "reversed")) for v in POS),
                         **X.worse_position_contrast(E.d((a, "inside", "reversed")), E.d((a, "outside", "reversed")), E.d((b, "inside", "reversed")), E.d((b, "outside", "reversed")), 4 if pr else 1)})
            for v in POS:
                for w in TESTS: rows.append(contrast(base, E, a, b, v, w))
        for a in live:                                                                 # A8 vs A0 / A1 / A4 / A5 / A7 (descriptive)
            for r_ in ("A0", "A1", "A4", "A5", "A7"):
                for v in POS:
                    for w in TESTS:
                        rows.append(contrast(base, E, a, f"ref:{r_}", v, w, status=None if E.has((f"ref:{r_}", v, w)) else "unavailable (reference not accepted or not saved)"))
        if all(E.has(("ref:A0", v, "reversed")) for v in POS): rows += interactions(base, E, live + [f"ref:{a}" for a in ("A1", "A4", "A7") if E.has((f"ref:{a}", "inside", "reversed"))], ref="T1", a0="ref:A0")
        rows += worse(base, E, live)
        for arm in live:                                                               # sensitivity: intervened images (primary) + full population
            for v in POS:
                pc = np.concatenate([p[:, 1] for p in P[(arm, v, "clean")]]); pv = np.concatenate([p[:, 1] for p in P[(arm, v, "reversed")]])
                rows += X.sensitivity_rows(pc, pv, np.concatenate([f[0] for f in folds]), np.concatenate([IV[S["split"]][v] for S in sets]), **base, kind="sensitivity", arm=arm, test=v)
        for a, st in stopped.items(): rows.append({**base, "kind": "arm status", "arm": a, "status": st})
        for a in ARMS8:                                                                # dev-time grid outcome per arm (details: <study>_grid_report.csv)
            cs = [C[(ds, S["split"], a)] for S in sets]
            rows.append({**base, "kind": "arm status", "arm": a, "n_failed_dev_settings": sum(int(c.get("n_failed_candidates", 0)) for c in cs),
                         "n_dev_settings": sum(int(c.get("n_tried", 0)) for c in cs), "guard_fired_splits": sum(bool(c.get("guard_fired")) for c in cs), "status": stopped.get(a, "ok")})
    pd.DataFrame(rows).to_csv(RESX / f"{study}_results.csv", index=False)
    write_val_repro(study, repro)


def val_repro_row(ds, split, arm, c, info):
    """Frozen development validation AUROC (choices file) vs the same quantity recomputed from the scoring fit of that setting."""
    fz, sc = c.get("val_mean_auroc"), info.get("val_mean_auroc_scoring")
    ok = fz is not None and sc is not None
    return {"mark": "*", "dataset": ds, "split": split, "arm": arm, "C": c.get("C"), "lambda": c.get("lambda"), "val_mean_auroc_frozen": fz, "val_mean_auroc_scoring": sc,
            "val_inside_scoring": (info.get("val_auroc") or {}).get("inside"), "val_outside_scoring": (info.get("val_auroc") or {}).get("outside"),
            "abs_diff": abs(fz - sc) if ok else None, "exact": bool(ok and fz == sc), "material_failure": info.get("material_failure")}


def write_val_repro(study, repro):
    """Report-only check (STATUS 2026-12-18 author request): a mismatch is reported, it is not a stop rule and changes no score."""
    if not repro: return
    D = pd.DataFrame(repro); D.to_csv(RESX / f"{study}_val_reproduction.csv", index=False)
    n, ex = len(D), int(D.exact.sum()); mx = D.abs_diff.max()
    R.status(f"{study} scoring reproduces the frozen development validation AUROC (mean of inside / outside) for {ex} / {n} selected settings exactly"
             f" (max |diff| {mx:.3g}); per setting: results/extensions/a7_a8_pad/{study}_val_reproduction.csv. Report-only; no score changed.")


# ------------------------------------------------------------------ PAD B0-B3
def _score_b2(ch, study, ck):
    import data as Dt, padgroup as PG, d7
    P = Dt.pad_sixclass(ck); y, g, fo = P["y"], P["g"], P["fo"]; K = 6; CL = P["classes"]; dec = {}; scores = {}; probs = {}
    C = {(c["fold"], c["method"]): c for c in ch["choices"]}
    for F in P["folds"]:
        for m, Pt in F["test"].items():
            c = C[(F["k"], m)]; probs.setdefault(m, np.zeros((len(y), K)))[F["te"]] = Pt
            for rule, b in (("B0", np.zeros(K)), ("B1", X.center(-c["B1"]["tau"] * np.log(F["prior"]))), ("B2", np.array(c["B2"]["b"])), ("B3", np.array(c["B3"]["b"]))):
                key = (m, rule); dec.setdefault(key, np.full(len(y), -1)); scores.setdefault(key, np.zeros((len(y), K)))
                if rule == "B1": dec[key][F["te"]] = d7.la_decide(Pt, F["prior"], c["B1"]["tau"]); s = d7.la_scores(Pt, F["prior"], c["B1"]["tau"])
                else:
                    dec[key][F["te"]] = X.decide(Pt, b); s = np.exp(np.log(np.maximum(Pt, 1e-12)) + b); s /= s.sum(1, keepdims=True)
                scores[key][F["te"]] = s
    assert all((v >= 0).all() for v in dec.values())
    la = pd.read_csv(ROOT / "results/final/padgroup_la_star.csv"); r1 = la[(la.method == "vF-img-PD-LA") & la.subset.str.startswith("all")].iloc[0]
    assert abs(d7.acc_bacc(y, dec[("vF-img-PD", "B1")], K)[1] - r1.bacc) < 1e-9, "B1 parity with the am. 15 * row"
    PRIV.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image": P["d"].image, "patient": g, "fold": fo, "label": y, **{f"{m}|{r}": v for (m, r), v in dec.items()},
                  **{f"{m}|p{j}": probs[m][:, j] for m in probs for j in range(K)}}).to_csv(PRIV / "b2_decisions.csv.gz", index=False)
    rows, prows = b2_tables(y, g, fo, P["dup"], CL, dec, probs)
    pd.DataFrame(rows).to_csv(RESX / "b2_results.csv", index=False); pd.DataFrame(prows).to_csv(RESX / "b2_probability_metrics.csv", index=False)
    fam = [("vF-img-PD", "B2", "vF-img-PD", "B0"), ("vF-img-PD", "B2", "vF-img-PD", "B1")] + [("vF-img-PD", "B2", m, "B2") for m in ("PanDerm-L probe", "DermLIP_ViT-B-16 probe", "DermLIP_PanDerm-B probe")]
    out = []
    for sname, keep in (("all 2,298", np.ones(len(y), bool)), ("without the 32 byte-identical images", ~P["dup"])):
        D = {k: PG._pooled_boot(y, scores[k], g, fo, keep) for k in {x for f in fam for x in ((f[0], f[1]), (f[2], f[3]))}}
        for a1, r1_, a2, r2 in fam:
            for met in ("accuracy", "bacc"):
                da = D[(a1, r1_)]["err" if met == "accuracy" else "bacc"]; db = D[(a2, r2)]["err" if met == "accuracy" else "bacc"]
                d = (db - da) if met == "accuracy" else (da - db); d = d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d)
                pa = d7.acc_bacc(y[keep], dec[(a1, r1_)][keep], K); pb = d7.acc_bacc(y[keep], dec[(a2, r2)][keep], K); j = 0 if met == "accuracy" else 1
                out.append({"mark": "*", "family": "PAD B2 (k = 10)" if sname.startswith("all") else "PAD B2 (k = 10), duplicate-excluded sensitivity (no retuning)",
                            "subset": sname, "a": f"{a1} {r1_}", "b": f"{a2} {r2}", "metric": met, "val_a": pa[j], "val_b": pb[j], "diff": pa[j] - pb[j], **X.interval(d, 10)})
    pd.DataFrame(out).to_csv(RESX / "b2_contrasts.csv", index=False); print(pd.DataFrame(out)[["subset", "a", "b", "metric", "diff", "lo", "hi"]].round(4).to_string(), flush=True)


def b2_tables(y, g, fo, dup, CL, dec, probs):
    """Decision metrics per (subset, fold | pooled, method, rule) and original-probability metrics per (subset, fold | pooled, method)."""
    rows, prows = [], []
    for sname, keep in (("all 2,298", np.ones(len(y), bool)), ("without the 32 byte-identical images", ~np.asarray(dup, bool))):
        for fold in ["pooled"] + sorted(set(int(f) for f in fo)):
            sel = keep & ((np.asarray(fo) == fold) if fold != "pooled" else True)
            for (m, r), v in dec.items(): rows.append({"mark": "*", "subset": sname, "fold": fold, "method": m, "rule": r, **X.mc_metrics(y[sel], v[sel], CL, g[sel], dec[(m, "B0")][sel])})
            for m, Pm in probs.items(): prows.append({"mark": "*", "subset": sname, "fold": fold, "method": m, "rule": "original probabilities (B0-B3)", **X.prob_metrics(y[sel], Pm[sel], CL)})
    return rows, prows


# ================================================================== report (tables + plots from saved results only)
def _md(df, cols, fmt=4):
    cols = [c for c in cols if c in df.columns]; d = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(d[c]): d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{fmt}f}")
    return "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join("" if (isinstance(x, float) and np.isnan(x)) else str(x) for x in r) + " |" for r in d.itertuples(index=False))


def build_report(resx=None):
    """REPORT.md + plots from the aggregate result CSVs only (no data access).  Every row is marked '*'."""
    resx = Path(resx or RESX); figs = []
    parts = ["# A73 am. 17 extension results (*)\n", "Rows marked * are A73 am. 17 extension rows (no confirmatory win, fresh-test or clinical claim). HAM rows use only "
             "the am. 16 corrected inputs. Generated by `run.py report` from the aggregate CSVs in this folder.\n"]
    for study in ("a7", "a7_p3", "a8", "a8_p3"):
        f = resx / f"{study}_results.csv"
        if not f.exists(): parts.append(f"\n## {study}\n\nnot scored yet\n"); continue
        r = pd.read_csv(f); parts.append(f"\n## {study}\n"); a = r[r.kind == "arm"] if "kind" in r else r.iloc[:0]
        if len(a): parts.append("\n### Arms\n\n" + _md(a, ["mark", "dataset", "arm", "position", "test", "auroc", "auroc_lo95", "auroc_hi95", "bacc", "sensitivity", "specificity",
                                                         "published", "delta_vs_published", "reference_status", "fits_converged"]))
        for kind in ("contrast", "worse-position contrast", "worse position (reversed)", "interaction (outside - inside gain over A0)", "degradation (clean - reversed)", "arm status"):
            c = r[r.kind == kind] if "kind" in r else r.iloc[:0]
            if len(c): parts.append(f"\n### {kind}\n\n" + _md(c, ["mark", "dataset", "arm", "position", "test", "metric", "primary", "diff", "lo", "hi", "lo95", "hi95", "p", "auroc", "status"]))
        c = r[r.kind.astype(str).str.startswith("interaction difference")] if "kind" in r else r.iloc[:0]
        if len(c): parts.append("\n### interaction differences\n\n" + _md(c, ["mark", "dataset", "kind", "arm", "diff", "lo95", "hi95", "p"]))
        s = r[r.kind.isin(["sensitivity", "clean -> position change"])] if "kind" in r else r.iloc[:0]
        if len(s): parts.append("\n### clean -> position change (intervened images, then full population)\n\n" + _md(s, ["mark", "dataset", "arm", "test", "population", "class", "n", "n_intervened",
                                                                                                                         "n_class_total", "mean_abs_dp", "flip_rate", "margin_shift"]))
        if len(a):
            try:
                import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
                for ds, gq in a[a.test == "reversed"].groupby("dataset"):
                    fig, ax = plt.subplots(figsize=(7, 3.2)); arms = list(dict.fromkeys(gq.arm)); xs = np.arange(len(arms))
                    for j, v in enumerate(POS):
                        h = gq[gq.position == v].set_index("arm").reindex(arms)
                        ax.errorbar(xs + (j - 0.5) * 0.25, h.auroc, yerr=[h.auroc - h.auroc_lo95, h.auroc_hi95 - h.auroc], fmt="o", capsize=2, label=f"disc {v}")
                    ax.set_xticks(xs, arms, rotation=30); ax.set_ylabel("reversed AUROC (*)"); ax.set_title(f"{study} {ds} (*)"); ax.legend(frameon=False, fontsize=8); fig.tight_layout()
                    p = resx / "plots" / f"{study}_{ds}.png"; p.parent.mkdir(exist_ok=True); fig.savefig(p, dpi=120); plt.close(fig); figs.append(p); parts.append(f"\n![{study} {ds}](plots/{p.name})\n")
            except ImportError: parts.append("\n(matplotlib unavailable: no plots)\n")
    for name, cols in (("b2_results.csv", ["mark", "subset", "fold", "method", "rule", "accuracy", "bacc", "weighted_f1", "macro_f1", "recall_SCC", "recall_MEL", "scc_to_bcc_ack", "fixes_vs_B0", "breaks_vs_B0", "absent_predicted"]),
                       ("b2_contrasts.csv", ["mark", "family", "subset", "a", "b", "metric", "diff", "lo", "hi", "p"]),
                       ("b2_probability_metrics.csv", ["mark", "subset", "fold", "method", "auroc_ovr_macro", "ap_ovr_macro", "log_loss", "brier", "ece_top_label"]),
                       *[(f, ["mark", "experiment", "dataset", "arm", "position", "variant", "metric", "value", "lo95", "hi95", "p", "status"])
                         for f in ("p4_results.csv", "p4_results_bcn.csv", "p4_dermlip_masked.csv")]):
        f = resx / name
        if f.exists():
            d = pd.read_csv(f)
            if "fold" in d: d = d[d.fold.astype(str) == "pooled"]
            parts.append(f"\n## {name} (pooled rows; per-fold rows in the CSV)\n\n" + _md(d, cols))
    try:                                                                               # agent prompt §10 item 4 figures (aggregate CSVs only)
        import figures as Fg
        fx = Fg.build_all(resx); figs += fx
        parts.append("\n## Figures (agent prompt §10; aggregate results only, every panel *)\n\n" + "\n".join(f"![{q.stem}](plots/{q.name})" for q in fx) + "\n")
    except ImportError: parts.append("\n(matplotlib unavailable: no §10 figures)\n")
    if (resx / "REGISTRY.md").exists(): parts.append("\n## Registry\n\nEvery registered experiment, its status, dependency, cost and resume command: [REGISTRY.md](REGISTRY.md).\n")
    (resx / "REPORT.md").write_text("\n".join(parts) + "\n"); return resx / "REPORT.md", figs


def report():
    R.gate("report", R.EST_H["report"])
    with R.Lock():
        registry(write=True); f, figs = build_report()
        R.status(f"report: {f.relative_to(ROOT)} and {len(figs)} plot(s) rebuilt from the aggregate results.")
        files = report_files(); assert not [p for p in files if str(PRIV) in str(p.resolve())], "private file in the report push"
        r = subprocess.run([str(R.HERE / "push.sh"), "A73 am. 17: extension report and aggregate results (*)", *[str(p.relative_to(ROOT)) for p in files], str(R.STATUS.relative_to(ROOT))], cwd=ROOT)
        assert r.returncode == 0, "report push failed"


def report_files(resx=None):
    """Every aggregate file of the extension results folder (csv / json / md / png): result tables, grid reports, render audits, timing,
    choices, REPORT.md, REGISTRY.md / registry.json, plots.  Per-image predictions, checkpoints and features live under PRIV and are never pushed."""
    resx = Path(resx or RESX)
    return sorted(p for p in resx.rglob("*") if p.is_file() and p.suffix in (".csv", ".json", ".md", ".png") and p.stat().st_size < 5_000_000)


# ================================================================== registry and safe resume
def _score_state(study):
    ch = R.frozen(study)
    return None if ch is None else R.Marker(R.marker_key(study, "all", "all", "all", ch)).state()


def plan():
    """Every registered experiment in budget order: (id, description, run.py argv, done(), dependency, est. hours)."""
    ex = lambda p: (PRIV / p).exists(); ch = lambda s: (RESX / f"choices_{s}.json").exists(); fr = lambda s: R.frozen(s) is not None; sc = lambda s: _score_state(s) == "done"
    E = R.EST_H; import p4
    steps = [("B2-dev", "PAD B2 / B3 development (validation only)", ["b2_dev"], lambda: ch("b2"), "original queue finished", E["b2"] / 2),
             ("A7-dev", "A7 PAD E5 / BCN E2 development", ["a7_dev", "a7"], lambda: ch("a7"), "original queue finished", E["a7"] / 2),
             ("B2-freeze", "freeze B2 choices (commit + push)", ["freeze", "b2"], lambda: fr("b2"), "B2-dev", 0.02),
             ("A7-freeze", "freeze A7 choices (commit + push)", ["freeze", "a7"], lambda: fr("a7"), "A7-dev", 0.02),
             ("A7-score", "A7 PAD E5 / BCN E2 one-time score (P1; primary family k = 4)", ["score", "a7"], lambda: sc("a7"), "A7-freeze", E["a7"] / 2),
             ("B2-score", "PAD B2 one-time score (P1; primary family k = 10)", ["score", "b2"], lambda: sc("b2"), "B2-freeze", E["b2"] / 2),
             ("A8-PAD-extract", "PAD E5 renders + W features for 772 training originals without a disc (GPU)", ["a8_pad_extract"], lambda: ex("pd/padx_outside.npz"),
              "original queue and exclusive timing finished", E["a8_pad_extract"]),
             ("A8-dev", "A8 PAD E5 / BCN E2 development", ["a8_dev", "a8"], lambda: ch("a8"), "A8-PAD-extract", E["a8"] / 2),
             ("A8-freeze", "freeze A8 choices (commit + push)", ["freeze", "a8"], lambda: fr("a8"), "A8-dev", 0.02),
             ("A8-score", "A8 PAD E5 / BCN E2 one-time score (P2; primary family k = 4)", ["score", "a8"], lambda: sc("a8"), "A8-freeze; A7-score (references)", E["a8"] / 2),
             ("P4-timing", "A7 timing (masked-only vs masked + ring lesion features), alone with both lanes idle", ["p4_timing"], lambda: (p4.P4 / "timing.done").exists(),
              "A8-score; both lanes idle", 0.15),
             ("A7-P3-dev", "A7 corrected HAM / rebuilt CBDebug development", ["a7_dev", "a7_p3"], lambda: ch("a7_p3"), "P1 / P2 secured", E["a7_p3"] / 2),
             ("A7-P3-freeze", "freeze A7 P3 choices", ["freeze", "a7_p3"], lambda: fr("a7_p3"), "A7-P3-dev", 0.02),
             ("A7-P3-score", "A7 HAM / CBDebug one-time score (descriptive)", ["score", "a7_p3"], lambda: sc("a7_p3"), "A7-P3-freeze", E["a7_p3"] / 2),
             ("A8-HAM-extract", "HAM renders + W features for 5,803 training originals without a disc (GPU)", ["a8_ham_extract"], lambda: ex("pd/hamx_outside.npz"), "P1 / P2 secured", E["a8_ham_extract"]),
             ("A8-P3-dev", "A8 HAM / CBDebug development", ["a8_dev", "a8_p3"], lambda: ch("a8_p3"), "A8-HAM-extract", E["a8_p3"] / 2),
             ("A8-P3-freeze", "freeze A8 P3 choices", ["freeze", "a8_p3"], lambda: fr("a8_p3"), "A8-P3-dev", 0.02),
             ("A8-P3-score", "A8 HAM / CBDebug one-time score (descriptive)", ["score", "a8_p3"], lambda: sc("a8_p3"), "A8-P3-freeze; A7-P3-score (references)", E["a8_p3"] / 2)]
    return steps + p4.plan_steps() + [("report", "REPORT.md + plots + registry (push)", ["report"], lambda: False, "any scored study", E["report"])]


def step_status(sid, done, failed, lanes):
    """completed | running | failed / skipped | blocked (a dependency failed or was skipped) | pending."""
    if done: return "completed"
    if sid in failed: return "failed or skipped (see STATUS)"
    for l, st in lanes.items():
        if st.get("state") == "running" and st.get("step") == sid and R._alive_ext(st.get("pid", -1)): return "running"
    bad = [n for n in NEEDS.get(sid, []) if n in failed]
    return f"blocked (dependency failed or skipped: {', '.join(bad)})" if bad else "pending"


# Studies named by the author that are NOT part of this extension (2026-12-18: "Do not launch A9, A10, A11 or B4 yet. These belong to
# the subsequent extension."): listed so the registry is complete; nothing here runs them.
NOT_LAUNCHED = [("A9", "subsequent extension (not registered here)"), ("A10", "subsequent extension (not registered here)"),
                ("A11", "subsequent extension (not registered here)"), ("B4", "subsequent extension (not registered here)")]


def registry(write=False):
    """REGISTRY.md / registry.json: every registered experiment with its actual status (completed / running / pending / failed or skipped /
    blocked / deferred / not launched), lane, dependency, estimated cost and exact resume command."""
    import p4
    rows = []; failed = _failed_anywhere(); lanes = {}
    for l in ("cpu", "gpu"):
        f = LANE_STATUS / f"{l}.json"
        if f.exists():
            try: lanes[l] = json.loads(f.read_text())
            except Exception: pass
    for sid, desc, argv, done, dep, h in plan():
        try: d = bool(done())
        except Exception as e: d = False; dep = f"{dep} (state unreadable: {type(e).__name__})"
        rows.append({"id": sid, "experiment": desc, "status": step_status(sid, d, failed, lanes), "lane": lane_of(sid), "dependency": dep, "needs": ", ".join(NEEDS.get(sid, [])),
                     "est_hours": round(h, 2), "est_usd": round(h * R.RATE, 2),
                     "command": "cd /workspace/wt_ext && python scripts/replication/extensions/a7_a8_pad/run.py " + " ".join(argv) + " --go"})
    for sid, desc, dep, h in p4.deferred():
        rows.append({"id": sid, "experiment": desc, "status": "deferred", "dependency": dep, "est_hours": round(h, 2), "est_usd": round(h * R.RATE, 2), "command": "(not runnable now: see dependency)"})
    for sid, why in NOT_LAUNCHED:
        rows.append({"id": sid, "experiment": why, "status": "not launched (author, 2026-12-18)", "dependency": "a later registration", "command": "(none in this extension)"})
    df = pd.DataFrame(rows); print(df[["id", "status", "dependency", "est_hours", "est_usd"]].to_string(index=False), flush=True)
    if write:
        RESX.mkdir(parents=True, exist_ok=True); json.dump(rows, open(RESX / "registry.json", "w"), indent=1)
        n = df.status.str.split(" ").str[0].value_counts().to_dict()
        (RESX / "REGISTRY.md").write_text("# A73 am. 17 extension — registered experiments\n\nGenerated by `run.py registry --write` "
                                          f"({time.strftime('%F %H:%M UTC', time.gmtime())}; spend so far US$ {R.spend():.2f} of {R.CAP}; status counts {n}). Every stage refuses to run while the "
                                          "original queue is active and checks the budget margin; `run.py resume --go` runs the next pending step.\n\n" + _md(df, list(df.columns)) + "\n")
    return df


# lanes and dependencies of the plan steps (author, 2026-12-18: GPU lane = feature extraction only; registered order kept)
STEP_LANE = {"A8-PAD-extract": "gpu", "A8-HAM-extract": "gpu", "P4-extract": "gpu", "P4-BCN-extract": "gpu", "P4.3-masked-extract": "gpu", "P4-timing": "both"}
NEEDS = {"B2-freeze": ["B2-dev"], "A7-freeze": ["A7-dev"], "A7-score": ["A7-freeze"], "B2-score": ["B2-freeze"],
         "A8-dev": ["A8-PAD-extract"], "A8-freeze": ["A8-dev"], "A8-score": ["A8-freeze", "A7-score"],
         "P4-timing": ["A8-score"],                                                   # alone, right after P2 is scored (before the GPU lane's later work)
         "A8-HAM-extract": ["A8-score", "P4-timing"], "P4-extract": ["A8-score", "P4-timing"], "P4-BCN-extract": ["A8-score", "P4-timing"],
         "P4.3-masked-extract": ["A8-score", "P4-timing"],
         "A7-P3-dev": ["A8-score"], "A7-P3-freeze": ["A7-P3-dev"], "A7-P3-score": ["A7-P3-freeze"],
         "A8-P3-dev": ["A8-HAM-extract", "A7-P3-score"], "A8-P3-freeze": ["A8-P3-dev"], "A8-P3-score": ["A8-P3-freeze", "A7-P3-score"],
         "P4-score": ["P4-extract", "P4-timing", "A8-P3-score"], "P4-BCN-score": ["P4-BCN-extract", "P4-score"], "P4.3-masked-score": ["P4.3-masked-extract", "P4-score"]}
LANE_STATUS = PRIV / "lanes"


def lane_of(sid): return STEP_LANE.get(sid, "cpu")


def next_action(steps, lane, done, failed):
    """Scheduler (pure).  steps: ordered ids; done / failed: sets of ids (failed = failed or skipped, in any lane).  Returns
    ('run', id) | ('wait', id) | ('skip', id, reason) | ('finished', None).  The lane takes its steps in registered order; a step whose
    dependency failed in the other lane is skipped (reported) and the lane continues; a step waiting on the other lane's running work waits."""
    mine = [s for s in steps if s != "report" and (lane_of(s) == lane or (lane == "cpu" and lane_of(s) == "both")) and s not in done and s not in failed]
    if not mine: return ("finished", None)
    s = mine[0] if lane == "cpu" else next((x for x in mine if all(n in done for n in NEEDS.get(x, []))), mine[0])
    bad = [n for n in NEEDS.get(s, []) if n in failed]
    if bad: return ("skip", s, f"dependency failed or skipped: {', '.join(bad)}")
    return ("run", s) if all(n in done for n in NEEDS.get(s, [])) else ("wait", s)


def _lane_record(lane, **kw):
    LANE_STATUS.mkdir(parents=True, exist_ok=True); f = LANE_STATUS / f"{lane}.json"; d = json.loads(f.read_text()) if f.exists() else {}
    d.update(kw, t=time.strftime("%F %H:%M UTC", time.gmtime())); f.write_text(json.dumps(d, indent=1))


def _failed_anywhere():
    out = set()
    for l in ("cpu", "gpu"):
        f = LANE_STATUS / f"{l}.json"
        if f.exists(): out |= set(json.loads(f.read_text()).get("failed", []))
    return out


def resume(lane="cpu", *_):
    """Safe resume for one lane: runs that lane's next registered step (own process, own queue / budget / lock checks), between steps
    only, until the lane has nothing left.  Completed steps are never rerun; an interrupted score resumes from its verified checkpoints.
    A failure is recorded for the other lane (which skips only the steps depending on it) and never stops or changes the other lane's step.
    CPU lane: stops at its own failure (as before).  GPU lane: continues with its independent extractions."""
    assert lane in ("cpu", "gpu"), lane
    _lane_record(lane, state="running", pid=os.getpid(), failed=[])
    while True:
        steps = plan(); ids = [s[0] for s in steps]; argv = {s[0]: s[2] for s in steps}; done = set()
        for s in steps:
            try:
                if s[3](): done.add(s[0])
            except Exception: pass
        failed = _failed_anywhere(); act = next_action(ids, lane, done, failed)
        if act[0] == "finished":
            _lane_record(lane, state="finished")
            if lane == "cpu":
                r = subprocess.run([sys.executable, str(R.HERE / "run.py"), "report", "--go"]); print("resume[cpu]: lane finished; report rc", r.returncode, flush=True)
            else: print("resume[gpu]: lane finished", flush=True)
            return
        if act[0] == "skip":
            print(f"resume[{lane}]: skipping {act[1]} ({act[2]})", flush=True); R.status(f"{act[1]} skipped: {act[2]}")
            st = json.loads((LANE_STATUS / f"{lane}.json").read_text()); _lane_record(lane, failed=sorted(set(st.get("failed", [])) | {act[1]})); continue
        if act[0] == "wait":
            time.sleep(60); continue
        sid = act[1]; locks = ["cpu", "gpu"] if lane_of(sid) == "both" else [lane]
        if not all(R.lock_free(l) for l in locks): time.sleep(30); continue           # a step is running: wait, then re-check the plan (it may be done)
        print(f"resume[{lane}]: running", sid, *argv[sid], flush=True); _lane_record(lane, step=sid)
        r = subprocess.run([sys.executable, str(R.HERE / "run.py"), *argv[sid], "--go"])
        if r.returncode != 0:
            print(f"resume[{lane}]: {sid} failed rc", r.returncode, flush=True); R.status(f"{lane} lane: {sid} failed (rc {r.returncode}); the other lane continues")
            st = json.loads((LANE_STATUS / f"{lane}.json").read_text()); _lane_record(lane, failed=sorted(set(st.get("failed", [])) | {sid}))
            if lane == "cpu": _lane_record(lane, state="stopped"); sys.exit(r.returncode)

"""A73 am. 17 extension stages after development: PAD A8 extraction, A8 development, one-time scores, report.  Called by run.py only
(after its queue / budget / lock checks).  Per-image predictions go to /workspace/data/extensions/a7_a8_pad (private); the repository gets
aggregates only."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import run as R, core as X
PRIV = R.PRIV; RESX = R.RESX; ROOT = R.ROOT


# ------------------------------------------------------------------ A8 PAD E5: renders + W features for the training originals without a disc
def a8_pad_extract():
    R.gate("a8_pad_extract", R.EST_H["a8_pad_extract"])
    with R.Lock():
        sys.path.insert(0, str(ROOT / "scripts/replication/p27_padufes")); import data as Dt  # noqa: F401  (sys.path for final/)
        import evaluate as P27, pdfeat
        from PIL import Image
        d = pd.read_csv("/workspace/data/final/loc/table_e5.csv"); place = pd.read_pickle(P27.W / "place.pkl")
        need = d[(d.split == "train") & (~d.pres.astype(bool))].img_id.tolist(); out = PRIV / "padx"
        for v in ("inside", "outside"):
            (out / v).mkdir(parents=True, exist_ok=True)
            for n in need:
                f = out / v / f"{Path(n).stem}.png"
                if not f.exists(): Image.fromarray(P27.render(P27.load(n), place[n][v])).save(f)      # = locprep.main (P27.render on P27.load)
        # pixel audit against the clean copy: changes only inside the disc footprint
        bad = 0
        for n in need[:200]:
            a0 = np.asarray(Image.open(f"/workspace/data/final/loc/clean/{Path(n).stem}.png").convert("RGB"))
            for v in ("inside", "outside"):
                a1 = np.asarray(Image.open(out / v / f"{Path(n).stem}.png").convert("RGB")); H, W = a0.shape[:2]; x, y = place[n][v]
                from PIL import ImageDraw
                im = Image.new("L", (W, H), 0); ImageDraw.Draw(im).ellipse([x * W / 224, y * H / 224, (x + 27) * W / 224 - 1, (y + 27) * H / 224 - 1], fill=255)
                bad += int(((a0 != a1).any(2) & ~(np.asarray(im) > 127)).sum())
        assert bad == 0, f"render audit: {bad} changed pixels outside the disc"
        pdfeat.OUT = PRIV / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True); orig = pdfeat.loaders
        def loaders(name):
            if name.startswith("padx_"):
                v = name.split("_")[1]; return [Path(n).stem + ".png" for n in need], (lambda k: np.asarray(Image.open(out / v / k).convert("RGB")))
            return orig(name)
        pdfeat.loaders = loaders
        for v in ("inside", "outside"): pdfeat.run(f"padx_{v}")
        R.status(f"A8 PAD E5 extraction: {len(need)} training originals without a disc x 2 positions rendered (P27.render, audit: 0 pixels changed outside the disc) and PanDerm-L W features extracted (pdfeat code path, 8-view mean).")


# ------------------------------------------------------------------ A8 data: triplets, T0 rows, validation and test sets (W blocks only)
def _w(set_, keys, root=None):
    z = np.load((root or Path("/workspace/data/final/pd")) / f"{set_}.npz", allow_pickle=True); pos = {str(k): i for i, k in enumerate(z["keys"])}
    F = z["F"][[pos[str(k)] for k in keys]].astype(np.float64); return [F[:, j] for j in range(4)]


def a8_sets(ds):
    """List of splits; each: dict(trip=(blocks, y, orig, var, flags), t0=(blocks, y), val={pos: (blocks, y)}, test={pos|clean: (blocks, y, groups, ids)})."""
    out = []
    if ds == "pad":
        d = pd.read_csv("/workspace/data/final/loc/table_e5.csv"); st = np.array([Path(n).stem + ".png" for n in d.img_id]); y = d.mal.to_numpy().astype(int); pres = d.pres.to_numpy().astype(bool)
        tr = np.flatnonzero((d.split == "train").to_numpy()); va = np.flatnonzero((d.split == "val").to_numpy()); te = np.flatnonzero((d.split == "test").to_numpy())
        trset = set(tr.tolist())
        def pos_blocks(rows, v):                        # disc version at v: registered render if present, else extension render (training originals only)
            P = [np.zeros((len(rows), 1024)) for _ in range(4)]; pr = pres[rows]
            if not all(int(r) in trset for r in rows[~pr]): raise ValueError("extension renders exist only for training originals")
            if pr.any():
                for j, b in enumerate(_w(f"padloc_{v}", list(st[rows][pr]))): P[j][pr] = b
            if (~pr).any():
                for j, b in enumerate(_w(f"padx_{v}", list(st[rows][~pr]), PRIV / "pd")): P[j][~pr] = b
            return P
        clean = lambda rows: _w("padloc_clean", list(st[rows]))
        splits = [dict(split="E5", tr=tr, va=va, te=te, y=y, pres_tr=pres[tr], pres_va=pres[va], pres_te=pres[te], ids=d.img_id.to_numpy(), groups=d.patient_id.to_numpy(),
                       nat=np.zeros((len(d), 0), int), clean=clean, disc=pos_blocks)]
    else:
        import data as Dt, common as C
        from wtss.synthetic import presence_vector
        df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); names = df.image.to_numpy(); les = df.lesion_id.to_numpy()
        tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); splits = []
        clean = lambda rows: _w("bcn", list(names[rows]))
        def disc(rows, v): return _w(f"bcnloc_{v}", list(names[rows]))
        for k in range(5):
            idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, f"rs{k}").items()}
            splits.append(dict(split=f"rs{k}", tr=idx["train"], va=idx["val"], te=idx["test"], y=Yb, ids=names, groups=les, nat=Aall, clean=clean, disc=disc,
                               pres_tr=presence_vector(names[idx["train"]], Yb[idx["train"]], 0, "train_corr"), pres_va=presence_vector(names[idx["val"]], Yb[idx["val"]], 0, "train_corr"),
                               pres_te=presence_vector(names[idx["test"]], Yb[idx["test"]], 0, "test_rev")))
    for S in splits:
        tr, va, te, y = S["tr"], S["va"], S["te"], S["y"]; c = S["clean"](tr); di, do = S["disc"](tr, "inside"), S["disc"](tr, "outside"); n = len(tr)
        trip = ([np.concatenate([a, b, e]) for a, b, e in zip(c, di, do)], np.tile(y[tr], 3), np.tile(np.arange(n), 3), np.repeat([0, 1, 2], n),
                np.c_[np.repeat([0, 1, 1], n), np.tile(S["nat"][tr], (3, 1))] if S["nat"].shape[1] else np.repeat([0, 1, 1], n)[:, None])
        side = np.array([X.t0_position(i) for i in S["ids"][tr]]); t0 = [a.copy() for a in c]
        for j in range(4):
            m_in, m_out = S["pres_tr"] & (side == "inside"), S["pres_tr"] & (side == "outside"); t0[j][m_in] = di[j][m_in]; t0[j][m_out] = do[j][m_out]
        def env(rows, pres, v): return X.env_blocks(S["clean"], S["disc"], rows, pres, v)       # disc features only for rows[pres]
        S2 = dict(split=S["split"], trip=trip, t0=(t0, y[tr]), val={v: (env(va, S["pres_va"], v), y[va]) for v in ("inside", "outside")},
                  test={**{v: (env(te, S["pres_te"], v), y[te], S["groups"][te], S["ids"][te], np.asarray(S["pres_te"], bool)) for v in ("inside", "outside")},
                        "clean": (S["clean"](te), y[te], S["groups"][te], S["ids"][te], np.zeros(len(te), bool))},
                  n_orig=n, train_class=np.bincount(y[tr], minlength=2).tolist(), train_pres=int(S["pres_tr"].sum()))
        out.append(S2)
    return out


ARMS8 = {"T0": (False, False), "T1": (False, False), "T2": (True, False), "T3": (False, True), "T4": (True, True)}
LAMS = (0.01, 0.1, 1.0); CS = (0.3, 1.0, 3.0, 10.0, 30.0)


def fit8(arm, S, C, lam):
    from sklearn.metrics import roc_auc_score
    import vf as VFm
    erase, pen = ARMS8[arm]
    if arm == "T0":
        Bt, yt = S["t0"]; h = X.PairHead(C).fit(Bt, yt, np.arange(len(yt)), -np.ones(len(yt), int)); f = None
    else:
        Bt, yt, orig, var, A = S["trip"]; f = None; used = VFm.eligible(A, yt) if erase else []
        if used:
            cut = np.cumsum([0] + [b.shape[1] for b in Bt]); fm = X.leace_dxd(np.concatenate(Bt, 1), yt, A[:, used])
            f = lambda B: (lambda Z: [Z[:, cut[i]:cut[i + 1]] for i in range(4)])(fm(np.concatenate(B, 1)))
            Bt = f(Bt)
        h = X.PairHead(C, lam if pen else 0.0).fit(Bt, yt, orig, var); h.used = used
    tf = f or (lambda B: B)
    return h, tf, {v: float(roc_auc_score(S["val"][v][1], h.predict_proba(tf(S["val"][v][0]))[:, 1])) for v in ("inside", "outside")}


def a8_dev():
    R.gate("a8", R.EST_H["a8"])
    if R.frozen("a8"): sys.exit("refused: choices_a8 already frozen")
    with R.Lock():
        import data as Dt; Dt.cpu_leace(); out = []
        for ds in ("pad", "bcn"):
            if ds == "pad" and not (PRIV / "pd/padx_outside.npz").exists(): out.append({"dataset": ds, "status": "deferred: PAD extension renders / W features missing"}); continue
            for S in a8_sets(ds):
                for arm in ARMS8:
                    grid = [(c, l) for l in ((0.0,) if not ARMS8[arm][1] else LAMS) for c in CS]; sc = {}; diag = {}
                    for c, l in grid:
                        h, _, v = fit8(arm, S, c, l); sc[(l, c)] = (v["inside"] + v["outside"]) / 2; diag[f"{l}|{c}"] = {"val": v, "converged": h.converged, "n_iter": h.n_iter, **h.components}
                        if not h.converged: print("WARN not converged", ds, S["split"], arm, c, l, h.message, flush=True)
                    best = max(sc.values()); l, c = min(k for k, x in sc.items() if x == best)
                    out.append({"dataset": ds, "split": S["split"], "arm": arm, "C": c, "lambda": l, "val_mean_auroc": best, "grid": diag, "n_originals": S["n_orig"],
                                "train_class": S["train_class"], "train_pres": S["train_pres"]})
                    print("a8", ds, S["split"], arm, c, l, round(best, 4), flush=True)
        json.dump({"study": "a8", "protocol_sha1": R.proto_hash(), "choices": out}, open(RESX / "choices_a8.json", "w"), indent=1, default=str)
        R.status("A8 development choices written (validation only). Not yet frozen.")


# ------------------------------------------------------------------ scores (one-time, frozen choices only)
def score(study):
    R.gate(study, R.EST_H[study]); ch = R.frozen(study)
    if ch is None: sys.exit(f"refused: choices_{study} not frozen on the remote")
    if ch["protocol_sha1"] != R.proto_hash(): sys.exit("refused: protocol changed after the freeze")
    with R.Lock():
        mk = R.Marker(R.marker_key(study, "all", "all", "all", ch)); st = mk.begin({"study": study})
        if st == "resume": print("resuming an interrupted score with identical frozen inputs", flush=True)
        {"b2": _score_b2, "a7": _score_a7, "a8": _score_a8}[study](ch); mk.finish({"study": study}); R.status(f"{study} scored once (marker {mk.done.name}).")


def _score_b2(ch):
    import data as Dt, padgroup as PG, d7
    P = Dt.pad_sixclass(); y, g, fo = P["y"], P["g"], P["fo"]; K = 6; dec = {}; scores = {}
    C = {(c["fold"], c["method"]): c for c in ch["choices"]}
    for F in P["folds"]:
        for m, Pt in F["test"].items():
            c = C[(F["k"], m)]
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
    pd.DataFrame({"image": P["d"].image, "patient": g, "fold": fo, "label": y, **{f"{m}|{r}": v for (m, r), v in dec.items()}}).to_csv(PRIV / "b2_decisions.csv.gz", index=False)
    rows = []
    for keep_name, keep in (("all 2,298", np.ones(len(y), bool)), ("without the 32 byte-identical images", ~P["dup"])):
        for (m, r), v in dec.items():
            a, b = d7.acc_bacc(y[keep], v[keep], K); rec, pre, cm = d7.per_class(y[keep], v[keep], P["classes"])
            rows.append({"mark": "*", "subset": keep_name, "method": m, "rule": r, "n": int(keep.sum()), "accuracy": a, "bacc": b, **rec, **pre,
                         "scc_to_bcc_ack": int(cm[4, 1] + cm[4, 2]), "mel_errors": int(cm[5].sum() - cm[5, 5]), "absent_predicted": [P["classes"][c] for c in range(K) if cm[:, c].sum() == 0],
                         "confusion": json.dumps(cm.tolist())})
    pd.DataFrame(rows).to_csv(RESX / "b2_results.csv", index=False)
    fam = [("vF-img-PD", "B2", "vF-img-PD", "B0"), ("vF-img-PD", "B2", "vF-img-PD", "B1")] + [("vF-img-PD", "B2", m, "B2") for m in ("PanDerm-L probe", "DermLIP_ViT-B-16 probe", "DermLIP_PanDerm-B probe")]
    out = []
    for keep_name, keep in (("all 2,298", np.ones(len(y), bool)),):
        D = {k: PG._pooled_boot(y, scores[k], g, fo, keep) for k in {x for f in fam for x in ((f[0], f[1]), (f[2], f[3]))}}
        for a1, r1_, a2, r2 in fam:
            for met in ("accuracy", "bacc"):
                da = D[(a1, r1_)]["err" if met == "accuracy" else "bacc"]; db = D[(a2, r2)]["err" if met == "accuracy" else "bacc"]
                d = (db - da) if met == "accuracy" else (da - db); d = d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d)
                pa = d7.acc_bacc(y[keep], dec[(a1, r1_)][keep], K); pb = d7.acc_bacc(y[keep], dec[(a2, r2)][keep], K); j = 0 if met == "accuracy" else 1
                out.append({"mark": "*", "family": "PAD B2 (k = 10)", "subset": keep_name, "a": f"{a1} {r1_}", "b": f"{a2} {r2}", "metric": met, "val_a": pa[j], "val_b": pb[j], "diff": pa[j] - pb[j], **X.interval(d, 10)})
    pd.DataFrame(out).to_csv(RESX / "b2_contrasts.csv", index=False); print(pd.DataFrame(out)[["a", "b", "metric", "diff", "lo", "hi"]].round(4).to_string(), flush=True)


def _score_a7(ch):
    import data as Dt, boot
    VFm = Dt.cpu_leace(); from probe import BlockProbe; import ablate
    C = {(c["dataset"], c["position"], c["split"]): c for c in ch["choices"]}; rows, saved = [], []
    for ds, (D, meta) in (("pad", Dt.pad_e5()), ("bcn", Dt.bcn_e2())):
        P = {}; folds = None
        for v in ("inside", "outside"):
            fl = []
            for s, S in enumerate(D[v]):
                B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr = ix["train"]; c = C[(ds, v, S["split"])]
                ev = {"reversed": ix["test"], "clean": ix["clean"]}
                for name, (a, cc, erase) in (("A7", (c["A7"]["alpha"], c["A7"]["C"], True)), ("A7@A1", (c["A7@A1"]["alpha"], c["A7@A1"]["C"], True))):
                    m = X.A7(a, cc, erase, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], A[tr])
                    for w, r in ev.items(): P.setdefault((name, v, w), []).append(m.predict_proba([b[r] for b in B]))
                for arm in ablate.ARMS:                                   # declared locked-setting control refits (references)
                    (a, cc) = Dt.locked(ds, arm, v)[0][s]; m = ablate.Arm(arm, a, cc).fit([b[tr] for b in B], yy[tr], A[tr])
                    for w, r in ev.items(): P.setdefault((arm, v, w), []).append(m.predict_proba([b[r] for b in B]))
                for w in ev: P.setdefault(("A0", v, w), []).append(np.c_[1 - S["A0"][w], S["A0"][w]])
                fl.append((S["y_test"], S["groups_test"]))
            folds = folds or fl
        FB = boot.FoldBoot(folds); pt = lambda k: float(np.mean([boot.point(f[0], p)["auroc"] for f, p in zip(folds, P[k])]))
        ref = pd.read_csv(ROOT / f"results/final/ablation_rows/{ds}.csv"); avail, refrows = {}, {}
        for arm in list(ablate.ARMS):                         # am. 17 correction: same-device (CPU) refit accepted if every |dAUROC| <= 0.005
            pub = {(v, w): ref[(ref.kind == "arm") & (ref.arm == arm) & (ref.position == v) & (ref.test == w)].value.iloc[0] for v in ("inside", "outside") for w in ("reversed", "clean")}
            avail[arm], rr = X.ref_accept(pub, {k: pt((arm,) + k) for k in pub}); refrows[arm] = {(r["position"], r["test"]): r for r in rr}
        Dd = {k: FB.dist(p)["auroc"] for k, p in P.items() if k[0] in ("A0", "A7", "A7@A1") or avail.get(k[0])}
        for k in P:
            rr = refrows.get(k[0], {}).get((k[1], k[2]), {})
            rows.append({"mark": "*", "dataset": ds, "kind": "arm", "arm": k[0], "position": k[1], "test": k[2], "auroc": pt(k), "published": rr.get("published"),
                         "delta_vs_published": rr.get("delta"), "reference_status": ("accepted" if avail[k[0]] else "unavailable (|delta| > 0.005)") if k[0] in avail else "new arm / saved predictions"})
        for a, b, v, prim in (("A7", "A1", "inside", True), ("A7", "A4", "outside", True), ("A7", "A1", "outside", False), ("A7", "A4", "inside", False), ("A7", "A0", "inside", False),
                              ("A7", "A0", "outside", False), ("A7", "A5", "inside", False), ("A7", "A5", "outside", False), ("A7", "A6", "inside", False), ("A7", "A6", "outside", False),
                              ("A7", "A7@A1", "inside", False), ("A7", "A7@A1", "outside", False), ("A7@A1", "A1", "inside", False), ("A7@A1", "A1", "outside", False)):
            for w in ("reversed", "clean"):
                if (b, v, w) not in Dd: rows.append({"mark": "*", "dataset": ds, "kind": "contrast", "arm": f"{a} - {b}", "position": v, "test": w, "status": "unavailable (reference refit |dAUROC| > 0.005 vs published)"}); continue
                rows.append({"mark": "*", "dataset": ds, "kind": "contrast", "arm": f"{a} - {b}", "position": v, "test": w, "primary": prim and w == "reversed",
                             "diff": pt((a, v, w)) - pt((b, v, w)), **X.interval(Dd[(a, v, w)] - Dd[(b, v, w)], 4 if (prim and w == "reversed") else 1)})
        for a in ("A7", "A1", "A4"):
            if (a, "inside", "reversed") in Dd:
                rows.append({"mark": "*", "dataset": ds, "kind": "worse position", "arm": a, "test": "reversed", "auroc": min(pt((a, "inside", "reversed")), pt((a, "outside", "reversed"))),
                             **X.interval(np.minimum(Dd[(a, "inside", "reversed")], Dd[(a, "outside", "reversed")]))})
                go = Dd[(a, "outside", "reversed")] - Dd[("A0", "outside", "reversed")]; gi = Dd[(a, "inside", "reversed")] - Dd[("A0", "inside", "reversed")]
                rows.append({"mark": "*", "dataset": ds, "kind": "interaction", "arm": a, "diff": (pt((a, "outside", "reversed")) - pt(("A0", "outside", "reversed"))) - (pt((a, "inside", "reversed")) - pt(("A0", "inside", "reversed"))), **X.interval(go - gi)})
        for k, p in P.items(): saved.append(pd.DataFrame({"dataset": ds, "arm": k[0], "position": k[1], "test": k[2], "fold": np.concatenate([[i] * len(q) for i, q in enumerate(p)]), "p1": np.concatenate([q[:, 1] for q in p])}))
    PRIV.mkdir(parents=True, exist_ok=True); pd.concat(saved).to_csv(PRIV / "a7_predictions.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(RESX / "a7_results.csv", index=False); print(pd.DataFrame(rows).round(4).head(60).to_string(), flush=True)


def _score_a8(ch):
    import data as Dt, boot
    Dt.cpu_leace(); C = {(c["dataset"], c["split"], c["arm"]): c for c in ch["choices"] if "arm" in c}; rows = []
    for ds in ("pad", "bcn"):
        if not any(k[0] == ds for k in C): rows.append({"mark": "*", "dataset": ds, "status": "deferred (no frozen choices)"}); continue
        P = {}; folds = {}; IV = {}; frames = []
        for S in a8_sets(ds):
            for arm in ARMS8:
                c = C[(ds, S["split"], arm)]; h, tf, _ = fit8(arm, S, c["C"], c["lambda"])
                pc = h.predict_proba(tf(S["test"]["clean"][0]))
                for v in ("inside", "outside", "clean"):
                    p = h.predict_proba(tf(S["test"][v][0])) if v != "clean" else pc; P.setdefault((arm, v), []).append(p); _, yv, gv, iv, ivm = S["test"][v]
                    frames.append(pd.DataFrame({"split": S["split"], "image": iv, "group": gv, "arm": arm, "position": v, "intervened": ivm.astype(int), "label": yv, "p1": p[:, 1]}))
            for v in ("inside", "outside", "clean"): folds.setdefault(v, []).append((S["test"][v][1], S["test"][v][2])); IV.setdefault(v, []).append(S["test"][v][4])
        X.check_aligned([f for f in frames])                                                    # same split / image / group order for every arm and position
        PRIV.mkdir(parents=True, exist_ok=True); pd.concat(frames).to_csv(PRIV / f"a8_predictions_{ds}.csv.gz", index=False)
        FB = boot.FoldBoot(folds["clean"]); assert all((a[0] == b[0]).all() and (a[1] == b[1]).all() for a, b in zip(folds["clean"], folds["inside"]))
        pt = lambda k: float(np.mean([boot.point(f[0], p)["auroc"] for f, p in zip(folds["clean"], P[k])])); Dd = {k: FB.dist(p)["auroc"] for k, p in P.items()}
        for k in P: rows.append({"mark": "*", "dataset": ds, "kind": "arm", "arm": k[0], "test": k[1], "auroc": pt(k)})
        for a, b, prim in (("T3", "T1", True), ("T4", "T2", True), ("T4", "T3", False), ("T2", "T1", False), ("T1", "T0", False)):
            rows.append({"mark": "*", "dataset": ds, "kind": "worse-position contrast", "arm": f"{a} - {b}", "primary": prim,
                         "diff": min(pt((a, "inside")), pt((a, "outside"))) - min(pt((b, "inside")), pt((b, "outside"))),
                         **X.worse_position_contrast(Dd[(a, "inside")], Dd[(a, "outside")], Dd[(b, "inside")], Dd[(b, "outside")], 4 if prim else 1)})
            for v in ("inside", "outside", "clean"):
                rows.append({"mark": "*", "dataset": ds, "kind": "contrast", "arm": f"{a} - {b}", "test": v, "diff": pt((a, v)) - pt((b, v)), **X.interval(Dd[(a, v)] - Dd[(b, v)])})
        for arm in ARMS8:                                               # sensitivity clean -> position, by class: intervened images (primary) + full population
            for v in ("inside", "outside"):
                pc = np.concatenate([p[:, 1] for p in P[(arm, "clean")]]); pv = np.concatenate([p[:, 1] for p in P[(arm, v)]])
                yy = np.concatenate([f[0] for f in folds["clean"]]); iv = np.concatenate(IV[v])
                rows += X.sensitivity_rows(pc, pv, yy, iv, mark="*", dataset=ds, kind="sensitivity", arm=arm, test=v)
    pd.DataFrame(rows).to_csv(RESX / "a8_results.csv", index=False)


def report():
    R.gate("report", R.EST_H["report"]); R.status("report stage: tables and plots from saved predictions only.")


def resume():
    """Next unfinished stage in budget order; prints the exact blocker otherwise."""
    for st, ok in (("b2_dev", (RESX / "choices_b2.json").exists()), ("a7_dev", (RESX / "choices_a7.json").exists())):
        if not ok: print("next:", st); return
    print("next: freeze / score per study (see run.py docstring)")


def accepted_reference_predictions(ds):
    """The only route by which A8 or transfer comparisons may use A1 / A4 / A5 / A6: the A7 stage's same-device CPU refits, and only
    where a7_results.csv marks the reference 'accepted' (every |dAUROC| <= 0.005 vs published).  Others return None (-> 'unavailable')."""
    f = RESX / "a7_results.csv"; p = PRIV / "a7_predictions.csv.gz"
    if not (f.exists() and p.exists()): return {}
    r = pd.read_csv(f); r = r[(r.dataset == ds) & (r.kind == "arm")]; P = pd.read_csv(p); P = P[P.dataset == ds]; out = {}
    for arm in ("A1", "A4", "A5", "A6"):
        st = set(r[r.arm == arm].reference_status)
        out[arm] = P[P.arm == arm] if st == {"accepted"} else None
    return out

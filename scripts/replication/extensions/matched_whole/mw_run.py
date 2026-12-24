"""A86, all steps after the features (CPU, float64, CUDA hidden).
    python mw_run.py reproduce a1|t0 <set> <split>    step 1: A1 (both positions), or T0 and C2, at their recorded settings; test rows of these old classifiers only
    python mw_run.py reproduced                       step 1: the comparison with the recorded values -> reproduction.json
    python mw_run.py select 1|2 <set> <split>         step 4: B1-in and B1-out, or E0 and R0, on training and validation rows only
    python mw_run.py freeze                           choices.json (then commit and push)
    python mw_run.py score 1|2                        step 4: both parts once, behind a start marker, only with the pushed choices.json
    python mw_run.py publish | stats | verify         per-image predictions; results from the committed predictions only; the same again and compared
MW_THREADS sets the threads of one process (default 4)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = os.environ.get("MW_THREADS", "4")
os.environ.setdefault("CM_THREADS", os.environ["OMP_NUM_THREADS"])
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); import mw; from mw import cm, lc, Q, N, fo, ROOT, SETS, POS, VIEWS, COND, SHORT, VISIBLE; import cm_run as CR
git, save, A77 = CR.git, CR.save, CR.A77; SEL, HEADS, RAW = (mw.PRIV / q for q in ("select", "heads", "scores")); X = "scripts/replication/"; NAMES = {"BCN20000": "bcn20000", "PAD": "pad_ufes_20", "HAM10000": "ham10000"}
CODE = tuple(f"{X}extensions/matched_whole/{p}" for p in ("mw.py", "mw_run.py", "mw_feats.py")); REUSED = tuple(X + p for p in ("extensions/combined_method/cm.py", "extensions/combined_method/cm_sets.py", "extensions/combined_method/cm_run.py", "extensions/combined_method/cm_feats.py", "extensions/final_checks/fc.py", "extensions/final_checks/fc_run.py", "extensions/loc_confirm/lc.py", "extensions/loc_confirm/lc_visible.py", "extensions/a7_a8_pad/core.py", "extensions/a7_a8_pad/stages.py", "extensions/x1_followup/x1.py", "extensions/natural19/n19.py", "final/ablate.py", "v11/probe.py", "v7l_p1/boot.py", "v8/v8feats.py"))
SAVED_HAM = ROOT / "results/final/ablation_ham_am16_scores.csv.gz"; LIMIT = 0.01; T0NAME = "one copy per image, disc linked to melanoma"


def x1():
    """x1.py, whose import rewrites sys.argv."""
    a = sys.argv[:]; sys.path.append(str(mw.EXT / "x1_followup")); import x1 as M; sys.argv = a; assert Path(M.__file__).resolve() == mw.EXT / "x1_followup/x1.py"; return M


def mods(): m = lc.cpu_mods(); m.torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); return m


def split_of(s, k): return {"BCN20000": f"rs{k}", "PAD": "E5", "HAM10000": "T2"}[s]


def recorded_a1(s, k, v):
    """(alpha, C) of the ablation study for A1 at position v on this split."""
    import data as Dt; al, _ = Dt.locked(mw.ABL[s], "A1", v); return al[int(k)]


def recorded_c(s, k, arm):
    f = "x1_followup/choices_p1b.json" if arm == "C2" else f"a7_a8_pad/choices_{'a8_p3' if s == 'HAM10000' else 'a8'}.json"; c = json.load(open(ROOT / "results/extensions" / f))["choices"]; return next(q for q in c if (q["dataset"], q["split"], q["arm"]) == (mw.ABL[s], split_of(s, k), arm))


def keep(m, n, P, V):
    f = HEADS / f"{n}.npz"; f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, **P); assert np.array_equal(cm.predict(m, dict(np.load(f)), V), cm.predict(m, P, V)); return lc.sha_file(f)


def head_rows(R, s):
    """A raw split for the classifiers on W blocks (Part 2).  T0 and C2 place each training image by a hash of its name; the original study hashed the HAM10000 names without the file ending (stages.a8_raw_splits), so A84's table names are cut to that form.  The other two sets already have the original names."""
    return {**R, "ids": np.array([Path(i).stem for i in np.asarray(R["ids"]).astype(str)])} if s == "HAM10000" else R


# ------------------------------------------------------------------ test rows
def rows(R, s, k, model, train, test, p): t = R["te"]; return pd.DataFrame({"image": np.asarray(R["ids"])[t].astype(str), "label": R["y"][t].astype(int), "score": np.asarray(p, float), "group": np.asarray(R["groups"])[t].astype(str), "set": s, "split": int(k), "model": model, "train_condition": train, "test_condition": test})


def test_view(m, V, R, s, k, model, v, P):
    """One classifier of Part 1 on its own test: disc at its training position, unmodified, and the other position in BCN20000 and PAD-UFES-20."""
    t = R["te"]; ids = np.asarray(R["ids"])[t]; return [rows(R, s, k, model, COND[v], COND[q], cm.predict(m, P, [mw.one_view(V, ids, R["pres_te"], q)[4]])[:, 1]) for q in VIEWS if q in ("clean", v) or s in mw.OTHER]


def test_whole(m, S, R, s, k, model, train, P): return [rows(R, s, k, model, train, COND[q], cm.predict(m, P, S["test"][q][0])[:, 1]) for q in VIEWS]


# ------------------------------------------------------------------ step 1: old classifiers rebuilt
def reproduce(what, s, k):
    k = int(k); o = SEL / f"reproduce_{what}_{s}_{k}.json"; assert s in SETS and not o.exists(); t0 = time.time(); m = mods(); R = Q.full(m, s, k); out = {"set": s, "split": k, "arms": {}, "images": {q: len(R[q]) for q in ("tr", "va", "te")}, "carry_the_disc": {q: int(np.sum(R["pres_" + q])) for q in ("tr", "va", "te")}}; T = []
    if what == "a1":
        V = mw.View(s, "masked")
        for v in POS:
            a, c = recorded_a1(s, k, v); h = mw.fit_view(m, V, R, v, a, c); mf = m.X.material_failure(h); assert not mf, mf; va = R["va"]; Bv = mw.one_view(V, np.asarray(R["ids"])[va], R["pres_va"], v); P = mw.pack_view(m, h, Bv); n = f"A1-{SHORT[v]}"
            out["arms"][n] = {"alpha": a, "C": c, "val_auroc": cm.auc(R["y"][va], h.predict_proba(Bv)[:, 1]), **m.X.fit_message(h), "head_sha256": keep(m, f"{s}_{k}_{n}", P, [Bv[4]])}; T += test_view(m, V, R, s, k, n, v, P)
    else:
        R = head_rows(R, s); S = m.St.a8_sets(s, raw=[R])[0]; Vb = S["val"]["inside"][0]; M = x1(); ids = np.asarray(R["ids"])[R["tr"]].astype(str)
        for a, train, fit in (("T0", T0NAME, lambda c: m.St.fit8("T0", S, c, 0.0)), ("C2", "one balanced copy per image", lambda c: M.fit_c("C2", S, c, ids))):
            c = recorded_c(s, k, a); h, tf, v = fit(c["C"]); mf = m.X.material_failure(h); assert not mf, mf; P = cm.pack(h.stats, h.W, None, []); assert np.array_equal(cm.predict(m, P, Vb), h.predict_proba(Vb))
            out["arms"][a] = {"C": c["C"], "val_now": float(np.mean(list(v.values()))), "val_recorded": c["val_mean_auroc"], **m.X.fit_message(h), "head_sha256": keep(m, f"{s}_{k}_{a}", P, Vb)}; T += test_whole(m, S, R, s, k, a, train, P)
    RAW.mkdir(parents=True, exist_ok=True); pd.concat(T).to_csv(RAW / f"reproduce_{what}_{s}_{k}.csv.gz", index=False); save(o, {**out, "seconds": round(time.time() - t0)}); print("REPRODUCE_DONE", what, s, k, f"{time.time() - t0:.0f}s; peak {A77.peak():.1f} GB", flush=True)


def read(n): return pd.read_csv(RAW / f"{n}.csv.gz", dtype={"image": str, "group": str}, float_precision="round_trip")


def old_rows(what): return pd.concat([read(f"reproduce_{what}_{s}_{k}") for s in SETS for k in Q.SPLITS[s]], ignore_index=True)


def saved_ham(like):
    """The saved am. 16 predictions of A1 on HAM10000 in the layout of `like` (its rebuilt rows)."""
    S = pd.read_csv(SAVED_HAM, dtype={"image": str}, float_precision="round_trip"); S = S[S.arm == "A1"]; out = []
    for (n, t), g in like.groupby(["model", "test_condition"], sort=False):
        v = next(p for p in POS if n.endswith(SHORT[p])); q = S[(S.position == v) & (S.test == ("clean" if t == "unmodified" else "reversed"))]; assert len(q) == len(g) and (q.image.to_numpy() == g.image.str.replace(r"\.\w+$", "", regex=True).to_numpy()).all() and (q.y.to_numpy() == g.label.to_numpy()).all(); out.append(g.assign(score=q.p1.to_numpy()))
    return pd.concat(out)


def reproduced():
    """Recorded against rebuilt AUROC (mean of splits); HAM10000's saved predictions against their recorded AUROC (1e-9)."""
    o = mw.RES / "reproduction.json"; assert not o.exists(); T = []; mean = lambda g: float(np.mean([cm.auc(q.label, q.score) for _, q in g.groupby("split")])); A = pd.concat([old_rows("a1"), old_rows("t0")]); sv = saved_ham(A[(A.set == "HAM10000") & A.model.str.startswith("A1")])
    for (s, a, t), g in A.groupby(["set", "model", "test_condition"], sort=False):
        if a[:2] == "A1":
            v = next(p for p in POS if a.endswith(SHORT[p]))
            if t not in ("unmodified", COND[v]): continue
            d = pd.read_csv(ROOT / f"results/final/ablation_rows/{'ham_am16' if s == 'HAM10000' else mw.ABL[s]}.csv"); want = float(d[(d.kind == "arm") & (d.arm == "A1") & (d.position == v) & (d.test == ("clean" if t == "unmodified" else "reversed"))].value.iloc[0])
        else:
            v = {"unmodified": "inside"}.get(t, t.split()[-1]); w = "clean" if t == "unmodified" else "reversed"
            if a == "T0": d = pd.read_csv(ROOT / f"results/extensions/a7_a8_pad/{'a8_p3' if s == 'HAM10000' else 'a8'}_results.csv", low_memory=False); d = d[(d.dataset == mw.ABL[s]) & (d.kind == "arm")]
            else: d = pd.read_csv(ROOT / "results/extensions/x1_followup/p1b_mechanism.csv", low_memory=False); d = d[(d.dataset == mw.ABL[s]) & (d.kind == "arm")]
            want = float(d[(d.arm == a) & (d.position == v) & (d.test == w)].auroc.iloc[0])
        r = {"set": s, "model": a, "test_condition": t, "recorded": want, "rebuilt": mean(g)}; r["difference"] = r["rebuilt"] - want; r["within_0.01"] = abs(r["difference"]) <= LIMIT
        if s == "HAM10000" and a[:2] == "A1": q = sv[(sv.model == a) & (sv.test_condition == t)]; r["saved_predictions"] = mean(q); r["saved_equals_recorded_1e-9"] = abs(r["saved_predictions"] - want) < 1e-9; r["largest_difference_per_image_rebuilt_minus_saved"] = float(np.abs(q.score.to_numpy() - g.score.to_numpy()).max())
        T.append(r)
    F = {p.stem: json.load(open(p)) for p in sorted(SEL.glob("reproduce_*.json"))}; save(o, {"utc": time.strftime("%F %H:%M", time.gmtime()), "limit": LIMIT, "all_within_limit": all(r["within_0.01"] for r in T), "rows": T, "fits": F}); print(pd.DataFrame(T).round(5).to_string(), "\nall within the limit:", all(r["within_0.01"] for r in T))


# ------------------------------------------------------------------ step 4: selection
def feature_file(): return json.load(open(mw.RES / "features.json"))["features_sha256"]


def select(part, s, k):
    k = int(k); o = SEL / f"part{part}_{s}_{k}.json"; assert part in ("1", "2") and s in SETS and not o.exists() and not (mw.RES / "choices.json").exists(); t0 = time.time(); m = mods(); R = Q.no_test(Q.full(m, s, k)); assert len(R["te"]) == 0; out = {"set": s, "split": k, "training_ids_sha256": lc.sha_text(np.asarray(R["ids"])[R["tr"]]), "choices": {}, "grids": {}}
    if part == "1":
        F = feature_file(); assert all(lc.sha_file(mw.PRIV / "feats" / f) == h for f, h in F.items() if f.startswith(s) and "whole" in f), "a feature file differs from its pushed hash"; V = mw.View(s, "whole")
        for v in POS:
            n = f"B1-{SHORT[v]}"; c, g, h = mw.select_view(m, V, R, v)
            if h is not None: Bv = mw.one_view(V, np.asarray(R["ids"])[R["va"]], R["pres_va"], v); c["head_sha256"] = keep(m, f"{s}_{k}_{n}", mw.pack_view(m, h, Bv), [Bv[4]])
            out["choices"][n], out["grids"][n] = c, g
    else:
        R = head_rows(R, s); S = m.St.a8_sets(s, raw=[R])[0]; del S["trip"]; A = mw.t0_labels(R)
        for n in ("E0", "R0"):
            c, g, P = mw.select_t0(m, S, A, n)
            if P is not None: c["head_sha256"] = keep(m, f"{s}_{k}_{n}", P, S["val"]["inside"][0])
            out["choices"][n], out["grids"][n] = c, g
    save(o, {**out, "seconds": round(time.time() - t0)}); print("SELECT_DONE", part, s, k, {n: {q: c.get(q) for q in ("alpha", "C", "val_auroc", "val_mean_auroc", "status", "erased")} for n, c in out["choices"].items()}, f"{time.time() - t0:.0f}s; peak {A77.peak():.1f} GB", flush=True)


# ------------------------------------------------------------------ freeze
def inputs(): return {**{f"matched_whole/{p.name}": lc.sha_file(p) for p in sorted((mw.PRIV / "feats").glob("*.npy"))}, "matched_whole/names.json": lc.sha_file(mw.PRIV / "names.json"), **{f"combined_method/{p}": lc.sha_file(cm.PRIV / p) for p in [f"pd/{s}_{v}.npz" for s in ("PAD", "HAM10000") for v in VIEWS] + ["PAD/table.csv", "HAM10000/table.csv"]}, **CR.features_bcn(), SAVED_HAM.name: lc.sha_file(SAVED_HAM), "visible.csv": lc.sha_file(mw.PRIV / "visible.csv")}


def freeze():
    o = mw.RES / "choices.json"; assert not o.exists() and not git("status", "--porcelain", "--", *CODE, *REUSED, str(mw.DOC / "PROTOCOL.md")), "commit the code first"; f = feature_file(); assert all(lc.sha_file(mw.PRIV / "feats" / p) == h for p, h in f.items()); assert json.load(open(mw.RES / "reproduction.json"))["all_within_limit"]
    S = {f"{p}|{s}|{k}": json.load(open(SEL / f"part{p}_{s}_{k}.json")) for p in "12" for s in SETS for k in Q.SPLITS[s]}
    for q, r in S.items():
        for n, c in r["choices"].items(): assert c["status"] != "ok" or lc.sha_file(HEADS / f"{r['set']}_{r['split']}_{n}.npz") == c["head_sha256"]
    save(o, {"study": "A86 MATCHEDWHOLE-20261224-v1", "frozen_utc": time.strftime("%F %H:%M:%S", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(mw.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(ROOT / c) for c in (*CODE, *REUSED)}, "inputs_sha256": inputs(), "grids": {"B1": {"alpha": mw.ALPHAS, "C": mw.CS}, "E0, R0": {"C": mw.CS}}, "rules": {"B1": "validation AUROC with the disc at the training position; ties: smaller alpha, then smaller C", "E0, R0": "mean of the validation AUROC with the disc inside and outside; ties: smaller C"}, "selection": S}); print("FROZEN", len(S), "selections")


def frozen():
    rel = (mw.RES / "choices.json").relative_to(ROOT); git("fetch", "-q", "origin", mw.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (ROOT / rel).read_bytes(), "choices.json is not the pushed copy"; c = json.load(open(ROOT / rel)); assert c["protocol_sha256"] == lc.sha_file(mw.DOC / "PROTOCOL.md") and all(lc.sha_file(ROOT / p) == h for p, h in c["code_sha256"].items()) and c["inputs_sha256"] == inputs(), "code, protocol or inputs changed after the freeze"; return c


# ------------------------------------------------------------------ scoring, once per part
def score(part):
    mk = mw.RES / f"scored/part{part}.started"; o = RAW / f"part{part}.csv.gz"; assert part in ("1", "2") and not mk.exists() and not o.exists(), "already started once; not scored again"; ch = frozen(); m = mods(); J = []
    for s in SETS:
        for k in Q.SPLITS[s]:
            for n, c in ch["selection"][f"{part}|{s}|{k}"]["choices"].items():
                if c["status"] == "ok": f = HEADS / f"{s}_{k}_{n}.npz"; assert lc.sha_file(f) == c["head_sha256"]; J.append((s, k, n, dict(np.load(f))))
    assert J; A77.start(mk); T = []; memo = (None, None, None)
    for s, k, n, P in J:
        if memo[0] != (s, k): R = Q.full(m, s, k); R = R if part == "1" else head_rows(R, s); memo = ((s, k), R, mw.View(s, "whole") if part == "1" else m.St.a8_sets(s, raw=[R])[0])
        _, R, Z = memo; T += test_view(m, Z, R, s, k, n, next(v for v in POS if n.endswith(SHORT[v])), P) if part == "1" else test_whole(m, Z, R, s, k, n, T0NAME + {"E0": ", artifact labels erased", "R0": ", weighted images"}[n], P)
    d = pd.concat(T, ignore_index=True); assert np.isfinite(d.score).all(); d.to_csv(o.with_name("tmp_" + o.name), index=False); os.replace(o.with_name("tmp_" + o.name), o); print("SCORED part", part, len(d), "rows", lc.sha_file(o), flush=True)


# ------------------------------------------------------------------ visible discs (label-free, before the scores)
def visible():
    """A74's rule (lc_visible.visible_share): share of the disc's bounding box inside the encoder's crop, for every test image that carries the disc; kept: at least half at both positions."""
    m = mods(); import lc_visible as LV, common as C; o = mw.PRIV / "visible.csv"; assert not o.exists(); T = []; src = {"BCN20000": lambda i: C.IMG / i, "PAD": None, "HAM10000": None}
    sys.path[:0] = [str(lc.REP / "p27_padufes")]; import evaluate as P27; ham = Path("/workspace/data/p1_dermfmzero/lp/linear_probe/HAM-official-7-lp/images")
    for s in SETS:
        t = pd.read_csv(C.FE / "disc_table.csv" if s == "BCN20000" else cm.PRIV / s / "table.csv", dtype={"image": str}).set_index("image"); ids, mark = set(), set()
        for k in Q.SPLITS[s]: R = Q.full(m, s, k); i = np.asarray(R["ids"])[R["te"]].astype(str); ids |= set(i); mark |= set(i[np.asarray(R["pres_te"], bool)])
        for i in sorted(ids):
            r = {"set": s, "image": i, "marked": i in mark}
            if r["marked"]: q = t.loc[i]; h, w = P27.load(i).shape[:2] if s == "PAD" else Image.open((C.IMG if s == "BCN20000" else ham) / i).size[::-1]; r.update(inside=LV.visible_share(q.ix, q.iy, h, w), outside=LV.visible_share(q.ox, q.oy, h, w))
            T.append(r)
    d = pd.DataFrame(T); d["keep"] = ~d.marked | ((d.inside >= LV.MIN_SHARE) & (d.outside >= LV.MIN_SHARE)); d.to_csv(o, index=False); r = {}
    for s, g in d.groupby("set", sort=False): q = g[g.marked]; r[s] = {"test images": len(g), "marked": len(q), "disc at least half visible, inside": float((q.inside >= .5).mean()), "disc at least half visible, outside": float((q.outside >= .5).mean()), "at both positions": float(q.keep.mean()), "marked images kept": int(q.keep.sum()), "images kept": int(g.keep.sum())}
    save(mw.RES / "visible.json", r); print(json.dumps(r, indent=1))


# ------------------------------------------------------------------ committed predictions
def t4():
    """A84's committed rows of T4 (the refit at the recorded setting, on the same images)."""
    M = json.load(open(cm.PRED / "manifest.json"))["files"]; o = {}
    for s in SETS: f = f"part3_{NAMES[s]}.csv.gz"; assert fo.sha(cm.PRED / f) == M[f]["sha256"]; d = pd.read_csv(cm.PRED / f, dtype={"image": str}, float_precision="round_trip"); o[s] = d[d.model == "T4"].reset_index(drop=True)
    return o


def publish():
    m = mods(); import common as C, cm_score as CS; df = C.load_df(); bcn = dict(zip(df.image.astype(str), df.isic_id.astype(str))); stem = lambda q: q.str.replace(r"\.\w+$", "", regex=True); vis = pd.read_csv(mw.PRIV / "visible.csv", dtype={"image": str}); T4 = t4(); a1 = old_rows("a1"); h = a1.set == "HAM10000"; D = pd.concat([a1[~h], saved_ham(a1[h]), old_rows("t0"), read("part1"), read("part2")], ignore_index=True); M = {"script": CODE[1], "files": {}, "groups": "the numbers of A84's committed files"}
    for s, d in D.groupby("set", sort=False):
        v = d[d.model.str.match(r"[AB]1-") & d.image.isin(set(vis.image[(vis.set == s) & vis.keep])) & np.array([t == COND["inside" if n.endswith("-in") else "outside"] for n, t in zip(d.model, d.test_condition)])]; d = pd.concat([d, v.assign(test_condition=v.test_condition + VISIBLE)], ignore_index=True)
        d = d.assign(image=d.image.map(bcn)) if s == "BCN20000" else CS.number_images(d, None) if s == "PAD" else d; d["image"] = stem(d.image); assert d.image.notna().all(); g = T4[s].drop_duplicates(["split", "image"]).set_index(["split", "image"]); q = g.loc[list(zip(d.split, d.image))]; assert (q.label.to_numpy() == d.label.to_numpy()).all(), "labels differ from A84's file"
        a = pd.DataFrame({"g": d.group.to_numpy(), "n": q.group.to_numpy()}).drop_duplicates(); assert a.g.is_unique and a.n.is_unique, "groups differ from A84's file"; d = d.assign(group=q.group.to_numpy().astype(int), study="A86")[["image", "study", "split", "model", "train_condition", "test_condition", "label", "score", "group"]]; CS.check(d, s == "PAD"); f = f"{NAMES[s]}.csv.gz"; z = fo.write_gz(d, mw.PRED / f)
        M["files"][f] = {"rows": len(d), "images": int(d.image.nunique()), "columns": list(d.columns), "sha256": z, "bytes": (mw.PRED / f).stat().st_size}; print("PUBLISHED", f, M["files"][f])
    (mw.PRED / "manifest.json").write_text(json.dumps(M, indent=1))


# ------------------------------------------------------------------ results from committed files only
def compute_set(s):
    boot = mods().boot; f = f"{NAMES[s]}.csv.gz"; assert fo.sha(mw.PRED / f) == json.load(open(mw.PRED / "manifest.json"))["files"][f]["sha256"]; d = pd.read_csv(mw.PRED / f, dtype={"image": str}, float_precision="round_trip"); R = mw.part1(boot, s, d) + mw.part2(boot, s, pd.concat([d[~d.model.str.match(r"[AB]1-")], t4()[s]], ignore_index=True)); print("done", s, flush=True); return R


def compute():
    """One process per data set (forked before any thread pool starts); rows in the order of SETS."""
    import multiprocessing as mp
    with mp.get_context("fork").Pool(len(SETS)) as p: return [r for q in p.map(compute_set, SETS, chunksize=1) for r in q]


def write(out):
    R = compute(); out.mkdir(parents=True, exist_ok=True); d = pd.DataFrame(R); d[d.kind != "per split"].dropna(axis=1, how="all").to_csv(out / "results.csv", index=False); d[d.kind == "per split"].dropna(axis=1, how="all").to_csv(out / "per_split.csv", index=False); save(out / "verdict.json", {"primary": [r for r in R if r["kind"] == "primary"], **mw.overall(R)}); return R


def stats(): assert not (mw.RES / "results.csv").exists(); write(mw.RES); print("STATS_DONE"); print((mw.RES / "verdict.json").read_text())


def verify():
    import tempfile
    with tempfile.TemporaryDirectory() as t: write(Path(t)); assert all((Path(t) / f).read_bytes() == (mw.RES / f).read_bytes() for f in ("results.csv", "per_split.csv", "verdict.json")), "differs"
    print("IDENTICAL results.csv, per_split.csv, verdict.json")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])

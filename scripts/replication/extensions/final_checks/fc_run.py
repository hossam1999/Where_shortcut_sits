"""A83, all steps (CPU, float64, 4 threads per process, CUDA hidden, except feats).
    python fc_run.py inventory               every reused file by hash; committed numbers of A74, A79, A75, A77 reproduced from results/predictions/ -> inventory.json
    python fc_run.py feats | featcheck       Part 1: PanDerm-L, 8 views, view "whole", HIBA clean / inside / outside (GPU); hashes -> features.json
    python fc_run.py weights                 Part 4: age, sex, site; raking; balance rule -> balance.csv, balance_rule.json (no score, no fit)
    python fc_run.py select 1 <fold> | 2 <link> <seed> | 3 <2018|2019> <split> | 4 <PD|DL|DINO> <fold> <inside|outside>      training and validation rows only
    python fc_run.py freeze                  choices.json (commit and push it next)
    python fc_run.py score 1|2|3|4           each part once, behind a start marker, only if the pushed choices.json is identical
    python fc_run.py publish                 results/predictions/A83_final_checks (A80's columns)
    python fc_run.py stats 1|2|3|4 | verify 1|2|3|4        from the committed predictions (Part 4 also needs the private weights)
    python fc_run.py draws4                  Part 4 checked from the committed bootstrap draws"""
import os, sys
STAGE = sys.argv[1] if __name__ == "__main__" else ""
if STAGE != "feats": os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fc as L; lc, H, N, el, fo = L.lc, L.H, L.N, L.el, L.fo; import n19_run as A77, n19_stats
if STAGE == "feats": os.environ.pop("CUDA_VISIBLE_DEVICES")                 # n19_run hides the GPU when it is imported
X = "scripts/replication/extensions/"; HERE = (X + "final_checks/fc.py", X + "final_checks/fc_run.py"); META = L.PRIV / "meta/ISIC_metadata.parquet"
REUSED = tuple(X + p for p in ("loc_confirm/lc.py", "encoder_location/el.py", "hair_location/hl.py", "hair_location/hl_run.py", "natural19/n19.py", "natural19/n19_run.py", "cpt/cp_score.py", "a7_a8_pad/core.py", "a7_a8_pad/stages.py", "final_outputs/fo.py")) + tuple("scripts/replication/" + p for p in ("final/ablate.py", "final/vf.py", "v11/probe.py", "v7l_p1/boot.py", "v7l_p1/common.py", "v8/v8feats.py", "arm_v3/armv3.py")) + ("scripts/extensions/multiclass_final/t4_kit/bench.py", "src/wtss/synthetic.py", "src/wtss/stats.py")
T2018 = [("2018", k) for k in range(1, 6)]; T2019 = [("2019", k) for k in range(1, 6)]; git = A77.git; plain = n19_stats.plain; HAIR = [(k, t) for k in range(5) for t in H.POSITIONS]


def save(p, o): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(plain(o), indent=1, default=str))


def mods(): m = lc.cpu_mods(); m.torch.set_num_threads(4); return m


# ------------------------------------------------------------------ step 1: inventory
def reused_features():
    """{file: sha256} of the frozen features this study reads, compared with the hashes frozen by A74, A77, A79, A81."""
    a = json.load(open(el.A74C))["datasets"]["HIBA"]["features_sha256"]; want = {el.HIBA / f: a[f] for f in (f"feats/HIBA_{v}_pd_masked.npy" for v in ("clean",) + lc.POS)}
    c = json.load(open(el.A79C))["inputs_sha256"]; want.update({p: c[str(p)] for v in ("clean", "masked") for p in H.FEATS[v]}); import hl_run as R; want[R.CBDF] = c["cbd224.npz"]
    for e in ("DL", "DINO"): f = json.load(open(el.RES / f"features_{e}.json"))["features_sha256"]; want.update({el.hair_file(e, v): f[f"pd/hair_{v}_{e}.npz"] for v in ("clean", "masked")})
    n = json.load(open(N.RES / "choices.json"))["inputs_sha256"]; want.update({N.PRIV / "pd/n19_clean.npz": n["pd/n19_clean.npz"], N.PRIV / "table.csv": n["table.csv"]}); out = {}
    for p, h in want.items():
        if lc.sha_file(p) != h: raise AssertionError(f"{p} differs from the frozen hash")
        out[str(p)] = h
    return out


def trap_files(): import hl_run as R; return {str(p): lc.sha_file(p) for k in range(1, 6) for p in [R.CBD / f"split{k}_{s}.csv" for s in ("train", "val", "test")] + [N.TRAPS / f"{s}_bias_1_{k}.csv" for s in ("train", "val", "test")]}


def inventory():
    i = {**el.inventory(), **reused_features()}; print("INVENTORY_OK", len(i), "files", flush=True); r = el.reproduce(); print("A74 (HIBA) and A79 interactions reproduced", flush=True); import fo_check as K; rows = K.A75() + K.A77() + K.A79(); assert all(q["equal"] for q in rows), [q for q in rows if not q["equal"]]
    save(L.RES / "inventory.json", {"utc": time.strftime("%F %H:%M", time.gmtime()), "reused_files_sha256": i, "trap_set_files_sha256": trap_files(), "reproduced": {"A74 HIBA": r["HIBA"], "A79 hair": r["hair"], "A75, A77, A79": rows}}); print("REPRODUCED", len(rows) + 10, "numbers; largest difference", max(abs(q["difference"]) for q in rows), flush=True)


# ------------------------------------------------------------------ step 3: whole-image features of Part 1
def feats():
    import el_prep as Q; torch, V, F17, armv3, P27 = Q.gpu(); el.inventory(); names, Md, disc, _, _ = Q.make_inputs(P27, armv3); V.OUT = L.PRIV / "feats"; V.OUT.mkdir(parents=True, exist_ok=True)
    for v in ("clean",) + lc.POS: pd.DataFrame({"name": names}).to_csv(V.OUT / f"HIBA_{v}_names.csv", index=False); V.run(None, "pd", ["whole"], names=names, loader=disc(v), M=Md, tag=f"HIBA_{v}"); torch.cuda.empty_cache()
    pool, tf = V.encoder("pd"); from PIL import Image; x = torch.stack([tf(Image.fromarray(disc("inside")(n))) for n in names[:4]]).cuda()
    with torch.inference_mode(): z = torch.stack([pool(T(x)) for T in armv3.D4]).float().mean(0).cpu().numpy()
    d = float(np.abs(z - np.load(L.whole_file("inside"))[:4]).max() / np.abs(z).max()); assert d < 5e-3, d; print("FEATS_DONE; first four images recomputed view by view, largest relative difference", d, flush=True)


def featcheck():
    F = L.whole_feats(); ma = np.load(el.HIBA / "feats/HIBA_clean_pd_masked.npy"); ch = {v: int((np.abs(F.M["clean"].astype(float) - F.M[v]).max(1) > 0).sum()) for v in lc.POS}; same = int((np.abs(F.M["clean"].astype(float) - ma).max(1) == 0).sum()); assert all(np.isfinite(F.M[v]).all() for v in F.M)
    s = pd.read_csv(el.HIBA / "visible_subset.csv", dtype={"image": str}); assert (s.image == F.d.image).all()
    for v, c in (("inside", "vis_in"), ("outside", "vis_out")): assert ((np.abs(F.M["clean"].astype(float) - F.M[v]).max(1) > 0) == (s[c] > 0).to_numpy()).all(), "a feature changed without a visible disc, or the reverse"
    save(L.RES / "features.json", {"recipe": "v8feats.run, encoder pd (PanDerm-L), view whole, 8 dihedral views, class token and mean patch token over the last four layers", "images": len(F.y), "changed_by_the_disc": ch, "unchanged_because_the_crop_removes_the_whole_disc": {v: len(F.y) - n for v, n in ch.items()}, "images_whose_whole_view_equals_the_masked_view": same, "features_sha256": L.whole_hashes()}); print((L.RES / "features.json").read_text())


# ------------------------------------------------------------------ Part 4: weights and balance rule
def weight_table(): w = pd.read_csv(L.PRIV / "weights.csv", dtype={"image": str}, float_precision="round_trip"); return {q: g.set_index("image").w for q, g in w.groupby(["fold", "set"], sort=False)}


def weights():
    o = L.PRIV / "weights.csv"; assert not o.exists(); sys.path.append("/workspace/envs/pdf_tools"); E = H.load_design(); E = {(k, s): e for (q, k, s), e in E.items() if q == "main" and s != "clean"}; ids = sorted({i for e in E.values() for i in e.image}); import pyarrow.parquet as pq; meta = pd.DataFrame(pq.read_table(META, columns=["isic_id", "age_approx", "sex", "anatom_site_1"]).to_pydict()); demo = L.demographics(meta[meta.isic_id.isin(set(ids))], ids); W, B, T, S = [], [], {}, {}
    for (k, s), e in E.items():
        x = L.covariates(e, demo); w, info = L.balance_weights(e, x); d = L.differences(e, x, w); T[(k, s)] = (e, w, d); W.append(pd.DataFrame({"fold": k, "set": s, "image": e.image, "w": w})); S[f"{k}_{s}"] = {"images": len(e), "melanoma": int(e.y.sum()), "effective_images": L.ess(w), "smallest_weight": w.min(), "largest_weight": w.max(), "groups": info}
        B.append(d.groupby(["y", "variable"]).agg(largest_before=("before", lambda v: v.abs().max()), largest_after=("after", lambda v: v.abs().max())).reset_index().assign(fold=k, set=s))
        for q in (0, 1): assert np.isclose(np.average(e.a[e.y == q], weights=w[(e.y == q).to_numpy()]), e.a[e.y == q].mean()), "a hair rate changed"
    rule = {k: L.balance_rule({s: T[(k, s)] for s in (f"{v}_{t}" for v in ("train", "rev") for t in H.POSITIONS)}) for k in range(5)}; failed = [k for k, v in rule.items() if v]; pd.concat(W).to_csv(o, index=False); b = pd.concat(B)[["fold", "set", "y", "variable", "largest_before", "largest_after"]]; L.RES.mkdir(parents=True, exist_ok=True); b.to_csv(L.RES / "balance.csv", index=False)
    save(L.RES / "balance_rule.json", {"metadata_sha256": lc.sha_file(META), "limits": {"largest absolute standardised difference": L.BAL_MAX, "effective sample size, share of images": L.ESS_MIN, "melanomas": 20}, "failed_folds": failed, "reasons": rule, "sets": S, "weights_sha256": lc.sha_file(o)}); print("WEIGHTS_DONE failed folds:", failed); [print(k, v) for k, v in rule.items()]; print(b.groupby(["set", "y", "variable"])[["largest_before", "largest_after"]].max().unstack().round(2).to_string())


# ------------------------------------------------------------------ step 4: selection
def sel_file(*t): return L.PRIV / ("select/" + "_".join(map(str, t)) + ".json")


def head_file(n): return L.PRIV / f"heads/{n}.npz"


def keep_head(m, n, h, V):
    f = head_file(n); f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, **N.pack(h, lambda q: q)); assert np.array_equal(N.predict(m, dict(np.load(f)), V), h.predict_proba(V)[:, 1]), "the packed classifier differs"; return lc.sha_file(f)


def same_as(m, frozen, B, y, C):
    """Equal weights at the frozen C give the earlier study's classifier back, bit for bit."""
    h = m.X.PairHead(C); h.stats, x = m.St._feat(B); L.solve(m, h, x, y, np.ones(len(y))); assert np.array_equal(h.W, frozen["W"]) and np.array_equal(np.stack([s[0] for s in h.stats]), frozen["mu_std"]), "equal weights do not give the frozen classifier back"; return True


def select_discs(m, F, folds, names):
    c, g = {}, {}
    for k in folds:
        for v, n in zip(lc.POS, names): r = lc.select_a1(m, F, k, v); c[f"{k}_{n}"], g[f"{k}_{n}"] = r
    return c, g


def disc_table(): _, d = el.hiba_table(); return d


def part2_feats(link, seed):
    d = disc_table(); M = {v: np.load(el.HIBA / f"feats/HIBA_{v}_pd_masked.npy") for v in ("clean",) + lc.POS}; F = L.link_feats(M, d, int(link), int(seed))
    if (int(link), int(seed)) == (90, 0): assert (F.corr == d.pres_corr.to_numpy(bool)).all() and (F.rev == d.pres_rev.to_numpy(bool)).all(), "seed 0 at 90/10 is not A74's assignment"
    return F


def trap_raw(m, bench, k):
    """(rows of A75 / A77 without test rows, hair label of the validation images, the frozen N0 classifier and its choice)"""
    k = int(k)
    if bench == "2018":
        import hl_run as R; q = R.cbd_raw(m, k); v = pd.read_csv(R.CBD / f"split{k}_val.csv"); h = dict(zip(v.image.map(lambda i: Path(i).stem), v.hair > .5)); s = f"cbd_split{k}"; c = json.load(open(el.A79C))["sets"][s]; f = R.HEADS / f"{s}_N0.npz"; ids = c["originals"]["N0"]["training_ids_sha256"]
    else:
        D = N.split_set("1", k); T = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); q = N.raw_split(D, N.Store.load(("clean",)), set(T.image[T.feasible]), N.name("1", k)); v = pd.read_csv(N.TRAPS / f"val_bias_1_{k}.csv"); h = dict(zip(N.plain(v.image), v.hair > N.THR)); s = N.name("1", k); c = json.load(open(N.RES / "choices.json"))["sets"][s]; f = A77.HEADS / f"{s}_N0.npz"; ids = c["training_ids_sha256"]; assert not set(q["ids"]) & set(D["test"].image)
    c = c["choices"]["N0"]; assert lc.sha_file(f) == c["head_sha256"]; got = np.asarray(q["ids"])[q["tr"]]; assert not isinstance(ids, str) or lc.sha_text(got) == ids, "training images differ"; return q, np.array([h[i] for i in np.asarray(q["ids"])[q["va"]]], int), dict(np.load(f)), c


def select(part, *a):
    t0 = time.time(); o = sel_file(part, *a); assert not o.exists() and not (L.RES / "choices.json").exists(); m = mods(); out = {"part": part, "task": a}
    if part == "1": assert json.load(open(L.RES / "features.json"))["features_sha256"] == L.whole_hashes(); ch, grid = select_discs(m, L.whole_feats(), [int(a[0])], ("B1-in", "B1-out"))
    elif part == "2":
        ch, grid = select_discs(m, part2_feats(*a), range(5), ("A1-in", "A1-out"))
        if a == ("90", "0"):
            for f in json.load(open(el.A74C))["datasets"]["HIBA"]["folds"]:
                for n in ("A1-in", "A1-out"): assert {q: ch[f"{f['fold']}_{n}"][q] for q in ("alpha", "C", "weights_sha1")} == {q: f["choices"][n][q] for q in ("alpha", "C", "weights_sha1")}, "90/10, seed 0 does not give A74's classifier"
            out["equals_A74"] = True
    elif part == "3":
        R, hv, n0, c0 = trap_raw(m, *a); B, V, ytr = R["clean"](R["tr"]), R["clean"](R["va"]), R["y"][R["tr"]]; out["equal_weights_give_N0"] = same_as(m, n0, B, ytr, c0["C"]); del B; ch, grid = {}, {}; out["groups"] = {"training": np.bincount(L.four(ytr, R["nat"][R["tr"]][:, 1]), minlength=4).tolist(), "validation": np.bincount(L.four(R["y"][R["va"]], hv), minlength=4).tolist()}
        for n in L.BASELINES:
            try:
                c, g, h = L.fit_baseline(m, n, R, hv, n0)
                if h is not None: c["head_sha256"] = keep_head(m, f"3_{a[0]}_{a[1]}_{n}", h, V)
            except ValueError as e: c, g = {"C": None, "status": f"failed: {e}"}, {}
            ch[n], grid[n] = c, g; print("BASELINE", *a, n, {q: c.get(q) for q in ("C", "val_auroc", "status", "n_failed_candidates", "weights", "images_per_group", "dro_group_weights")}, f"{time.time() - t0:.0f}s", flush=True)
    else:
        enc, k, t = a[0], int(a[1]), a[2]; w = weight_table(); e = el.main_design(); e = e[e.fold == k]; tr, va = (e[e.set == f"{s}_{t}"].reset_index(drop=True) for s in ("train", "val")); st = L.hair_store(enc, set(tr.image) | set(va.image)); ch, grid = {}, {}; sw, wv = w[(k, f"train_{t}")].loc[tr.image].to_numpy(), w[(k, f"val_{t}")].loc[va.image].to_numpy()
        for n in el.ARMS:
            R = H.raw(tr, va, st, "a83", view="masked" if n[0] == "M" else "clean"); B, V = R["clean"](R["tr"]), R["clean"](R["va"]); y = R["y"]
            if enc == "PD": import hl_run as A79; q = json.load(open(el.A79C))["sets"][f"main_{k}_{t}"]["choices"][n]; f = A79.HEADS / f"main_{k}_{t}_{n}.npz"; assert lc.sha_file(f) == q["head_sha256"]; out[f"equal_weights_give_{n}"] = same_as(m, dict(np.load(f)), B, y[R["tr"]], q["C"])
            ch[n], grid[n], h = L.select_weighted(m, B, y[R["tr"]], sw, V, y[R["va"]], wv)
            if h is not None: ch[n]["head_sha256"] = keep_head(m, f"4_{enc}_{k}_{t}_{n}", h, V)
    save(o, {**out, "choices": ch, "grid": grid, "seconds": round(time.time() - t0)}); print("SELECT_DONE", part, *a, {n: (c.get("alpha"), c["C"], round(c.get("val_auroc") or 0, 3), c["status"]) for n, c in list(ch.items())[:10]}, f"{time.time() - t0:.0f}s; peak {A77.peak():.1f} GB", flush=True)


TASKS = {"1": [(str(k),) for k in range(5)], "2": [(str(l), str(s)) for l in L.LINKS for s in L.SEEDS], "3": [(b, str(k)) for b, k in T2018 + T2019], "4": [(e, str(k), t) for e in L.ENCODERS for k, t in HAIR]}


def inputs(): return {**reused_features(), **trap_files(), **{f"A83 {k}": v for k, v in L.whole_hashes().items()}, "A83 weights.csv": lc.sha_file(L.PRIV / "weights.csv"), "visible_subset.csv": lc.sha_file(el.HIBA / "visible_subset.csv")}


def freeze():
    o = L.RES / "choices.json"; assert not o.exists() and not git("status", "--porcelain", "--", *HERE, *REUSED, str(L.DOC / "PROTOCOL.md")), "commit the code first"; S = {p: {"_".join(t): json.load(open(sel_file(p, *t))) for t in T} for p, T in TASKS.items()}; bad = {(p, t, n): c["status"] for p, q in S.items() for t, s in q.items() for n, c in s["choices"].items() if c["status"] != "ok"}; assert all(p == "3" for p, *_ in bad), bad
    save(o, {"study": "A83 FINALCHK-20261223-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(L.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(L.ROOT / c) for c in [*HERE, *REUSED]}, "reused_files_sha256": el.inventory(), "inputs_sha256": inputs(), "primary_interval": L.LEVEL, "failed_baselines": {" ".join(map(str, k)): v for k, v in bad.items()}, "balance_rule_failed_folds": json.load(open(L.RES / "balance_rule.json"))["failed_folds"], "grids": {"A1, B1": {"alpha": lc.ALPHAS, "C": lc.CS}, "others": {"C": L.CS}}, "selection": S}); print("FROZEN", lc.sha_file(o), "failed baselines:", bad)


# ------------------------------------------------------------------ scoring, once per part
def frozen():
    rel = (L.RES / "choices.json").relative_to(L.ROOT); git("fetch", "-q", "origin", L.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (L.ROOT / rel).read_bytes(), "choices.json is not the pushed copy"; ch = json.load(open(L.ROOT / rel))
    assert ch["protocol_sha256"] == lc.sha_file(L.DOC / "PROTOCOL.md") and all(lc.sha_file(L.ROOT / c) == h for c, h in ch["code_sha256"].items()) and ch["reused_files_sha256"] == el.inventory() and ch["inputs_sha256"] == inputs(), "code, protocol or inputs changed after the freeze"; return ch["selection"]


def raw_file(part): return L.PRIV / f"scores/part{part}.csv.gz"


def refit(m, F, ch):
    out = {}
    for n, c in ch.items(): k, a = n.split("_"); h = lc.fit_a1(m, F, int(k), "inside" if a.endswith("in") else "outside", c["alpha"], c["C"]); assert lc.sha_array(h.m.weights) == c["weights_sha1"], f"{n}: refit differs"; out[(int(k), a)] = h
    return out


def disc_scores(F, G, versions):
    out = []
    for (k, a), h in G.items(): te = lc.split_rows(F.fold, k)["test"]; out += [pd.DataFrame({"fold": k, "model": a, "version": v, "image": F.ids[te], "score": h.predict_proba(F.masked(v, te, F.rev[te]))[:, 1]}) for v in versions]
    return pd.concat(out)


def score(part):
    mk = L.RES / f"scored/part{part}.started"; o = raw_file(part); assert not mk.exists() and not o.exists(), "already started once; not scored again"; S = frozen()[part]; m = mods()
    if part == "1": F = L.whole_feats(); G = {}; [G.update(refit(m, F, s["choices"])) for s in S.values()]; A77.start(mk); P = disc_scores(F, G, ("outside", "inside", "clean"))
    elif part == "2":
        J = {t: (F, refit(m, F, s["choices"])) for t, s in S.items() for F in [part2_feats(*t.split("_"))]}; A77.start(mk); P = pd.concat([disc_scores(F, G, ("outside", "inside")).assign(link=int(t.split("_")[0]), seed=int(t.split("_")[1])) for t, (F, G) in J.items()])
    else:
        Q = {}
        for t, s in S.items():
            for n, c in s["choices"].items():
                if c["status"] == "ok": f = head_file(f"{part}_{t}_{n}"); assert lc.sha_file(f) == c["head_sha256"]; Q[(t, n)] = dict(np.load(f))
        A77.start(mk); out = []
        if part == "3":
            b = {"2018": base3("2018"), "2019": base3("2019")}; import hl_run as R; z = np.load(R.CBDF); st = {"2018": N.Store({"clean": (z["keys"].astype(str), z["F"])}), "2019": N.Store.load(("clean",))}
            for (t, n), w in Q.items(): y, k = t.split("_"); im = b[y][(b[y].model == "N0") & (b[y].split == int(k))].image.tolist(); out.append(pd.DataFrame({"benchmark": y, "split": int(k), "model": n, "image": im, "score": N.predict(m, w, st[y].w("clean", im))}))
        else:
            e = el.main_design(); e = e[e.set.isin(H.TEST_SETS) & (e.set != "clean")]
            for enc in L.ENCODERS:
                st = L.hair_store(enc, set(e.image))
                for (t, n), w in Q.items():
                    if t.split("_")[0] == enc: k, p = int(t.split("_")[1]), t.split("_")[2]; im = sorted(set(e.image[e.fold == k])); out.append(pd.DataFrame({"encoder": enc, "fold": k, "trained": p, "model": n, "image": im, "score": N.predict(m, w, st.w("masked" if n == "M0" else "clean", im))}))
        P = pd.concat(out)
    assert np.isfinite(P.score).all(); o.parent.mkdir(parents=True, exist_ok=True); t = o.with_name("tmp_" + o.name); P.to_csv(t, index=False); os.replace(t, o); print("SCORED part", part, len(P), "rows", lc.sha_file(o), flush=True)


# ------------------------------------------------------------------ committed predictions
def committed(f):
    p = fo.PRED / f; assert fo.sha(p) == json.load(open(fo.PRED / "manifest.json"))["files"][f]["sha256"]; return fo.check_table(pd.read_csv(p, dtype={"image": str}, float_precision="round_trip"))


def base3(b):
    """Committed rows of N0, N1 and T4 on the five reversed test sets."""
    if b == "2018": a = committed("A79_hair_location/part_b_isic2018_traps.csv.gz"); t = committed("A75_cpt/isic2018_traps.csv.gz"); return pd.concat([a, t[t.model == "T4"]], ignore_index=True)
    d = committed("A77_natural19/isic2019_traps.csv.gz"); return d[(d.train_condition == "bias 1") & d.test_condition.str.startswith("reversed") & d.model.isin(["N0", "N1", "T4"])].reset_index(drop=True)


FILES = {"1": ("part1_hiba_whole_image.csv.gz",), "2": ("part2_hiba_links.csv.gz",), "3": ("part3_isic2018_traps.csv.gz", "part3_isic2019_traps.csv.gz"), "4": tuple(f"part4_hair_{e}.csv.gz" for e in L.ENCODERS)}


def join(b, P, on): m = b.drop(columns="score").merge(P[on + ["score"]], on=on, how="left", validate="many_to_one"); assert len(m) == len(b) and m.score.notna().all(); m["study"] = "A83"; return m


def publish():
    raw = {p: pd.read_csv(raw_file(p), dtype={"image": str, "benchmark": str}, float_precision="round_trip") for p in FILES}; stem = lambda s: s.str.replace(r"\.\w+$", "", regex=True); out = {}; b = el.base("HIBA"); c = list(b.columns); keep = L.visible()
    P = raw["1"]; P["image"] = stem(P.image); P["test_condition"] = P.version.map(el.INV); q = b.assign(model=b.model.str.replace("A1", "B1")); d = join(q, P, ["fold", "model", "test_condition", "image"])[c]; v = d[d.image.isin(keep)].assign(test_condition=lambda z: z.test_condition + ", visible disc subset"); out[FILES["1"][0]] = pd.concat([d, v])
    P = raw["2"]; P["image"] = stem(P.image); P["test_condition"] = P.version.map(el.INV); b2 = b[b.test_condition != "unmodified"]; out[FILES["2"][0]] = pd.concat([join(b2, P[(P.link == l) & (P.seed == s)], ["fold", "model", "test_condition", "image"])[c].assign(train_condition=lambda z: z.train_condition + f", link {l} to {100 - l}, assignment {s}") for l in L.LINKS for s in L.SEEDS])
    for y, f in zip(("2018", "2019"), FILES["3"]): P = raw["3"]; P = P[P.benchmark == y]; z = base3(y); z = z[z.model == "N0"]; out[f] = pd.concat([join(z.assign(model=n), P, ["split", "model", "image"])[list(z.columns)] for n in L.BASELINES if (P.model == n).any() and P[P.model == n].split.nunique() == 5])
    h = el.base("hair"); h = h[~h.test_condition.str.startswith("unmodified")]
    for e, f in zip(L.ENCODERS, FILES["4"]): P = raw["4"]; P = P[P.encoder == e].assign(train_condition=lambda z: "hair " + z.trained); out[f] = join(h, P, ["fold", "model", "train_condition", "image"])[list(h.columns)]
    M = {"script": HERE[1], "files": {}}
    for f, d in out.items(): d = fo.check_table(d.dropna(axis=1, how="all").reset_index(drop=True)); s = fo.write_gz(d, L.PRED / f); M["files"][f] = {"rows": len(d), "images": int(d.image.nunique()), "columns": list(d.columns), "sha256": s, "bytes": (L.PRED / f).stat().st_size}; print("PUBLISHED", f, len(d), list(d.columns), M["files"][f]["bytes"])
    (L.PRED / "manifest.json").write_text(json.dumps(M, indent=1))


def load(f): p = L.PRED / f; assert fo.sha(p) == json.load(open(L.PRED / "manifest.json"))["files"][f]["sha256"]; return fo.check_table(pd.read_csv(p, dtype={"image": str}, float_precision="round_trip"))


# ------------------------------------------------------------------ analysis
def compute(part):
    if part == "1": boot = mods().boot; d = load(FILES["1"][0]); s = d.test_condition.str.endswith("visible disc subset"); keep = set(d.image[s]); R, F = L.part1(boot, pd.concat([el.base("HIBA"), d[~s]], ignore_index=True), keep)
    elif part == "2":
        boot = mods().boot; d = load(FILES["2"][0]); q = d.train_condition.str.extract(r"link (\d+) to \d+, assignment (\d+)").astype(int); R, F = L.part2(boot, {k: g.reset_index(drop=True) for k, g in d.groupby([q[0], q[1]], sort=False)})
    elif part == "3": R = []; F = []; [R.extend(f(pd.concat([base3(b), load(n)], ignore_index=True))) for b, n, f in (("2018", FILES["3"][0], L.part3_2018), ("2019", FILES["3"][1], L.part3_2019))]
    else:
        failed = json.load(open(L.RES / "balance_rule.json"))["failed_folds"]; R, F, D = L.part4({e: load(f) for e, f in zip(L.ENCODERS, FILES["4"])}, weight_table(), failed); p = L.RES / "part4_draws.npz"; D = {"|".join(k): v for k, v in D.items()}
        if not p.exists(): np.savez_compressed(p, **D)
        assert all(np.array_equal(v, D[k], equal_nan=True) for k, v in np.load(p).items())
    return plain({"rows": R, "per_fold": F})


def draws4():
    """Part 4 from the committed bootstrap draws alone (no weight per image is needed)."""
    Z = {tuple(k.split("|")): v for k, v in np.load(L.RES / "part4_draws.npz").items()}; S = json.load(open(L.RES / "stats_part4.json"))["rows"]
    for r in L.from_draws(Z): q = [x for x in S if x.get("encoder") == r["encoder"] and x["quantity"].replace("C5: ", "") == r["quantity"]]; assert len(q) == 1 and all(np.isclose(q[0][k], r[k], rtol=0, atol=1e-12) for k in r if k in q[0] and k not in ("encoder", "quantity")), r
    print("IDENTICAL Part 4 interactions, losses and contrasts from the committed draws")


def stats(part): o = L.RES / f"stats_part{part}.json"; assert not o.exists(); save(o, compute(part)); print("STATS_DONE", part); [print(json.dumps(r)) for r in json.load(open(o))["rows"] if r["kind"] == "primary"]


def verify(part): assert json.dumps(json.loads(json.dumps(compute(part))), sort_keys=True) == json.dumps(json.load(open(L.RES / f"stats_part{part}.json")), sort_keys=True), "differs"; print("IDENTICAL statistics, part", part)


if __name__ == "__main__": {"inventory": inventory, "feats": feats, "featcheck": featcheck, "weights": weights, "select": select, "freeze": freeze, "score": score, "publish": publish, "stats": stats, "draws4": draws4, "verify": verify}[STAGE](*sys.argv[2:])

"""A88, all steps (CPU, float64, CUDA hidden; the missing disc features come from lx_feats.py).
    python lx_run.py inventory                    every reused file and saved classifier against the hash its study froze
    python lx_run.py select 1 <link> <seed>       Part 1: B1-in and B1-out in the five folds of HIBA, training and validation rows only
    python lx_run.py select 4 <bench> <split> <arm>   Part 4: N1 or RW-all on all training images at C = 0.01, 0.03, 0.1 (nothing is chosen)
    python lx_run.py freeze                       choices.json (then commit and push)
    python lx_run.py score 1|3|4                  each part once, behind a start marker, only with the pushed choices.json
    python lx_run.py publish | stats | verify     per-image predictions; results from the committed predictions only; the same again and compared
LX_THREADS sets the threads of one process (default 4)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("MW_THREADS", "RT_THREADS", "CM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = os.environ.get("LX_THREADS", "4")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import lx; from lx import cm, fc, lc, mw, rt, N, Q, el, fo, ROOT, POS, COND, SHORT; import fc_run as A83, mw_run as A86, rt_run as A87
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = os.environ["MW_THREADS"]                # fc_run sets 4 when it is imported
A77 = A83.A77; git, save = A77.git, A83.save; SEL, HEADS, RAW = (lx.PRIV / q for q in ("select", "heads", "scores")); X = "scripts/replication/"; A83C, A86C, A87C = (ROOT / f"results/extensions/{s}/choices.json" for s in ("final_checks_20261223", "matched_whole_20261224", "retune_isic_20261224"))
CODE = [X + f"extensions/last_checks/{f}" for f in ("lx.py", "lx_run.py", "lx_feats.py", "lx_report.py")]; REUSED = sorted({X + f"extensions/{f}" for f in ("final_checks/fc.py", "final_checks/fc_run.py", "matched_whole/mw.py", "matched_whole/mw_run.py", "matched_whole/mw_feats.py", "retune_isic/rt.py", "retune_isic/rt_run.py", "combined_method/cm.py", "combined_method/cm_sets.py", "combined_method/cm_feats.py", "encoder_location/el.py", "loc_confirm/lc.py", "natural19/n19.py", "natural19/n19_run.py", "cpt/cp_score.py", "a7_a8_pad/core.py", "a7_a8_pad/stages.py")} | {X + f for f in ("final/ablate.py", "v11/probe.py", "v7l_p1/boot.py", "v8/v8feats.py")})
TASKS1 = [(l, s) for l in lx.LINKS for s in lx.SEEDS]; TASKS4 = [(b, k, a) for b in rt.ARMS for k in rt.SPLITS for a in lx.ARMS4]; key = lambda *t: "_".join(map(str, t)); load = lambda p: json.load(open(p))
FILES = {"1": ("part1_hiba_links_whole_image.csv.gz",), "3": tuple(f"part3_disc_without_a_link_{q}.csv.gz" for q in ("hiba", "bcn20000", "pad_ufes_20", "ham10000")), "4": ("part4_isic2018_traps_small_c.csv.gz", "part4_isic2019_traps_small_c.csv.gz", "part4_isic2019_unbiased.csv.gz")}


def mods(): m = lc.cpu_mods(); m.torch.set_num_threads(int(os.environ["MW_THREADS"])); return m


# ------------------------------------------------------------------ inventory: what is here, by hash
def hiba_files(): return {str(el.HIBA / "table.csv"): load(el.A74C)["datasets"]["HIBA"]["table_sha256"], **{str(el.HIBA / f"feats/HIBA_{v}_pd_masked.npy"): load(el.A74C)["datasets"]["HIBA"]["features_sha256"][f"feats/HIBA_{v}_pd_masked.npy"] for v in lx.VIEWS}, **{str(fc.PRIV / k): h for k, h in load(fc.RES / "features.json")["features_sha256"].items()}}


def heads86():
    """{file: frozen sha256} of A86's saved A1 (step 1) and B1 (Part 1) classifiers."""
    o = {}
    for s in mw.SETS:
        for k in Q.SPLITS[s]:
            for n in lx.CLF: a = load(mw.RES / "reproduction.json")["fits"][f"reproduce_a1_{s}_{k}"]["arms"][n] if n[0] == "A" else load(A86C)["selection"][f"1|{s}|{k}"]["choices"][n]; o[str(mw.PRIV / f"heads/{s}_{k}_{n}.npz")] = a["head_sha256"]
    return o


def heads87():
    """A87's three chosen classifiers of ISIC 2019, bias 1, split 1."""
    c = load(A87C)["selection"]; return {a: (str(rt.PRIV / f"heads/{q['head']}.npz"), q["head_sha256"], q["C"]) for a in rt.ARMS["2019"] for q in [c[f"2019|1|{a}"]["choice"]]}


def wanted():
    """{file: hash frozen by the study it comes from}."""
    return {**hiba_files(), **{str(mw.PRIV / "feats" / f): h for f, h in load(mw.RES / "features.json")["features_sha256"].items()}, str(mw.PRIV / "names.json"): load(A86C)["inputs_sha256"]["matched_whole/names.json"], **heads86(), **load(A87C)["inputs_sha256"], **{f: h for f, h, _ in heads87().values()}}


def inventory():
    W = wanted(); bad = {p: "missing" if not Path(p).exists() else "differs" for p, h in W.items() if not Path(p).exists() or lc.sha_file(p) != h}; o = {"utc": time.strftime("%F %H:%M", time.gmtime()), "files_equal_to_their_frozen_hash": {p: h for p, h in W.items() if p not in bad}, "missing_or_different": bad, "not_saved_and_refitted_at_the_recorded_setting": "A1 (A74) and B1 (A83) of HIBA, five folds each; the refit is compared with the recorded hash of the weights"}; save(lx.RES / "inventory.json", o); print("INVENTORY_DONE", len(W) - len(bad), "equal; missing or different:", bad)


# ------------------------------------------------------------------ Part 1: selection; Part 4: fits at fixed C
def whole(link, seed):
    """A83's whole-image features with A83's assignment for one link and seed."""
    d = A83.disc_table(); F = fc.link_feats(fc.whole_feats().M, d, link, seed)
    if (link, seed) == (90, 0): assert (F.corr == d.pres_corr.to_numpy(bool)).all() and (F.rev == d.pres_rev.to_numpy(bool)).all(), "seed 0 at 90/10 is not A74's assignment"
    return F


def b1_recorded(): return {n: c for k in range(lc.K_FOLDS) for n, c in load(A83C)["selection"]["1"][str(k)]["choices"].items()}


def same_choice(a, b): return all(a[q] == b[q] for q in ("alpha", "C", "weights_sha1"))


def select(part, *t):
    o = SEL / f"part{part}_{key(*t)}.json"; assert not o.exists() and not (lx.RES / "choices.json").exists(); t0 = time.time(); m = mods()
    if part == "1":
        l, s = map(int, t); assert (l, s) in TASKS1 and fc.whole_hashes() == load(fc.RES / "features.json")["features_sha256"]; rt.guard(); F = whole(l, s); c, g = A83.select_discs(m, F, range(lc.K_FOLDS), ("B1-in", "B1-out")); out = {"link": l, "assignment": s, "choices": c, "grid": g, "training_images_with_a_disc": {k: [int(F.corr[r][F.y[r] == q].sum()) for q in (0, 1)] for k in range(lc.K_FOLDS) for r in [lc.split_rows(F.fold, k)["train"]]}}
        if (l, s) == (90, 0): R = b1_recorded(); assert set(R) == set(c) and all(same_choice(c[n], R[n]) for n in c), "90/10, seed 0 does not give A83's B1"; out["equals_A83_B1"] = True
        bad = {n: q["status"] for n, q in c.items() if q["status"] != "ok"}
    else:
        b, k, a = t[0], int(t[1]), t[2]; assert (b, k, a) in TASKS4; import data as Dt; Dt.p16_data(); rt.guard(); R = rt.load(b, k); r = load(A87C)["selection"][f"{b}|{k}|{a}"]; assert lc.sha_text(R["ids"]) == r["training_ids_sha256"], "training images differ from A87's"; out = {"benchmark": rt.BENCH[b], "split": k, "arm": a, "training_images": len(R["ids"]), "fits": {}}; HEADS.mkdir(parents=True, exist_ok=True)
        for (_, c), (P, mf, n) in rt.refit(m, R, a, [(0.0, c) for c in lx.SMALL_C]).items():
            f = HEADS / f"{b}_{k}_{a}_{c:g}.npz"
            if mf is None: np.savez(f, **P)
            out["fits"][f"{c:g}"] = {"head": f.name, "head_sha256": None if mf else lc.sha_file(f), "failure": mf, "n_iter": n}
        bad = {c: q["failure"] for c, q in out["fits"].items() if q["failure"]}
    save(o, {**out, "failed": bad, "seconds": round(time.time() - t0)}); print("SELECT_DONE", part, *t, "failed:", bad, f"{time.time() - t0:.0f}s; peak {A77.peak():.1f} GB", flush=True)


# ------------------------------------------------------------------ freeze
def new_files(): return {str(p): lc.sha_file(p) for p in [lx.PRIV / "names.json"] + sorted((lx.PRIV / "feats").glob("*.npy"))}


def base_files(): return {f"results/predictions/{f}": fo.sha(fo.PRED / f) for f in ("A74_loc_confirm/HIBA.csv.gz", "A77_natural19/isic2019_traps.csv.gz", "A79_hair_location/part_b_isic2018_traps.csv.gz", "A83_final_checks/part1_hiba_whole_image.csv.gz", "A83_final_checks/part2_hiba_links.csv.gz", "A84_combined_method/part3_bcn20000.csv.gz", "A84_combined_method/part3_ham10000.csv.gz", "A84_combined_method/part3_pad_ufes_20.csv.gz", "A86_matched_whole/bcn20000.csv.gz", "A86_matched_whole/ham10000.csv.gz", "A86_matched_whole/pad_ufes_20.csv.gz", "A87_retune_isic/isic2018_traps.csv.gz", "A87_retune_isic/isic2019_traps.csv.gz")}


def inputs(): W = wanted(); assert all(lc.sha_file(p) == h for p, h in W.items()), "a reused file differs from its frozen hash"; f = new_files(); assert {Path(p).name: h for p, h in f.items() if p.endswith(".npy")} == load(lx.RES / "features.json")["features_sha256"]; return {**W, **f, **base_files()}


def small_heads(S): return {f"{b}|{k}|{a}|{c}": q for (b, k, a) in TASKS4 for c, q in S["4"][key(b, k, a)]["fits"].items() if not q["failure"]}


def freeze():
    o = lx.RES / "choices.json"; assert not o.exists() and not git("status", "--porcelain", "--", *CODE, *REUSED, str(lx.DOC / "PROTOCOL.md")), "commit the code first"; S = {"1": {key(*t): load(SEL / f"part1_{key(*t)}.json") for t in TASKS1}, "4": {key(*t): load(SEL / f"part4_{key(*t)}.json") for t in TASKS4}}; assert S["1"]["90_0"]["equals_A83_B1"]
    for q in small_heads(S).values(): assert lc.sha_file(HEADS / q["head"]) == q["head_sha256"]
    save(o, {"study": "A88 LASTCHK-20261224-v2", "frozen_utc": time.strftime("%F %H:%M:%S", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(lx.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(ROOT / c) for c in (*CODE, *REUSED)}, "inputs_sha256": inputs(), "assignment_of_part_3": load(lx.RES / "assignment.json"), "primary_interval": lx.LEVEL, "seed": lx.SEED,
             "rules": {"part 1": "A83's B1: validation AUROC with the disc at the training position; ties: smaller alpha, then smaller C", "part 3": "no choice: the saved classifiers", "part 4": "no choice: every C is reported; the classifiers of the unbiased test are A87's"}, "classifiers_of_the_unbiased_test": {a: {"C": c, "head_sha256": h} for a, (_, h, c) in heads87().items()}, "selection": S}); print("FROZEN", {p: len(q) for p, q in S.items()}, "failed:", {f"{p} {t}": r["failed"] for p, q in S.items() for t, r in q.items() if r["failed"]})


def frozen():
    r = (lx.RES / "choices.json").relative_to(ROOT); git("fetch", "-q", "origin", lx.BRANCH); assert git("show", f"FETCH_HEAD:{r}") == (ROOT / r).read_bytes(), "choices.json is not the pushed copy"; c = load(ROOT / r); assert c["protocol_sha256"] == lc.sha_file(lx.DOC / "PROTOCOL.md") and all(lc.sha_file(ROOT / p) == h for p, h in c["code_sha256"].items()) and c["inputs_sha256"] == inputs(), "code, protocol or inputs changed after the freeze"; return c["selection"]


# ------------------------------------------------------------------ scoring, once per part
def frame(R, k, model, trained, test, p, s, te): return pd.DataFrame({"set": s, "split": int(k), "model": model, "train_condition": trained, "test_condition": test, "image": np.asarray(R["ids"])[te].astype(str), "label": np.asarray(R["y"])[te].astype(int), "score": np.asarray(p, float)})


def score(part):
    mk = lx.RES / f"scored/part{part}.started"; o = RAW / f"part{part}.csv.gz"; assert part in FILES and not mk.exists() and not o.exists(), "already started once; not scored again"; S = frozen(); m = mods(); T = []
    if part == "1":
        J = [(l, s, F, A83.refit(m, F, {n: c for n, c in S["1"][key(l, s)]["choices"].items() if c["status"] == "ok"})) for l, s in TASKS1 for F in [whole(l, s)]]; A77.start(mk)
        for l, s, F, G in J:
            for (k, a), h in G.items(): te = lc.split_rows(F.fold, k)["test"]; v = "inside" if a.endswith("in") else "outside"; T.append(frame({"ids": F.ids, "y": F.y}, k, a, COND[v], COND[v], h.predict_proba(F.masked(v, te, F.rev[te]))[:, 1], "HIBA", te).assign(link=l, seed=s))
    elif part == "3":
        F = {"A": A83.part2_feats(90, 0), "B": whole(90, 0)}; c = {"A": {f"{f['fold']}_{n}": f["choices"][n] for f in load(el.A74C)["datasets"]["HIBA"]["folds"] for n in ("A1-in", "A1-out")}, "B": b1_recorded()}; H = {q: A83.refit(m, F[q], c[q]) for q in "AB"}; P = {p: dict(np.load(p)) for p in heads86()}; A77.start(mk)
        for q in "AB":
            for (k, a), h in H[q].items():
                te = lc.split_rows(F[q].fold, k)["test"]
                for v in POS: T.append(frame({"ids": F[q].ids, "y": F[q].y}, k, a, COND["inside" if a.endswith("in") else "outside"], lx.NOLINK[v], h.predict_proba(F[q].masked(v, te, lx.unlinked(F[q].ids[te])))[:, 1], "HIBA", te))
        for s in mw.SETS:
            V = {w: lx.View(s, w) for w in ("masked", "whole")}
            for k in Q.SPLITS[s]:
                R = Q.full(m, s, k); te = R["te"]; i = np.asarray(R["ids"])[te]; p = lx.unlinked(i)
                for a in lx.CLF:
                    for v in POS: T.append(frame(R, k, a, COND["inside" if a.endswith("in") else "outside"], lx.NOLINK[v], cm.predict(m, P[str(mw.PRIV / f"heads/{s}_{k}_{a}.npz")], [mw.one_view(V["masked" if a[0] == "A" else "whole"], i, p, v)[4]])[:, 1], s, te))
    else:
        J = small_heads(S); P = {q: dict(np.load(HEADS / r["head"])) for q, r in J.items()}; U = {a: dict(np.load(f)) for a, (f, _, _) in heads87().items()}; A77.start(mk)
        for b in rt.ARMS:
            d = A83.base3(b); d = d[d.model == "N0"]
            for k in rt.SPLITS:
                g = d[d.split == k]; W = A87.test_blocks(b, g.image.tolist(), False); T += [g[["image", "label"]].assign(set=b, split=k, model=f"{q.split('|')[2]}, C={q.split('|')[3]}", score=cm.predict(m, w, W)[:, 1]) for q, w in P.items() if q.startswith(f"{b}|{k}|")]
        g = unbiased_base(); W = A87.test_blocks("2019", g.image.tolist(), False); T += [g[["image", "label"]].assign(set="unbiased", split=1, model=a, score=cm.predict(m, w, W)[:, 1]) for a, w in U.items()]
    d = pd.concat(T, ignore_index=True); assert np.isfinite(d.score).all(); RAW.mkdir(parents=True, exist_ok=True); t = o.with_name("tmp_" + o.name); d.to_csv(t, index=False); os.replace(t, o); print("SCORED part", part, len(d), "rows", lc.sha_file(o), flush=True)


# ------------------------------------------------------------------ committed predictions
def unbiased_base(): d = A83.committed("A77_natural19/isic2019_traps.csv.gz"); return d[(d.model == "N0") & (d.train_condition == "bias 1") & (d.test_condition == "unbiased test")].reset_index(drop=True)


def with_groups(d, b, on):
    """Labels and anonymous group numbers of the committed rows b of the same images."""
    g = b.drop_duplicates(on)[on + ["label", "group"]]; q = d.merge(g, on=on, how="left", validate="many_to_one", suffixes=("", "_committed")); assert len(q) == len(d) and q.group.notna().all() and (q.label == q.label_committed).all(), "images or labels differ from the committed rows"; return q.assign(group=q.group.astype(int))


def publish():
    stem = lambda q: q.str.replace(r"\.\w+$", "", regex=True); rd = lambda p: pd.read_csv(RAW / f"part{p}.csv.gz", dtype={"image": str, "set": str}, float_precision="round_trip"); out = {}; ORDER = ["image", "study", "split", "fold", "model", "train_condition", "test_condition", "label", "score", "group"]; import cm_score as CS
    d = rd("1"); d["image"] = stem(d.image); d["train_condition"] += ", link " + d.link.astype(str) + " to " + (100 - d.link).astype(str) + ", assignment " + d.seed.astype(str); out[FILES["1"][0]] = with_groups(d.rename(columns={"split": "fold"}), el.base("HIBA"), ["fold", "image"]); d = rd("3")
    mods(); import common as C; b = C.load_df(); bcn = dict(zip(b.image.astype(str), b.isic_id.astype(str)))
    for s, f in zip(lx.SETS3, FILES["3"]):
        q = d[d.set == s]
        if s == "HIBA": out[f] = with_groups(q.assign(image=stem(q.image)).rename(columns={"split": "fold"}), el.base("HIBA"), ["fold", "image"]); continue
        q = q.assign(image=q.image.map(bcn)) if s == "BCN20000" else CS.number_images(q, None) if s == "PAD" else q; assert q.image.notna().all(); out[f] = with_groups(q.assign(image=stem(q.image)), a86(s), ["split", "image"])
    d = rd("4"); g = A83.base3("2019"); out[FILES["4"][0]] = d[d.set == "2018"].assign(train_condition="unmodified", test_condition="reversed test"); out[FILES["4"][1]] = with_groups(d[d.set == "2019"].assign(train_condition="bias 1", test_condition="reversed test of the same bias"), g[g.model == "N0"], ["split", "image"]); out[FILES["4"][2]] = with_groups(d[d.set == "unbiased"].assign(train_condition="bias 1, settings of A87", test_condition=lx.UNBIASED), unbiased_base(), ["split", "image"])
    M = {"script": CODE[1], "groups": "the numbers of the committed files of A74, A77 and A86", "files": {}}
    for f, d in out.items(): d = CS.check(d.assign(study="A88")[[c for c in ORDER if c in d or c == "study"]].reset_index(drop=True), "pad_ufes" in f); h = fo.write_gz(d, lx.PRED / f); M["files"][f] = {"rows": len(d), "images": int(d.image.nunique()), "columns": list(d.columns), "sha256": h, "bytes": (lx.PRED / f).stat().st_size}; print("PUBLISHED", f, M["files"][f])
    (lx.PRED / "manifest.json").write_text(json.dumps(M, indent=1))


# ------------------------------------------------------------------ results from committed files only
def read(d, f): p = d / f; assert fo.sha(p) == load(d / "manifest.json")["files"][f]["sha256"]; return pd.read_csv(p, dtype={"image": str}, float_precision="round_trip")


def a86(s): d = read(mw.PRED, f"{A86.NAMES[s]}.csv.gz"); return d[d.model.isin(lx.CLF) & ~d.test_condition.str.endswith(mw.VISIBLE)].reset_index(drop=True)


def compute(t):
    p, s = t; boot = mods().boot if p in "13" else None
    if p == "1":
        L = lambda d: d.assign(split=d.fold, link=d.train_condition.str.extract(r"link (\d+) to")[0].astype(int), seed=d.train_condition.str.extract(r"assignment (\d+)")[0].astype(int)); a = L(A83.load(A83.FILES["2"][0])); a = a[[c == COND["inside" if n.endswith("-in") else "outside"] for n, c in zip(a.model, a.test_condition)]]; r = lx.part1(boot, pd.concat([a, L(read(lx.PRED, FILES["1"][0]))], ignore_index=True))
    elif p == "3":
        d = read(lx.PRED, FILES["3"][lx.SETS3.index(s)])
        if s == "HIBA": b = A83.load(A83.FILES["1"][0]); d = pd.concat([el.base("HIBA"), b[~b.test_condition.str.endswith("visible disc subset")], d]).assign(split=lambda z: z.fold)
        else: d = pd.concat([a86(s), d])
        r = lx.part3(boot, s, d.reset_index(drop=True))
    elif s == "unbiased": r = lx.part4_unbiased(read(lx.PRED, FILES["4"][2])), []
    else:
        d = pd.concat([read(rt.PRED, A87.FILES[s]), read(lx.PRED, FILES["4"][("2018", "2019").index(s)])]); G = {(a.replace(", C=", " | C=") if ", C=" in a else f"{a} | new", k, 0): g for (a, k), g in d.groupby(["model", "split"], sort=False) if a == "N0" or ", C=" in a}; r = lx.part4_small(s, G); old = pd.read_csv(rt.RES / "results.csv"); old = old[(old.kind == "every C") & (old.benchmark == rt.BENCH[s])].set_index("quantity")
        for q in r[0]:
            if q["kind"] == "every C" and q["source"] == "A87": w = old.loc[q["quantity"].replace(", C = ", " | C=")]; assert all(abs(q[c] - w[c]) < 1e-12 for c in ("estimate", "lo95", "hi95")), "A87's value is not reproduced"
    print("done", *t, flush=True); return r


def write(out):
    import multiprocessing as mp
    T = [("4", "2019"), ("4", "2018"), ("3", "BCN20000"), ("1", ""), ("3", "HIBA"), ("3", "HAM10000"), ("3", "PAD"), ("4", "unbiased")]
    with mp.get_context("fork").Pool(4) as p: Z = dict(zip(T, p.map(compute, T, chunksize=1)))
    T = [("1", "")] + [("3", s) for s in lx.SETS3] + [("4", s) for s in ("2018", "2019", "unbiased")]; R, F = ([r for t in T for r in Z[t][i]] for i in (0, 1)); out.mkdir(parents=True, exist_ok=True); pd.DataFrame(R).to_csv(out / "results.csv", index=False); pd.DataFrame(F).to_csv(out / "per_split.csv", index=False); u = next(r for r in R if r["kind"] == "unbiased contrast"); save(out / "verdict.json", {"part 1": lx.verdict1(R), "unbiased test": u["wording"], "primary": [r for r in R if r["kind"] == "primary"], "unbiased contrast": u})


def stats(): assert not (lx.RES / "results.csv").exists(); write(lx.RES); print("STATS_DONE"); print((lx.RES / "verdict.json").read_text())


def verify():
    import tempfile
    with tempfile.TemporaryDirectory() as t: write(Path(t)); assert all((Path(t) / f).read_bytes() == (lx.RES / f).read_bytes() for f in ("results.csv", "per_split.csv", "verdict.json")), "differs"
    print("IDENTICAL results.csv, per_split.csv, verdict.json")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])

"""A84 steps 4 (freeze) to 6.
    python cm_score.py freeze                 the version by the rule, every setting and validation score, hashes -> choices.json (then commit, push)
    python cm_score.py score 1|2|3|4|5|6|7    one part, once, behind a start marker, only if the pushed choices.json is identical
    python cm_score.py publish                per-image predictions (A80's columns; test and validation) -> results/predictions/A84_combined_method
    python cm_score.py stats 1..7 | join      from the committed predictions only -> results.csv, per_split.csv
    python cm_score.py measures <name>        accuracy, balanced accuracy, sensitivity, specificity at 0.5 and at the validation threshold (A80's fo_binary code)"""
import os, sys
import cm_run as R; from cm_run import cm, Q, lc, N, H, L, ROOT, A83, A77, SEL, HEADS, name, mods, save, git
import json, time
from pathlib import Path
import numpy as np, pandas as pd
fo = cm.fo; RAW = cm.PRIV / "scores"; X = "scripts/replication/"; CODE = tuple(f"{X}extensions/combined_method/{p}" for p in ("cm.py", "cm_sets.py", "cm_run.py", "cm_score.py", "cm_feats.py"))
REUSED = A83.REUSED + tuple(X + p for p in ("extensions/final_checks/fc.py", "extensions/final_checks/fc_run.py", "extensions/final_outputs/fo_bcn.py", "extensions/final_outputs/fo_binary.py", "arm_v3/armv7.py", "final/pdfeat.py", "p27_padufes/evaluate.py"))
NINE = ("released", "rs0", "rs1", "rs2", "rs3", "rs4"); DISC = {"clean": "unmodified", "inside": "disc inside", "outside": "disc outside"}; THREE = "unmodified + disc inside + disc outside"; P3 = {"BCN20000": "bcn20000", "PAD": "pad_ufes_20", "HAM10000": "ham10000"}
FILES = {"1": ["part1_isic2018_traps"], "2": ["part2_isic2019_traps"], "3": [f"part3_{v}" for v in P3.values()], "4": ["part4_hiba"], "5": ["part5_hair"], "7": ["part7_isic2019_traps_bias09"]}; B, SEED3 = 10_000, 20261215


# ------------------------------------------------------------------ freeze
def sel(n): return json.load(open(SEL / f"{n}.json"))


def heads_for(v):
    """{(part, set, split, model): (head file name, its sha256)} of everything that will be scored."""
    o = {}; b = lambda s, k, a, r: (f"{name(s, k, a)}_{r}", sel(name(s, k, a))[f"choice_{r}"])
    for k in Q.SPLITS["ISIC2018"]: o[("1", "ISIC2018", k, "T5")] = b("ISIC2018", k, v, "balanced"); o[("1", "ISIC2018", k, "T4-bal")] = b("ISIC2018", k, "T4", "balanced")
    for k in Q.SPLITS["ISIC2019"]: o[("2", "ISIC2019", k, "T5")] = b("ISIC2019", k, v, "balanced"); o[("2", "ISIC2019", k, "T4-bal")] = b("ISIC2019", k, "T4", "balanced")
    for s in P3:
        for k in Q.SPLITS[s]:
            o[("3", s, k, "T5")] = b(s, k, v, "balanced")
            for a in ("T4", "T3"): o[("3", s, k, a)] = (f"refit_{s}_{k}_{a}", sel(f"refit_{s}_{k}")["arms"][a])
    for k in Q.SPLITS["HIBA"]: o[("4", "HIBA", k, "T5")] = b("HIBA", k, v, "balanced")
    for k in Q.SPLITS["hair"]: o[("5", "hair", k, "T5")] = b("hair", k, v, "balanced")
    for k in NINE: n = f"nine_{k}_{'erase' if cm.VERSIONS[v][1] else 'plain'}"; o[("6", "nine", k, "T5-9")] = (n, sel(n)["choice"])
    for k in Q.SPLITS["ISIC2019b09"]: o[("7", "ISIC2019b09", k, "T5")] = b("ISIC2019b09", k, v, "balanced"); o[("7", "ISIC2019b09", k, "T4")] = b("ISIC2019b09", k, "T4", "plain"); n = name("ISIC2019b09", k, "RW-all"); o[("7", "ISIC2019b09", k, "RW-all")] = (n, sel(n)["choice"])
    return o


def inputs(): i = json.load(open(cm.RES / "features.json"))["features"]; return {**{f"combined_method/{p}": q["sha256"] for p, q in i.items()}, **R.features_bcn(), **{str(p): lc.sha_file(p) for p in [N.PRIV / f"pd/n19_{v}.npz" for v in cm.VIEWS] + [cm.el.HIBA / f"pd/HIBA_{v}.npz" for v in cm.VIEWS] + [Q.D / f"final/pd/{q}.npz" for q in ("cbd224", "cbdloc_inside", "cbdloc_outside")] + sorted({p for v in cm.VIEWS for p in H.FEATS[v]}) + [H.PRIV / "design.csv", N.PRIV / "table.csv", cm.el.HIBA / "table.csv"]}}


def freeze():
    o = cm.RES / "choices.json"; assert not o.exists() and not git("status", "--porcelain", "--", *CODE, *REUSED, str(cm.DOC / "PROTOCOL.md")), "commit the code first"
    f = json.load(open(cm.RES / "features.json"))["features"]; assert all(lc.sha_file(cm.PRIV / p) == q["sha256"] for p, q in f.items()), "a feature file changed after its hash was pushed"
    T = R.version_table(); v, M = cm.choose_version(T); K = heads_for(v); Z = {}
    for q, (n, c) in K.items():
        if c.get("status", "ok") == "ok": assert lc.sha_file(HEADS / f"{n}.npz") == c["head_sha256"]
        Z["|".join(map(str, q))] = {"head": n, **c}
    save(o, {"study": "A84 COMBO-20261223-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(cm.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(ROOT / c) for c in (*CODE, *REUSED)}, "inputs_sha256": inputs(),
        "chosen_version": v, "balanced_validation_auroc_mean_of_six_sets": M, "balanced_validation_auroc_by_set": T, "margin": cm.MARGIN, "grids": {"T5": {"lambda": cm.LAMS, "C": cm.CS}, "T5-9": cm.GRID9}, "threshold_rule": "highest balanced accuracy on the classifier's own validation images (fo_binary.best_threshold, unweighted; T5: unmodified, disc inside and disc outside pooled)",
        "to_be_scored": Z, "selection": {p.stem: json.load(open(p)) for p in sorted(SEL.glob("*.json"))}}); print("FROZEN", v, M, len(Z), "classifiers")


def frozen():
    rel = (cm.RES / "choices.json").relative_to(ROOT); git("fetch", "-q", "origin", cm.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (ROOT / rel).read_bytes(), "choices.json is not the pushed copy"; c = json.load(open(ROOT / rel)); assert c["protocol_sha256"] == lc.sha_file(cm.DOC / "PROTOCOL.md") and all(lc.sha_file(ROOT / p) == h for p, h in c["code_sha256"].items()) and c["inputs_sha256"] == inputs(), "code, protocol or inputs changed after the freeze"; return c


# ------------------------------------------------------------------ scoring, once per part
def table(ids, y, p, group=None, **k): d = pd.DataFrame({"image": np.asarray(ids).astype(str), "label": np.asarray(y).astype(int), "score": p, **k}); return d if group is None else d.assign(group=np.asarray(group).astype(str))


def crop_blocks(c, v, ids, B): Z = np.asarray(c(v, ids), float); return list(B) + [Z[:, :1024], Z[:, 1024:]]


def score(part):
    mk = cm.RES / f"scored/part{part}.started"; o = RAW / f"part{part}.csv.gz"; assert part in "1234567" and not mk.exists() and not o.exists(), "already started once; not scored again"; ch = frozen(); m = mods(); z = cm.VERSIONS[ch["chosen_version"]][2]; J = {}
    for q, c in ch["to_be_scored"].items():
        p, s, k, a = q.split("|")
        if p == part and c.get("status", "ok") == "ok": f = HEADS / f"{c['head']}.npz"; assert lc.sha_file(f) == c["head_sha256"]; J[(s, k, a)] = dict(np.load(f))
    assert J; out = []; add = lambda P, B, ids, y, g=None, **k: out.append(table(ids, y, cm.predict(m, P, B)[:, 1], g, **k)); A77.start(mk)
    if part in "127":
        s = {"1": "ISIC2018", "2": "ISIC2019", "7": "ISIC2019b09"}[part]; F = Q.Files({"clean": [Q.D / "final/pd/cbd224.npz" if part == "1" else N.PRIV / "pd/n19_clean.npz"]}); c = Q.crops(s) if z else None; T = A83.base3("2018" if part == "1" else "2019"); les = N.lesions()
        for (_, k, a), P in J.items():
            if part == "7": t = N.split_table("test", "0.9", int(k)); t["group"] = N.groups_of(t.image, les)
            else: t = T[(T.model == "T4") & (T.split == int(k))]
            W = F.w("clean", t.image); add(P, crop_blocks(c, "clean", t.image, W) if len(P["mu_std"]) == 6 else W, t.image, t.label, t.group if "group" in t else None, split=int(k), model=a, train_condition=THREE if a != "RW-all" else "unmodified", test_condition="reversed test")
    elif part in "34":
        for s in ({"4": ("HIBA",)}.get(part, tuple(P3))):
            c = Q.crops(s) if z else None
            for k in Q.SPLITS[s]:
                S = Q.full(m, s, k); te = S["te"]; ids = np.asarray(S["ids"]); pr = np.asarray(S["pres_te"], bool)
                for v in cm.VIEWS:
                    E = {4: S}; E.update({6: cm.with_crop(S, c)} if z else {}); K = {}
                    for a in ("T5", "T4", "T3"):
                        P = J.get((s, str(k), a))
                        if P is not None: n = len(P["mu_std"]); K[n] = K[n] if n in K else (E[n]["clean"](te) if v == "clean" else m.X.env_blocks(E[n]["clean"], E[n]["disc"], te, pr, v)); add(P, K[n], ids[te], S["y"][te], np.asarray(S["groups"])[te], set=s, split=k, model=a, train_condition=THREE, test_condition=DISC[v])
    elif part == "5":
        E = H.load_design(); F = Q.Files({"clean": H.FEATS["clean"]}); c = Q.crops("hair") if z else None
        for (_, q, a), P in J.items():
            k, t = q.split("-")
            for s in H.TEST_SETS:
                e = E[("main", int(k), s)]; W = F.w("clean", e.image); add(P, crop_blocks(c, "clean", e.image, W) if z else W, e.image, e.y, split=int(k), model=a, train_condition=f"hair {t}", test_condition={"rev": "reversed, hair ", "corr": "correlated, hair ", "clean": "unmodified, no hair"}[s.split("_")[0]] + (s.split("_")[1] if "_" in s else ""))
    else:
        sys.path.insert(0, str(cm.EXT / "final_outputs")); import fo_bcn as F; from wtss.synthetic import presence_vector; common, *_ = F.tools(); d = common.load_df(); X9 = F.Blocks(cm.VIEWS, d); e = pd.read_csv(ROOT / "results/v7l_p1/e0_manifest.csv.gz"); assert (e.isic_id.astype(str) == d.isic_id.astype(str)).all(); y = d.label.to_numpy().astype(int)
        for (_, k, a), P in J.items():
            te = common.split_idx(d, common.fold_ids(d), k)["test"]; p = cm.predict(m, P, X9.get("clean", te)); T = {"clean": (te, p)}
            if k != "released":                                                      # the same images and marks as fo_bcn.fit
                q = te[X9.feasible[te]]; w = np.asarray(presence_vector(d.image.iloc[q].tolist(), d.binary_label.iloc[q].astype(int).tolist(), 0, "test_rev"), bool)
                for v in lc.POS: r = p[X9.feasible[te]].copy(); r[w] = cm.predict(m, P, X9.get(v, q[w])); T[v] = (q, r)
            for v, (q, r) in T.items(): out.append(pd.concat([pd.DataFrame({"image": d.isic_id.iloc[q].astype(str).to_numpy(), "split": k, "model": a, "test_condition": DISC[v], "label": y[q], "group": d.lesion_id.iloc[q].astype(str).to_numpy()}), pd.DataFrame(r, columns=F.PROB)], axis=1))
    P = pd.concat(out, ignore_index=True); assert np.isfinite(P.select_dtypes(float)).all().all(); o.parent.mkdir(parents=True, exist_ok=True); t = o.with_name("tmp_" + o.name); P.to_csv(t, index=False); os.replace(t, o); print("SCORED part", part, len(P), "rows", lc.sha_file(o), flush=True)


# ------------------------------------------------------------------ validation scores of the frozen classifiers (for the second threshold)
def validation(part):
    """Training side only: every classifier on its own validation images.  Allowed after the freeze; nothing is chosen."""
    ch = json.load(open(cm.RES / "choices.json")); m = mods(); z = cm.VERSIONS[ch["chosen_version"]][2]; out = []; memo = {}
    J = {tuple(q.split("|")): (dict(np.load(HEADS / f"{c['head']}.npz")), c) for q, c in ch["to_be_scored"].items() if q.startswith(part + "|") and c.get("status", "ok") == "ok"}
    if part in "12":
        y = {"1": "2018", "2": "2019"}[part]; S3 = json.load(open(L.RES / "choices.json"))["selection"]["3"]; J.update({(part, "ISIC" + y, str(k), "RW-all"): (dict(np.load(A83.head_file(f"3_{y}_{k}_RW-all"))), {"val_auroc": S3[f"{y}_{k}"]["choices"]["RW-all"]["val_auroc"]}) for k in range(1, 6)})
    for (_, s, k, a), (P, c) in J.items():
        crop = len(P["mu_std"]) == 6; q = (s, k, crop)
        if q not in memo: memo.clear(); r, va = Q.raw(m, s, k if s == "hair" else int(k), crop=crop); memo[q] = (r, va, cm.val_sets(m, r))
        r, va, V = memo[q]; y = r["y"][r["va"]]; ids = np.asarray(r["ids"])[r["va"]]; p = {v: cm.predict(m, P, V[v])[:, 1] for v in (cm.VIEWS if a in ("T5", "T4-bal") else ("clean",) if a == "RW-all" else lc.POS)}; w, _ = cm.rake_labels(m, va, y)
        now = cm.balanced(y, {v: x for v, x in p.items()}, w)[0] if a in ("T5", "T4-bal") else float(np.mean([cm.auc(y, x) for x in p.values()])); want = c.get("score", c.get("val_now", c.get("val_auroc"))); assert abs(now - want) < 1e-9, (s, k, a, now, want)
        kk = k.split("-") if s == "hair" else (k, None); tc = {"2": "bias 1", "7": "bias 0.9"}.get(part, f"hair {kk[1]}" if s == "hair" else "unmodified" if a == "RW-all" else THREE); out += [table(ids, y, x, set=s, split=int(kk[0]), model=a, train_condition=tc, test_condition="validation" if a == "RW-all" else f"validation, {DISC[v]}") for v, x in p.items()]
    d = pd.concat(out, ignore_index=True); RAW.mkdir(parents=True, exist_ok=True); d.to_csv(RAW / f"validation{part}.csv.gz", index=False); print("VAL_DONE", part, len(d), "validation scores equal the frozen ones", flush=True)


# ------------------------------------------------------------------ committed predictions
def committed(f): return A83.committed(f)


def number_images(d, first):
    """PAD-UFES-20: its image names hold patient and lesion numbers, so images are numbered in the order of a fixed shuffle."""
    u = sorted(set(d.image)); r = np.random.default_rng(20261223).permutation(len(u)); return d.assign(image=d.image.map({i: f"PADimage_{j:04d}" for i, j in zip(u, r)}))


def check(d, pad=False): fo.check_table(d.assign(image="ISIC_0000000") if pad else d); assert not pad or d.image.str.fullmatch(r"PADimage_\d{4}").all(); return d


def publish():
    stem = lambda s: s.str.replace(r"\.\w+$", "", regex=True); rd = lambda n: pd.read_csv(RAW / f"{n}.csv.gz", dtype={"image": str, "group": str}, float_precision="round_trip"); out = {}; order = ["image", "study", "split", "fold", "model", "train_condition", "test_condition", "label", "score", "group"]; cols = lambda d: d[[c for c in order if c in d]]
    old = {"2": "A77_natural19/isic2019_traps.csv.gz", "4": "A74_loc_confirm/HIBA.csv.gz", "5": "A79_hair_location/main_design.csv.gz"}; import common as C7; df = C7.load_df(); bcn = dict(zip(df.image.astype(str), df.isic_id.astype(str))); V = {}
    for part in "123457":
        if not (RAW / f"part{part}.csv.gz").exists(): print("part", part, "was not scored"); continue
        for kind in (f"part{part}", f"validation{part}"):
            d = rd(kind).assign(study="A84"); val = kind[0] == "v"; d["set"] = d["set"] if "set" in d else ""
            if part in old: g = committed(old[part]); g = dict(zip(stem(g.image), g.group)); d["group"] = stem(d.image).map(g) if not val else 0
            for s, q in d.groupby("set", sort=False):
                pad = s == "PAD"; q = q.assign(image=q.image.map(bcn)) if s == "BCN20000" else q if not pad else number_images(q, None); q = q.drop(columns="set").assign(image=lambda x: stem(x.image)); assert q.image.notna().all()
                if part in "37" and not val: a = fo.anonymous(q.group); q["group"] = q.group.map(a)
                if val: q = q.drop(columns="group", errors="ignore")
                if not val and "group" in q: q["group"] = q.group.astype(int)
                if part == "1": q = q.drop(columns="group", errors="ignore")
                if part in "45": q = q.rename(columns={"split": "fold"})
                if part in "27" and not val: q["train_condition"] = {"2": "bias 1", "7": "bias 0.9"}[part]; q["test_condition"] = "reversed test of the same bias"
                n = (f"part3_{P3[s]}" if part == "3" else FILES[part][0]); out[("validation/" if val else "") + n + ".csv.gz"] = check(cols(q).reset_index(drop=True), pad)
    M = {"script": CODE[3], "files": {}}
    if (RAW / "part6.csv.gz").exists():
        sys.path.insert(0, str(cm.EXT / "final_outputs")); import fo_bcn as F; e = pd.read_csv(ROOT / "results/v7l_p1/e0_manifest.csv.gz"); a = fo.anonymous(e.lesion_id.astype(str)); d = rd("part6"); d["study"] = "A84"; d["group"] = d.group.map(a).astype(int); d = d[F.NINE_COLUMNS]; F.check_nine(d.assign(study="A80", model="T4-9-Z")); out["part6_nine_class.csv.gz"] = d
    for f, d in out.items(): h = fo.write_gz(d, cm.PRED / f); M["files"][f] = {"rows": len(d), "images": int(d.image.nunique()), "columns": list(d.columns), "sha256": h, "bytes": (cm.PRED / f).stat().st_size}; print("PUBLISHED", f, len(d), list(d.columns), M["files"][f]["bytes"])
    (cm.PRED / "manifest.json").write_text(json.dumps(M, indent=1))


def own(f): f += ".csv.gz"; p = cm.PRED / f; assert fo.sha(p) == json.load(open(cm.PRED / "manifest.json"))["files"][f]["sha256"]; return pd.read_csv(p, dtype={"image": str}, float_precision="round_trip")


# ------------------------------------------------------------------ statistics, from committed files only
def ci(d, level): d = np.asarray(d, float); u = d[np.isfinite(d)]; q = (100 - level) / 2; return (float(np.percentile(u, q)), float(np.percentile(u, 100 - q)), len(u)) if len(u) else (np.nan, np.nan, 0)


def row(part, s, kind, q, est, d, measure="AUROC", primary=None, loss=False, **k):
    a, b, n = ci(d, 95); r = {"label": "*", "part": part, "set": s, "kind": kind, "quantity": q, "measure": measure, "estimate": float(est), "lo95": a, "hi95": b, "n_valid": n}; ok = n >= cm.MIN_VALID
    if primary: r["test"] = primary; r["lo9875"], r["hi9875"], _ = ci(d, cm.LEVEL); r["result"] = "no verdict (too few valid draws)" if not ok else "pass" if r["lo9875"] > 0 else "fail"
    if loss: r["test"] = "no loss"; r["result"] = "no verdict (too few valid draws)" if not ok else "pass" if r["lo95"] > cm.LOSS else "fail"
    return {**r, **k}


def compare(part, s, pt, D, models, base="T5", tag="", primary={}, measure="AUROC", loss=()):
    """Values of every model and T5 minus each of them.  pt, D {model: estimate / draws}."""
    R_ = [row(part, s, "value", f"{a}{tag}", pt[a], D[a], measure) for a in models]
    return R_ + [row(part, s, "primary" if a in primary else "no loss" if a in loss else "contrast", f"{base} - {a}{tag}", pt[base] - pt[a], D[base] - D[a], measure, primary.get(a), a in loss) for a in models if a != base]


def crossed_images(G):
    """A75's estimator.  G {(model, split, seed): frame(image, label, score)} -> point and draws per (model, split): one multinomial weight per unique image, shared by splits and models; mean over seeds."""
    import cp_score as A75; from wtss.stats import _WeightedAUC; ref = {k: g.reset_index(drop=True) for (a, k, _), g in G.items() if a == "T5"}; ks = sorted(ref); f = {}
    for (a, k, s), g in G.items(): q = g.set_index("image").loc[ref[k].image]; assert len(q) == len(g) == len(ref[k]) and (q.label.to_numpy() == ref[k].label.to_numpy()).all(); f[(a, k, s)] = _WeightedAUC(ref[k].label.to_numpy().astype(int), q.score.to_numpy(float))
    ids = np.concatenate([ref[k].image for k in ks]); off = np.cumsum([0] + [len(ref[k]) for k in ks]); i = {k: j for j, k in enumerate(ks)}; D = {q: [] for q in f}
    for w in A75.bench().weights(ids, B, A75.SEED):
        for q, fn in f.items(): D[q].append(fn(w[:, off[i[q[1]]]:off[i[q[1]] + 1]]))
    D = {q: np.concatenate(v) for q, v in D.items()}; o = {}
    for a, k in {(a, k) for a, k, _ in D}: o[(a, k)] = np.mean([D[q] for q in D if q[:2] == (a, k)], 0)
    return {q: float(v[0]) for q, v in o.items()}, {q: v[1:] for q, v in o.items()}


def mean(S, models, ks): return {a: np.mean([S[(a, k)] for k in ks], 0) for a in models}


def splits(part, s, pt, D, models, ks): return [row(part, s, "per split", f"{a}, split {k}", pt[(a, k)], D[(a, k)]) for a in models for k in ks] + [row(part, s, "per split", f"T5 - {a}, split {k}", pt[("T5", k)] - pt[(a, k)], D[("T5", k)] - D[(a, k)]) for a in models if a != "T5" for k in ks]


def stats1():
    d = own(FILES["1"][0]); G = {(a, k, 0): g for (a, k), g in d.groupby(["model", "split"], sort=False)}; b = pd.concat([A83.base3("2018"), committed_a83("part3_isic2018_traps.csv.gz")]); G.update({(a, k, 0): g for (a, k), g in b[b.model.isin(["T4", "N0", "N1", "RW-all"])].groupby(["model", "split"], sort=False)})
    c = committed("A75_cpt/isic2018_traps.csv.gz"); v = json.load(open(ROOT / "results/extensions/cpt_20261222/choices.json"))["chosen_variant"]; c = c[(c.model == f"CPT variant {v}") & (c.test_condition == "best")]; G.update({("CPT", k, s): g for (k, s), g in c.groupby(["split", "train_condition"], sort=False)})
    q = pd.read_csv(ROOT / "results/replication/cbdebug/cbdebug_scores.csv.gz"); q = q[q.method == "CBDebug"].assign(image=lambda x: x.image.str.replace(".png", "", regex=False)); G.update({("CBDebug", k, s): g for (k, s), g in q.groupby(["split", "seed"], sort=False)}); G = {k: g[["image", "label", "score"]] for k, g in G.items()}
    M = [a for a in ("T5", "T4", "RW-all", "T4-bal", "N1", "N0", "CPT", "CBDebug") if any(q[0] == a for q in G)]; pt, D = crossed_images(G); ks = range(1, 6); return compare("1", "ISIC 2018 traps", mean(pt, M, ks), mean(D, M, ks), M, tag=", mean of five splits", primary={"T4": "P1", "RW-all": "P3"}) + [r for r in splits("1", "ISIC 2018 traps", pt, D, M, ks)]


def committed_a83(f): p = L.PRED / f; assert fo.sha(p) == json.load(open(L.PRED / "manifest.json"))["files"][f]["sha256"]; return pd.read_csv(p, dtype={"image": str}, float_precision="round_trip")


def groups(d): return dict(zip(d.image, "g" + d.group.astype(int).astype(str).str.zfill(7)))


def poisson(d, seed=N.SEED): return A77.Boot(groups(d), B, seed).run({(a, k): (tuple(g.image), g.label.to_numpy(), g.score.to_numpy()) for (a, k), g in d.groupby(["model", "split"], sort=False)})[:2]


def stats2():
    s = "ISIC 2019 traps, bias 1"; c = pd.concat([own(FILES["2"][0]), A83.base3("2019"), committed_a83("part3_isic2019_traps.csv.gz").query("model == 'RW-all'")]); ref = c[c.model == "T5"].groupby("split").image.apply(tuple); assert all(tuple(g.image) == ref[k] for (_, k), g in c.groupby(["model", "split"])); pt, D = poisson(c); M = [a for a in ("T5", "T4", "RW-all", "T4-bal", "N1", "N0") if a in set(c.model)]; ks = range(1, 6)
    return compare("2", s, mean(pt, M, ks), mean(D, M, ks), M, tag=", mean of five splits", primary={"T4": "P2", "RW-all": "P4"}) + splits("2", s, pt, D, M, ks) + [{"label": "*", "part": "2", "set": s, "kind": "saved value", "quantity": "v7L, split 1", "measure": "AUROC", "estimate": 0.779}, {"label": "*", "part": "2", "set": s, "kind": "saved value", "quantity": "T5 - v7L, split 1 (no paired interval)", "measure": "AUROC", "estimate": pt[("T5", 1)] - 0.779}]


def folds_auc(d, seed, key):
    """FoldBoot of A8 / A74: point = mean of fold AUROCs, group weights within folds shared by every classifier and version.  {(model, version): estimate / draws / per fold}"""
    boot = mods().boot; d = d.assign(g="g" + d.group.astype(int).astype(str).str.zfill(7)); ks = sorted(d[key].unique()); ref = {k: d[(d[key] == k) & (d.model == "T5") & (d.test_condition == "unmodified")] for k in ks}; fb = boot.FoldBoot([(ref[k].label.to_numpy(), ref[k].g.to_numpy()) for k in ks], B=B, seed=seed); pt, D, F = {}, {}, {}
    for (a, v), g in d.groupby(["model", "test_condition"], sort=False):
        P = []
        for k in ks: q = g[g[key] == k].set_index("image").loc[ref[k].image]; assert (q.label.to_numpy() == ref[k].label.to_numpy()).all() and q.index.is_unique; p = q.score.to_numpy(float); P.append(np.c_[1 - p, p])
        F[(a, v)] = [cm.auc(ref[k].label, p[:, 1]) for k, p in zip(ks, P)]; pt[(a, v)] = float(np.mean(F[(a, v)])); D[(a, v)] = np.asarray(fb.dist(P)["auroc"], float)
    return pt, D, F, ks


def disc_rows(part, s, d, seed, key, loss=("T4",)):
    pt, D, F, ks = folds_auc(d, seed, key); M = [a for a in ("T5", "T4", "T3") if (a, "unmodified") in pt] + sorted({a for a, _ in pt} - {"T5", "T4", "T3"}); O = []; vs = ("unmodified", "disc inside", "disc outside")
    for v in vs: O += compare(part, s, {a: pt[(a, v)] for a in M if (a, v) in pt}, {a: D[(a, v)] for a in M if (a, v) in pt}, [a for a in M if (a, v) in pt], tag=f", {v}", loss=loss if v == "unmodified" else ())
    w = [a for a in M if all((a, v) in pt for v in vs[1:])]; mi = lambda S: {a: np.minimum(S[(a, vs[1])], S[(a, vs[2])]) for a in w}; O += compare(part, s, mi(pt), mi(D), w, tag=", worse disc position", loss=loss); df = lambda S: {a: S[(a, vs[2])] - S[(a, vs[1])] for a in w}; O += compare(part, s, df(pt), df(D), w, tag=", location loss (outside - inside)")
    return O + [{"label": "*", "part": part, "set": s, "kind": "per split", "quantity": f"{a}, {v}, split {k}", "measure": "AUROC", "estimate": x} for (a, v), f in F.items() for k, x in zip(ks, f)]


def recorded_test(s):
    """Committed reversed and unmarked AUROC of T3 and T4."""
    f, ds = {"BCN20000": ("a8", "bcn"), "PAD": ("a8", "pad"), "HAM10000": ("a8_p3", "ham")}[s]; r = pd.read_csv(ROOT / f"results/extensions/a7_a8_pad/{f}_results.csv"); r = r[(r.dataset == ds) & (r.kind == "arm")]; g = lambda a, p, t: float(r[(r.arm == a) & (r.position == p) & (r.test == t)].auroc.iloc[0]); return {(a, v): g(a, "inside" if v == "unmodified" else v.split()[1], "clean" if v == "unmodified" else "reversed") for a in ("T3", "T4") for v in DISC.values()}


def stats3():
    O = []
    for s, f in P3.items():
        n = {"PAD": "PAD-UFES-20"}.get(s, s); r = disc_rows("3", n, own(f"part3_{f}"), SEED3, "split"); w = recorded_test(s); now = {q["quantity"]: q["estimate"] for q in r if q["kind"] == "value"}; O += r
        for (a, v), x in w.items(): q = now[f"{a}, {v}"]; O.append({"label": "*", "part": "3", "set": n, "kind": "refit check", "quantity": f"{a}, {v}: refit - recorded", "measure": "AUROC", "estimate": q - x, "recorded": x, "refit": q, "result": "within 0.01" if abs(q - x) <= .01 else "gap larger than 0.01"})
    return O


def stats4():
    a = committed("A74_loc_confirm/HIBA.csv.gz"); p = committed("A76_panderm_loc/HIBA.csv.gz"); c = pd.concat([own(FILES["4"][0]), a[a.model.isin(["T4", "A1-in", "A1-out"]) & a.test_condition.isin(DISC.values())], p]); return disc_rows("4", "HIBA", c, lc.SEED, "fold")


def stats5():
    b = committed("A79_hair_location/main_design.csv.gz"); s = "ISIC 2019 natural hair"; t5 = own(FILES["5"][0]); c = pd.concat([t5, b[b.model.isin(["T4", "M0", "N0"])]]); C = {(a, t, k, v): (tuple(g.image), g.label.to_numpy(), g.score.to_numpy()) for (a, t, k, v), g in c.groupby(["model", "train_condition", "fold", "test_condition"], sort=False)}; pt, D, _ = A77.Boot(groups(b), B, H.SEED).run(C); me = lambda S, a, t, v: np.mean([S[(a, t, k, v)] for k in range(5)], 0); M = ("T5", "T4", "M0", "N0"); O = []; V = sorted(c.test_condition.unique())
    for t in ("hair inside", "hair outside"):
        for v in V: O += compare("5", s, {a: me(pt, a, t, v) for a in M}, {a: me(D, a, t, v) for a in M}, M, tag=f", trained with {t}, {v}")
        g = lambda S: {a: me(S, a, t, "reversed, hair outside") - me(S, a, t, "reversed, hair inside") for a in M}; O += compare("5", s, g(pt), g(D), M, tag=f", trained with {t}, location loss (outside - inside)")
    return O + [{"label": "*", "part": "5", "set": s, "kind": "per split", "quantity": f"{a}, trained with {t}, {v}, fold {k}", "measure": "AUROC", "estimate": pt[(a, t, k, v)]} for a, t, k, v in C if a in ("T5", "T4")]


def stats6():
    sys.path.insert(0, str(cm.EXT / "final_outputs")); import fo_bcn as F; s = "BCN20000, nine diagnoses"; new = own("part6_nine_class"); old = pd.read_csv(F.NINE / "bcn20000.csv.gz", dtype={"image": str}, float_precision="round_trip"); assert fo.sha(F.NINE / "bcn20000.csv.gz") == json.load(open(F.NINE / "manifest.json"))["files"]["A80_nine_class/bcn20000.csv.gz"]["sha256"]
    r = pd.read_csv(ROOT / "results/v7l_p1/e1_scores.csv.gz"); r = r[r.arm == "R7"]; e = pd.read_csv(ROOT / "results/v7l_p1/e0_manifest.csv.gz"); r = r.assign(model="v7L", test_condition="unmodified", image=r.image.map(dict(zip(e.image, e.isic_id.astype(str))))); A = pd.concat([new, old, r[["image", "split", "model", "test_condition", "label", *F.PROB]]]); G = {q: g for q, g in A.groupby(["model", "split", "test_condition"], sort=False)}; g9 = {q: "g" + str(z).zfill(7) for q, z in zip(old.image, old.group)}; O = []
    KEY = ("accuracy", "balanced_accuracy", "weighted_f1", "macro_f1")
    for lab, S, cr in (("released split", ("released",), False), ("mean of five lesion-disjoint splits", F.RS, True)):
        for v in DISC.values():
            if v != "unmodified" and not cr: continue
            M = [a for a in ("T5-9", "T4-9-Z", "WZ", "R0", "v7L") if all((a, k, v) in G for k in S)]; Z = []
            for k in S: ref = G[("T5-9", k, v)]; z = {"y": ref.label.to_numpy(), "lesion": np.array([g9[i] for i in ref.image])}; z.update({a: q[F.PROB].to_numpy(float).argmax(1) for a in M for q in [G[(a, k, v)].set_index("image").loc[ref.image]] if (q.label.to_numpy() == ref.label.to_numpy()).all()}); assert all(a in z for a in M); Z.append(z)
            pt, T = F.bootstrap(Z, M, cr)
            for q in KEY: O += compare("6", s, {a: pt[a][q] for a in M}, {a: T[a][q] for a in M}, M, base="T5-9", tag=f", {v}, {lab}", measure=q, loss=("T4-9-Z",) if (q, v, cr) == ("accuracy", "unmodified", True) else ())
    return [{**r_, "quantity": r_["quantity"].replace("R0", "PanDerm (R0)")} for r_ in O]


def stats7(): d = own(FILES["7"][0]); pt, D = poisson(d); M = ("T5", "T4", "RW-all"); ks = Q.SPLITS["ISIC2019b09"]; s = "ISIC 2019 traps, bias 0.9"; return compare("7", s, mean(pt, M, ks), mean(D, M, ks), M, tag=", mean of splits 2 to 5") + splits("7", s, pt, D, M, ks)


def stats(part): r = globals()[f"stats{part}"](); (RAW / "stats").mkdir(parents=True, exist_ok=True); pd.DataFrame(r).to_csv(RAW / f"stats/part{part}.csv", index=False); print("STATS_DONE", part, len(r), flush=True)


ORDER = ["label", "part", "set", "kind", "test", "quantity", "measure", "estimate", "lo95", "hi95", "lo9875", "hi9875", "n_valid", "recorded", "refit", "result"]


def verdict(d):
    """Section 5, from the rows of results.csv.  d: frame with columns test, set, quantity, result."""
    P = {q: d[d.test == q].result.tolist() for q in ("P1", "P2", "P3", "P4")}; ok = {q: v == ["pass"] for q, v in P.items()}; n = d[d.test == "no loss"]; need = 9; bad = [f"{r.set}: {r.quantity}" for r in n.itertuples() if r.result != "pass"] + ([f"{need - len(n)} no-loss tests are missing"] if len(n) < need else [])
    if ok["P1"] and ok["P2"] and not bad: t = "T5 replaces T4 as the proposed method; T4 stays in the supplement: better than erasure-based T4 against natural artifacts, without a measurable loss elsewhere" + ("; better than reweighting alone in both benchmarks" if ok["P3"] and ok["P4"] else ""); r = "1 and 2" if ok["P3"] and ok["P4"] else "1"
    elif not ok["P1"] and not ok["P2"]: t = "T4 stays; the combination did not improve on T4; T5 is reported in this repository only (addendum 1)"; r = "4"
    else: t = "T4 stays; T5 is reported in this repository only (addendum 1); failed: " + "; ".join([q for q in ("P1", "P2") if not ok[q]] + bad); r = "3"
    return {"row_of_section_5": r, "wording": t, "primary": ok, "failed_no_loss_tests": bad}


def join():
    P = [RAW / f"stats/part{p}.csv" for p in "1234567"]; d = pd.concat([pd.read_csv(p, dtype={"part": str}) for p in P if p.exists()], ignore_index=True).reindex(columns=ORDER); cm.RES.mkdir(exist_ok=True); per = d.kind == "per split"; d[~per].to_csv(cm.RES / "results.csv", index=False); d[per].dropna(axis=1, how="all").to_csv(cm.RES / "per_split.csv", index=False); v = verdict(d); save(cm.RES / "verdict.json", v); print(json.dumps(v, indent=1))


# ------------------------------------------------------------------ accuracy and the other measures at two thresholds
SETS = {"ISIC2018": "A75", "ISIC2019": "A77", "ISIC2019b09": "A77", "HIBA": "A74_HIBA", "hair": "A79", **{s: "A74_" + s for s in P3}}


def measures(s):
    """fo_binary.run (unchanged) on T5 and the comparators whose validation scores are committed."""
    sys.path.insert(0, str(cm.EXT / "final_outputs")); import fo_binary as F; study = SETS[s]; part = {"ISIC2018": "1", "ISIC2019": "2", "ISIC2019b09": "7", "HIBA": "4", "hair": "5"}.get(s, "3"); f = f"part3_{P3[s]}" if part == "3" else FILES[part][0]; d, q = own(f), own("validation/" + f)
    if s == "ISIC2018": b, v = F.load("A75"); r = committed_a83("part3_isic2018_traps.csv.gz").query("model == 'RW-all'").rename(columns={"split": "part"}); d["train_condition"] = d.model.map(lambda a: THREE); d = pd.concat([d.rename(columns={"split": "part"}), b, r.assign(test_condition="reversed test")])
    elif s == "ISIC2019": b, v = F.load("A77"); b = b[(b.train_condition == "bias 1") & b.test_condition.str.startswith("reversed")]; v = v[v.train_condition == "bias 1"]; r = committed_a83("part3_isic2019_traps.csv.gz").query("model == 'RW-all'").rename(columns={"split": "part"}); d = pd.concat([d.rename(columns={"split": "part"}), b, r])
    elif s in ("HIBA", "hair"): b, v = F.load("A74_HIBA" if s == "HIBA" else "A79"); d = pd.concat([d.rename(columns={"fold": "part"}), b])
    else: v = None; d = d.rename(columns={"split": "part"})
    q = q.rename(columns={"split": "part", "fold": "part"}); q = q if v is None else pd.concat([q, v]); d = d.sort_values("image", kind="stable").reset_index(drop=True); have = set(map(tuple, q[["model", "train_condition", "part"]].drop_duplicates().to_numpy())); ok = [t in have for t in map(tuple, d[["model", "train_condition", "part"]].to_numpy())]; print(s, "without validation scores:", sorted(set(d.model[~np.array(ok)]))); d = d[ok]
    if part == "3": lc.SEED = SEED3
    if s == "ISIC2018": d = d.drop(columns="group", errors="ignore")
    F.load = lambda n: (d, q); F.WORK = RAW / "measures" / s; F.VAL_NOTE = {k: "" for k in F.VAL_NOTE}; F.run(study)


def measures_join():
    T = [];
    for s in SETS:
        p = RAW / f"measures/{s}/measures_{SETS[s]}.csv"
        if p.exists(): T.append(pd.read_csv(p).assign(set=s).drop(columns="validation_carries_training_link"))
    pd.concat(T).to_csv(cm.RES / "measures.csv", index=False); print("MEASURES", len(T), "sets")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])

"""A78 steps 2 and 3 (CPU, float64, 4 threads per process, CUDA hidden).
    python se_run.py time                 a few T4 fits of one ISIC 2019-sized and one ISIC 2018-sized set on random data
    python se_run.py select cbd 3         T4, T3, N0 of one benchmark and split; training and validation rows only
    python se_run.py freeze               choices.json (commit and push it next)
    python se_run.py score cbd | n19      the test sets of one benchmark once, behind its own start marker, only if the pushed choices.json is identical
    python se_run.py stats | verify | write | manifest      from saved private predictions; needs the predictions of A75 and A77"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import json, resource, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import se as S; N, C, lc = S.N, S.C, S.lc; import n19_run as A77, cp_score as A75
assert Path(A77.__file__).resolve() == S.EXT / "natural19/n19_run.py" and Path(A75.__file__).resolve() == S.EXT / "cpt/cp_score.py"
CODE = ("se.py", "se_feats.py", "se_run.py"); REUSED = tuple("scripts/replication/extensions/" + p for p in ("natural19/n19.py", "natural19/n19_run.py", "cpt/cp_core.py", "cpt/cp_score.py", "loc_confirm/lc.py", "a7_a8_pad/stages.py", "a7_a8_pad/core.py")) + ("scripts/replication/v17/v17feat.py", "scripts/extensions/multiclass_final/t4_kit/bench.py")
SEED_E1, SEED_E2, N_BOOT, MIN_VALID = 20261223, 20261225, 10_000, 9_900; PRED = {b: S.PRIV / f"scores/predictions_{b}.csv.gz" for b in S.ENC}; HEADS = S.PRIV / "heads"; peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; git = A77.git; row = A77.row
WORDS = lambda X: (f"With {X}'s own pretrained encoder, T4 still exceeded our reproduction of {X}", f"With {X}'s own pretrained encoder, T4 and our reproduction of {X} were not separated", f"With {X}'s own pretrained encoder, our reproduction of {X} exceeded T4")


def wording(X, r): w = WORDS(X); return "No verdict (too few valid draws)" if r["n_valid"] < MIN_VALID else w[0] if r["lo975"] > 0 else w[2] if r["hi975"] < 0 else w[1]


def timing():
    m = lc.cpu_mods(); m.torch.set_num_threads(4); r = np.random.default_rng(0)
    for n, nv in ((1800, 150), (12156, 2024)):
        y = (r.random(n + nv) < .18).astype(int); F = r.normal(size=(n + nv, 4, S.WIDTH)).astype(np.float16); F[:, :, :40] += (y[:, None, None] * .15).astype(np.float16); G = {v: F + r.normal(scale=.1, size=F.shape).astype(np.float16) for v in lc.POS}; p = r.random(n + nv) < .5; e = np.zeros(0, int); b = lambda X, q: [X[np.asarray(q, int), j].astype(np.float64) for j in range(4)]
        R = dict(split="t", tr=np.arange(n), va=np.arange(n, n + nv), te=e, y=y, ids=np.array([f"r{i}" for i in range(n + nv)]), groups=np.arange(n + nv), nat=np.zeros((n + nv, 8), int), clean=lambda q, F=F: b(F, q), disc=lambda q, v, G=G: b(G[v], q), pres_tr=p[:n], pres_va=p[n:], pres_te=e.astype(bool)); D = m.St.a8_sets("t", raw=[R])[0]
        for c, l in ((.3, 1.0), (30.0, .01)): t = time.time(); h, _, _ = m.St.fit8("T4", D, c, l); print("TIMING", n, c, l, "iterations", h.n_iter, f"{time.time() - t:.1f}s; peak {peak():.1f} GB", flush=True)


# ------------------------------------------------------------------ selection (training and validation rows only)
def select(b, k, R=None, m=None):
    k = int(k); t0 = time.time(); nm = S.task(b, k); HEADS.mkdir(parents=True, exist_ok=True); o = S.PRIV / f"select_{nm}.json"; assert not o.exists() and not (S.RES / "choices.json").exists(); m = m or lc.cpu_mods(); m.torch.set_num_threads(4); R = R or S.raw(m, b, k); D = m.St.a8_sets(b, raw=[R])[0]; assert all(len(t[1]) == 0 for t in D["test"].values()); ch, grid = {}, {}; Vc = R["clean"](R["va"])
    for a in S.ARMS:
        c, g, best = N.select_n(m, R, a) if a == "N0" else N.select_t(m, D, a); grid[a] = g
        if best is not None:
            h, tf = best; f = HEADS / f"{nm}_{a}.npz"; np.savez(f, **N.pack(h, tf)); P = dict(np.load(f)); assert np.array_equal(N.predict(m, P, Vc), h.predict_proba(tf(Vc))[:, 1]), "the packed classifier differs from the fitted one"; c.update(erased_flags=list(map(int, h.used)), head_sha256=lc.sha_file(f))
        ch[a] = c; print("ARM", nm, a, {q: c.get(q) for q in ("lambda", "C", "val_auroc", "status", "n_failed_candidates", "erased_flags")}, f"{time.time() - t0:.0f}s; peak {peak():.1f} GB", flush=True)
    y = R["y"]; ids = np.asarray(R["ids"]).astype(str); o.write_text(json.dumps({"benchmark": b, "split": k, "encoder": S.ENC[b], "choices": ch, "grid": grid, "originals": {"train": len(R["tr"]), "train_melanoma": int(y[R["tr"]].sum()), "val": len(R["va"]), "val_melanoma": int(y[R["va"]].sum())}, "training_ids_sha256": lc.sha_text(ids[R["tr"]]), "seconds": round(time.time() - t0)}, indent=1, default=str)); print("SELECT_DONE", nm, f"{time.time() - t0:.0f}s", flush=True)


def freeze():
    S.RES.mkdir(parents=True, exist_ok=True); o = S.RES / "choices.json"; assert not o.exists() and not (S.RES / "scored").exists(); here = [str((S.HERE / c).relative_to(S.ROOT)) for c in CODE]; assert not git("status", "--porcelain", "--", *here, *REUSED, str(S.DOC / "PROTOCOL.md")), "commit the code first"
    pf = json.load(open(S.PRIV / "prep_feats.json")); assert all(C.sha_file(S.PRIV / "pd" / f) == q["sha256"] for f, q in pf["features"].items()); sel = {S.task(b, k): json.load(open(S.PRIV / f"select_{S.task(b, k)}.json")) for b, k in S.TASKS}; assert all(c["status"] == "ok" for q in sel.values() for c in q["choices"].values()), "an arm has no valid setting"
    ch = {"study": "A78 SAMEENC-20261222-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(S.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(S.ROOT / c) for c in [*here, *REUSED]}, "encoders": S.ENC, "blocks": [*S.LAYERS, "class token"], "views": 8,
          "grids": {"C": [0.3, 1.0, 3.0, 10.0, 30.0], "lambda (T3, T4)": [0.01, 0.1, 1.0]}, "inputs": pf, "bootstrap": {"seed_E1": SEED_E1, "seed_E2": SEED_E2, "draws": N_BOOT, "min_valid": MIN_VALID}, "sets": sel}
    o.write_text(json.dumps(ch, indent=1, default=str)); print("FROZEN", ch["code_commit"])


def score(b):
    rel = (S.RES / "choices.json").relative_to(S.ROOT); git("fetch", "-q", "origin", S.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (S.ROOT / rel).read_bytes(), "choices.json is not the pushed copy"; ch = json.load(open(S.ROOT / rel)); pf = ch["inputs"]["features"]
    assert ch["protocol_sha256"] == lc.sha_file(S.DOC / "PROTOCOL.md") and all(lc.sha_file(S.ROOT / c) == h for c, h in ch["code_sha256"].items()) and not PRED[b].exists() and all(C.sha_file(S.PRIV / "pd" / f) == q["sha256"] for f, q in pf.items()), "code, protocol or features changed"
    if b == "cbd": assert A75.PRED.exists() and (C.RES / "scored/all_test_sets.started").exists(), "A75 has not scored CPT yet"
    m = lc.cpu_mods(); H = {}
    for k in [k for q, k in S.TASKS if q == b]:
        for a in S.ARMS: f = HEADS / f"{S.task(b, k)}_{a}.npz"; assert lc.sha_file(f) == ch["sets"][S.task(b, k)]["choices"][a]["head_sha256"]; H[(k, a)] = dict(np.load(f))
    st = S.store(b, versions=("clean",)); T = {k: S.test_table(b, k) for k in {k for k, _ in H}}; PRED[b].parent.mkdir(exist_ok=True); A77.start(S.RES / "scored" / f"{b}.started"); out = []
    for (k, a), P in H.items(): t = T[k]; p = N.predict(m, P, st.w("clean", t.image)); assert np.isfinite(p).all(); out.append(pd.DataFrame({"split": k, "arm": a, "image": t.image, "label": t.label, "p1": p}))
    P = pd.concat(out); q = PRED[b].with_name("tmp_" + PRED[b].name); P.to_csv(q, index=False); os.replace(q, PRED[b]); print("SCORED", b, len(P), "rows", lc.sha_file(PRED[b]), flush=True)


# ------------------------------------------------------------------ analysis (saved predictions only)
def at_half(d): y = d.label.to_numpy(); h = d.p1.to_numpy() > .5; se, sp = float(h[y == 1].mean()), float((~h[y == 0]).mean()); return {"balanced_accuracy": (se + sp) / 2, "sensitivity": se, "specificity": sp}


CONTRASTS = (("T4 with PanDerm-L", "T4"), ("T4", "T3"), ("T4", "N0"))


def e1(P, cpt, pd4, n=N_BOOT, seed=SEED_E1):
    """A75's estimator: one multinomial weight per unique image, shared across splits, seeds and methods; AUROC per seed, mean over seeds, then over splits."""
    sys.path.insert(0, str(S.ROOT / "src")); from wtss.stats import _WeightedAUC; from sklearn.metrics import roc_auc_score
    q = cpt[(cpt.variant == A75.CHOSEN) & (cpt.version == "best")]; K = C.SPLITS; ref = {k: q[(q.split == k) & (q.seed == 0)][["image", "label"]].reset_index(drop=True) for k in K}; col = {}
    def put(key, g, x): k = key[1]; g = g.set_index("image").loc[ref[k].image]; assert len(g) == len(ref[k]) and (g.label.to_numpy() == ref[k].label.to_numpy()).all(); col[key] = g[x].to_numpy(float)
    for k in K:
        for s in C.SEEDS: put(("CPT", k, s), q[(q.split == k) & (q.seed == s)], "logit_difference")
        for a in S.ARMS: put((a, k, 0), P[(P.split == k) & (P.arm == a)], "p1")
        put(("T4 with PanDerm-L", k, 0), pd4[pd4.split == k], "p1")
    ids = np.concatenate([ref[k].image for k in K]); off = np.cumsum([0] + [len(ref[k]) for k in K]); f = {c: _WeightedAUC(ref[c[1]].label.to_numpy().astype(int), x) for c, x in col.items()}; D = {c: [] for c in col}
    for w in A75.bench().weights(ids, n, seed):
        for c, fn in f.items(): i = K.index(c[1]); D[c].append(fn(w[:, off[i]:off[i + 1]]))
    D = {c: np.concatenate(v) for c, v in D.items()}; assert all(abs(D[c][0] - roc_auc_score(ref[c[1]].label, x)) < 1e-12 for c, x in col.items())
    sp = lambda a, k: np.mean([D[(a, k, s)] for s in (C.SEEDS if a == "CPT" else (0,))], 0); mean = lambda a: np.mean([sp(a, k) for k in K], 0); tag = "ISIC 2018, B21k"; A = ("CPT", "T4 with PanDerm-L") + S.ARMS; add = lambda kind, t, d, **kw: row(kind, t, d[0], d[1:], bench="cbd", **kw)
    R = [add("primary", "E1: T4 on CPT's encoder - CPT, mean of splits 1-5", mean("T4") - mean("CPT"), primary=True)]; R[0]["result"] = wording("CPT", R[0]); R += [add("auroc", f"{a}, mean of splits 1-5, {tag}", mean(a)) for a in A] + [add("contrast", f"{a} - {b}, mean of splits 1-5, {tag}", mean(a) - mean(b)) for a, b in CONTRASTS]
    for k in K: R += [add("auroc", f"{a}, split {k}, {tag}", sp(a, k)) for a in A] + [add("split", f"{a} - {b}, split {k}, {tag}", sp(a, k) - sp(b, k)) for a, b in (("T4", "CPT"),) + CONTRASTS]
    return R


def e2(P, E, pd4, les, trained, n=N_BOOT, seed=SEED_E2):
    """A77's Q1 estimator: Poisson weight per lesion group (or image), EPVT's five seeds resampled."""
    g = {a: d for a, d in P.groupby("arm", sort=False)}; t = g["T4"]; im = list(t.image); y = t.label.to_numpy(); unit = dict(zip(im, N.groups_of(im, les))); R = []; seeds = sorted(E.seed.unique()); assert len(seeds) == 5
    for un, kind, tag in ((unit, "primary", "lesion groups"), ({i: i for i in im}, "image-level version", "images")):
        a, e, d, _, _, _ = A77.q1(un, t, E, n, seed); R.append(row(kind, "E2: T4 on EPVT's encoder - EPVT, bias 1, split 1", a - e, d, True, unit=tag, bench="n19")); R[-1]["result"] = wording("EPVT", R[-1])
    def block(keep, tag, kind):
        i = [q for q, z in zip(im, keep) if z]; yy = y[np.asarray(keep)]; cols = {}
        for a, d in (*g.items(), ("T4 with PanDerm-L", pd4)): d = d.set_index("image").loc[i]; assert (d.label.to_numpy() == yy).all(); cols[a] = (i, yy, d.p1.to_numpy())
        for s in seeds: d = E[E.seed == s].set_index("image").loc[i]; assert (d.label.to_numpy().astype(int) == yy).all(); cols[("EPVT", s)] = (i, yy, d.score.to_numpy())
        pt, D, cw = A77.Boot(unit, n, seed).run(cols, 5); D["EPVT"] = (cw * np.stack([D[("EPVT", s)] for s in seeds], 1)).sum(1) / cw.sum(1); pt["EPVT"] = float(np.mean([pt[("EPVT", s)] for s in seeds])); x = {"bench": "n19", "images": len(i), "melanoma": int(yy.sum())}
        return [row(kind if kind != "main" else "auroc", f"{a}, {tag}", pt[a], D[a], **x) for a in ("EPVT", "T4 with PanDerm-L") + S.ARMS] + [row(kind if kind != "main" else "contrast", f"{a} - {b}, {tag}", pt[a] - pt[b], D[a] - D[b], **x) for a, b in (("T4", "EPVT"),) + CONTRASTS]
    B = block(np.ones(len(im), bool), "ISIC 2019, B1k", "main"); R += B; a = next(r for r in B if r["quantity"] == "T4, ISIC 2019, B1k"); R.append({**a, "kind": "published", "quantity": "T4 on B1k beside the published EPVT value (unpaired)", "published": N.PUBLISHED, "result": A77.published_wording(a["estimate"])})
    return R + block(np.array([pd.isna(les.get(i, np.nan)) or les[i] not in trained for i in im]), "ISIC 2019, B1k, lesion not in training", "subset")


def compute():
    P = {b: pd.read_csv(p, dtype={"image": str}) for b, p in PRED.items()}; les = N.lesions(); e = N.epvt_scores(); q = pd.read_csv(A77.PRED, dtype={"image": str, "bias": str}); q = q[(q.bias == "1") & (q.split == 1) & (q.test == "own") & (q.arm == "T4")]; pd18 = pd.read_csv(A75.T4P, dtype={"image": str}); trained = {les.get(i) for i in N.split_table("train", "1", 1).image if not pd.isna(les.get(i, np.nan))}
    from sklearn.metrics import roc_auc_score; per = [{"label": "*", "benchmark": b, "encoder": S.ENC[b], "split": k, "arm": a, "images": len(d), "melanoma": int(d.label.sum()), "auroc": float(roc_auc_score(d.label, d.p1)), **at_half(d)} for b in P for (k, a), d in P[b].groupby(["split", "arm"], sort=False)]
    return {"rows": e1(P["cbd"], pd.read_csv(A75.PRED, dtype={"image": str}), pd18) + e2(P["n19"], e[e.bias == 1.0], q, les, trained), "per_split": per}


def stats(): o = S.PRIV / "stats.json"; assert not o.exists(); o.write_text(json.dumps(compute(), indent=1)); print("STATS_DONE")


def verify(): assert json.dumps(json.loads(json.dumps(compute())), sort_keys=True) == json.dumps(json.load(open(S.PRIV / "stats.json")), sort_keys=True), "differs"; print("IDENTICAL statistics recomputed from the saved predictions")


def write():
    Z = json.load(open(S.PRIV / "stats.json")); ch = json.load(open(S.RES / "choices.json")); R = pd.DataFrame(Z["rows"]); per = pd.DataFrame(Z["per_split"]); c = [ch["sets"][S.task(b, k)]["choices"][a] for b, k, a in zip(per.benchmark, per.split, per.arm)]; per["validation_auroc"], per["C"], per["lambda"] = [q["val_auroc"] for q in c], [q["C"] for q in c], [q["lambda"] for q in c]
    assert (R.label == "*").all() and not R.duplicated(["kind", "quantity", "unit"]).any(); R.to_csv(S.RES / "results.csv", index=False); per.to_csv(S.RES / "per_split.csv", index=False); i = lambda r, q="95": f"{r['estimate']:+.3f} [{r['lo' + q]:+.3f}, {r['hi' + q]:+.3f}]"; u = lambda r: f"{r['estimate']:.3f} [{r['lo95']:.3f}, {r['hi95']:.3f}]"; at = lambda q: R[R.quantity == q].iloc[0]
    md = ["| Label | Question | Unit | Difference [97.5 % interval] | Result |", "|---|---|---|---|---|"] + [f"| * | {r.quantity} | {'images' if r.bench == 'cbd' else r.unit} | {i(r, '975')} | {r.result} |" for _, r in R[R.kind.isin(["primary", "image-level version"])].iterrows()]
    for t, h in (("mean of splits 1-5, ISIC 2018, B21k", "ISIC 2018, CPT's encoder, mean of five splits"), ("ISIC 2019, B1k", "ISIC 2019, EPVT's encoder, bias 1, split 1"), ("ISIC 2019, B1k, lesion not in training", "ISIC 2019, only test images whose lesion is not in training")):
        X = "CPT" if "2018" in t else "EPVT"; md += ["", f"### {h}\n", "| Label | Quantity | Value [95 % interval] |", "|---|---|---|"] + [f"| * | {a} | {u(at(f'{a}, {t}'))} |" for a in (X, "T4 with PanDerm-L") + S.ARMS] + [f"| * | {a} − {b} | {i(at(f'{a} - {b}, {t}'))} |" for a, b in (("T4", X),) + CONTRASTS]
    md += ["", "### ISIC 2018 per split\n", "| Label | Split | CPT | T4, PanDerm-L | T4 | T3 | N0 | T4 − CPT | T4 − T3 |", "|---|---|---|---|---|---|---|---|---|"] + [f"| * | {k} | " + " | ".join(f"{at(f'{a}, split {k}, ISIC 2018, B21k').estimate:.3f}" for a in ("CPT", "T4 with PanDerm-L") + S.ARMS) + " | " + " | ".join(i(at(f"T4 - {b}, split {k}, ISIC 2018, B21k")) for b in ("CPT", "T3")) + " |" for k in C.SPLITS]
    r = at("T4 on B1k beside the published EPVT value (unpaired)"); md += ["", f"T4 on B1k {u(r)} beside the published 0.746 (unpaired): {r.result}.", "", "### Settings and decisions at 0.5\n", "| Label | Benchmark | Split | Arm | C | λ | Validation AUROC | Test AUROC | Balanced accuracy | Sensitivity | Specificity |", "|---|---|---|---|---|---|---|---|---|---|---|"] + [f"| * | {'ISIC 2018' if p.benchmark == 'cbd' else 'ISIC 2019'} | {p.split} | {p.arm} | {p.C:g} | {p._asdict().get('lambda', per.loc[p.Index, 'lambda']):g} | {p.validation_auroc:.3f} | {p.auroc:.3f} | {p.balanced_accuracy:.3f} | {p.sensitivity:.3f} | {p.specificity:.3f} |" for p in per.itertuples()] + [""]
    (S.PRIV / "tables.md").write_text("\n".join(md)); print("\n".join(md))


def manifest():
    ch = json.load(open(S.RES / "choices.json")); Z = json.load(open(S.PRIV / "stats.json")); j = {"study": ch["study"], "written_utc": time.strftime("%F %H:%M", time.gmtime()), "results": {r["quantity"]: r["result"] for r in Z["rows"] if r["kind"] == "primary"}, "freeze_commit": git("log", "-1", "--format=%H", "--", str(S.RES / "choices.json")).decode().strip(), "code_commit": ch["code_commit"], "code_sha256": ch["code_sha256"], "protocol_sha256": ch["protocol_sha256"],
         "start_markers": {p.name: p.read_text().strip() for p in sorted((S.RES / "scored").glob("*.started"))}, "results_sha256": {p.name: C.sha_file(p) for p in sorted(S.RES.glob("*.*")) if p.name != "manifest.json"}, "private_sha256": {**{p.name: C.sha_file(p) for p in PRED.values()}, "A75 CPT predictions": C.sha_file(A75.PRED), "A75 T4 predictions": C.sha_file(A75.T4P), "A77 predictions": C.sha_file(A77.PRED)}, "inputs": ch["inputs"]}
    (S.RES / "manifest.json").write_text(json.dumps(j, indent=1)); print("MANIFEST", j["results"])


if __name__ == "__main__": {"time": timing, "select": select, "freeze": freeze, "score": score, "stats": stats, "verify": verify, "write": write, "manifest": manifest}[sys.argv[1]](*sys.argv[2:])

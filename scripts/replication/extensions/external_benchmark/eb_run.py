"""A85: fits, freeze, the one scoring, statistics (CPU, float64, CUDA hidden).
    python eb_run.py reproduce                   A84's T5 on ISIC 2019, bias 1, split 1: fitted again, compared with the stored classifier and the committed test scores
    python eb_run.py select PD|VIT T5|T4|RW-all|N0    the whole grid of one classifier on training and validation rows
    python eb_run.py freeze                      choices.json (then commit, push)
    python eb_run.py late <collection>           hashes of a collection that arrived after the freeze -> features_late.json (then commit, push)
    python eb_run.py score <collection>          once, behind a start marker, only if the pushed files are identical; prints no number
    python eb_run.py publish                     per-image predictions with neutral numbers (PH2: draws only)
    python eb_run.py stats | verify              results.csv, measures.csv, verdict.json, TABLES.md from the committed predictions | the same, compared"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = os.environ.get("CM_THREADS", "4")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import eb, cm_run as R84; from eb import cm, Q, lc, N, ROOT, RES, PRED, PRIV
sys.path.insert(0, str(eb.EXT / "final_outputs")); import fo_binary as FB
git, save, start, peak = R84.git, R84.save, R84.A77.start, R84.A77.peak; SEL, HEADS, RAW = PRIV / "select", PRIV / "heads", PRIV / "scores"
X = "scripts/replication/extensions/"; CODE = tuple(f"{X}external_benchmark/{p}" for p in ("eb.py", "eb_feats.py", "eb_run.py")); REUSED = tuple(X + p for p in ("combined_method/cm.py", "combined_method/cm_sets.py", "combined_method/cm_run.py", "combined_method/cm_feats.py", "final_checks/fc.py", "natural19/n19.py", "natural19/n19_prep.py", "same_encoder/se.py", "a7_a8_pad/core.py", "a7_a8_pad/stages.py", "final_outputs/fo_binary.py")) + ("scripts/replication/arm_v3/armv3.py", "scripts/replication/arm_v3/armv7.py", "scripts/replication/p27_padufes/evaluate.py")
MODELS = [f"{e}|{a}" for e in eb.ENCODERS for a in eb.ARMS]; label = lambda k: f"{k.split('|')[1]}, {eb.NAMES[k.split('|')[0]]}"
commit = lambda: git("rev-parse", "HEAD").decode().strip()


def reproduce():
    t0 = time.time(); m = R84.mods(); R, va = Q.raw(m, "ISIC2019", 1, crop=True); res, rep, get = cm.fit_arm(m, R, "V3", va); c = cm.choose(m, res["balanced"], res["fails"]); old = json.load(open(R84.SEL / "ISIC2019_1_V3.json")); a = old["choice_balanced"]; P = get((c["lambda"], c["C"])); Z = dict(np.load(R84.HEADS / "ISIC2019_1_V3_balanced.npz"))
    d = pd.read_csv(cm.PRED / "part2_isic2019_traps.csv.gz", dtype={"image": str}, float_precision="round_trip"); d = d[(d.model == "T5") & (d.split == 1)]; W = Q.Files({"clean": [N.PRIV / "pd/n19_clean.npz"]}, set(d.image)).w("clean", d.image); C = Q.crops("ISIC2019", set(d.image))("clean", d.image); p = cm.predict(m, P, W + [C[:, :1024], C[:, 1024:]])[:, 1]
    o = {"setting_now": [c["lambda"], c["C"]], "setting_a84": [a["lambda"], a["C"]], "validation_score_now": c["score"], "validation_score_a84": a["score"], "largest_grid_difference": max(abs(rep[k]["balanced"] - old["grid"][k]["balanced"]) for k in rep), "largest_weight_difference": float(np.abs(P["W"] - Z["W"]).max()), "test_images": len(d), "test_auroc_now": cm.auc(d.label, p), "test_auroc_a84": cm.auc(d.label, d.score), "largest_score_difference": float(np.abs(p - d.score).max()), "seconds": round(time.time() - t0)}
    o["equal"] = o["setting_now"] == o["setting_a84"] and o["largest_score_difference"] < 1e-6; save(RES / "reproduction.json", o); print("REPRODUCE_DONE", json.dumps(o), flush=True)


def val_scores(m, P, R, copies):
    V = cm.val_sets(m, R); y = R["y"][R["va"]]; s = [cm.predict(m, P, V[v])[:, 1] for v in (eb.VIEWS if copies else ("clean",))]; return np.tile(y, len(s)), np.concatenate(s)


def select(enc, arm):
    n = f"{enc}_{arm}"; o = SEL / f"{n}.json"; assert not o.exists() and not (RES / "choices.json").exists(); t0 = time.time(); m = R84.mods(); v = eb.ARMS[arm]; R, va = eb.raw(enc, v == "V3")
    res, rep, get = cm.fit_arm(m, R, v, va) if v else eb.fit_plain(m, R, arm == "RW-all", va); c = cm.choose(m, res["balanced"], res["fails"]); assert c["status"] == "ok", c; P = get((c["lambda"], c["C"])); f = HEADS / f"{n}.npz"; f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, **P)
    y, s = val_scores(m, dict(np.load(f)), R, bool(v)); t, b = FB.best_threshold(y, s); c.update(head_sha256=lc.sha_file(f), threshold=t, threshold_balanced_accuracy=b)
    save(o, {"encoder": enc, "arm": arm, "choice": c, "info": res["info"], "training_ids_sha256": lc.sha_text(np.asarray(R["ids"])[R["tr"]]), "grid": rep, "seconds": round(time.time() - t0)}); print("SELECT_DONE", n, {q: c[q] for q in ("lambda", "C", "score")}, f"{time.time() - t0:.0f}s; peak {peak():.1f} GB", flush=True)


# ------------------------------------------------------------------ freeze
def features(): return json.load(open(RES / "features.json"))


def freeze():
    o = RES / "choices.json"; assert not o.exists() and not git("status", "--porcelain", "--", *CODE, *REUSED, str(eb.DOC / "PROTOCOL.md"), str(RES / "features.json")), "commit the code and the feature hashes first"; F = features()
    assert all(lc.sha_file(p) == q["sha256"] for s in ("train", "test") for p, q in F[s].items()), "a feature file changed after its hash was pushed"; S = {k: json.load(open(SEL / f"{k.replace('|', '_')}.json")) for k in MODELS}; assert all(lc.sha_file(HEADS / f"{k.replace('|', '_')}.npz") == q["choice"]["head_sha256"] for k, q in S.items())
    save(o, {"study": "A85 EXTBENCH-20261224-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": commit(), "protocol_sha256": lc.sha_file(eb.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(ROOT / c) for c in (*CODE, *REUSED)}, "inputs_sha256": {p: q["sha256"] for s in ("train", "test") for p, q in F[s].items()}, "training": "ISIC 2019, Bissoto trap set bias 0, split 1", "grids": {"T5 and T4": {"lambda": cm.LAMS, "C": cm.CS}, "RW-all and N0": {"C": cm.CS}},
        "threshold_rule": "highest balanced accuracy on the classifier's own validation images (T5 and T4: unmodified, disc inside, disc outside pooled; RW-all and N0: unmodified)", "classifiers": S}); print("FROZEN", {k: (q["choice"]["lambda"], q["choice"]["C"], round(q["choice"]["score"], 4)) for k, q in S.items()})


def pushed(p): rel = p.relative_to(ROOT); assert git("show", f"FETCH_HEAD:{rel}") == p.read_bytes(), f"{rel} is not the pushed copy"


def late(c):
    """A collection that arrived after the freeze: only its own files, no change of the frozen ones."""
    o = RES / "features_late.json"; assert (RES / "choices.json").exists() and not o.exists(); f = sorted((PRIV / "test").glob(f"{c}_*.npz")); assert len(f) == 5; save(o, {"collection": c, "utc": time.strftime("%F %H:%M", time.gmtime()), "inputs_sha256": {str(p): lc.sha_file(p) for p in f}, "without_a_lesion_mask": int(np.load(PRIV / f"test/{c}_masks224.npz")["empty"].sum()), "images": len(np.load(PRIV / f"test/{c}_PD_w.npz")["keys"])}); print("LATE_DONE", c)


def frozen(c):
    git("fetch", "-q", "origin", eb.BRANCH); pushed(RES / "choices.json"); ch = json.load(open(RES / "choices.json")); I = dict(ch["inputs_sha256"]); l = RES / "features_late.json"
    if l.exists(): pushed(l); I.update(json.load(open(l))["inputs_sha256"])
    assert ch["protocol_sha256"] == lc.sha_file(eb.DOC / "PROTOCOL.md") and all(lc.sha_file(ROOT / p) == h for p, h in ch["code_sha256"].items()), "code or protocol changed after the freeze"
    for p in (PRIV / "test").glob(f"{c}_*.npz"): assert I[str(p)] == lc.sha_file(p), p
    return ch


def blocks(c, enc, arm, ids):
    z = {q: np.load(PRIV / f"test/{c}_{enc}_{q}.npz") for q in ("w", "crop")}; B = []
    for q, d in z.items():
        if q == "crop" and arm != "T5": continue
        j = {k: i for i, k in enumerate(d["keys"].astype(str))}; F = d["F"][[j[i] for i in ids]].astype(np.float64); w = eb.ENCODERS[enc]; B += [F[:, k] for k in range(4)] if q == "w" else [F[:, :w], F[:, w:]]
    return B


def score(c):
    o = RAW / f"{c}.csv.gz"; mk = RES / f"scored/{c}.started"; assert not mk.exists() and not o.exists(), "already started once; not scored again"; ch = frozen(c); m = R84.mods(); t = eb.test_list(c); have = set(np.load(PRIV / f"test/{c}_PD_w.npz")["keys"].astype(str)); t = t[t.image.isin(have)].reset_index(drop=True); P = {}
    for k in MODELS: f = HEADS / f"{k.replace('|', '_')}.npz"; assert lc.sha_file(f) == ch["classifiers"][k]["choice"]["head_sha256"]; P[k] = dict(np.load(f))
    S = {k: cm.predict(m, P[k], blocks(c, *k.split("|"), t.image))[:, 1] for k in MODELS}; start(mk); t["label"] = eb.test_labels(c, t.image); o.parent.mkdir(parents=True, exist_ok=True); t.assign(**S).to_csv(o, index=False); print("SCORED", c, len(t), "images; no number shown", flush=True)


# ------------------------------------------------------------------ from the predictions
def publish():
    """Neutral numbers in a private random order; the same neutral case number in both Derm7pt files.  PH2's terms forbid redistribution: only its bootstrap draws are committed."""
    assert all((RAW / f"{c}.csv.gz").exists() for c in eb.COLL), "a collection is missing"; PRED.mkdir(parents=True, exist_ok=True); g = np.random.default_rng(int.from_bytes(os.urandom(8), "little")); flag = json.load(open(PRIV / "near_duplicates_flagged.json")); T = {c: pd.read_csv(RAW / f"{c}.csv.gz", dtype={"image": str, "unit": str}, float_precision="round_trip") for c in eb.COLL}
    for fam in (("Derm7pt-D", "Derm7pt-C"), ("PAD",), ("PH2",)):
        u = sorted({q for c in fam for q in T[c].unit}); U = dict(zip(u, g.permutation(len(u)) + 1))
        for c in fam:
            t = T[c]; t = t.assign(near_duplicate=t.image.isin(flag[c]).astype(int), unit=[f"{fam[0].split('-')[0]}_unit_{U[q]:04d}" for q in t.unit]).iloc[g.permutation(len(t))].reset_index(drop=True); t["image"] = [f"{c}_{i + 1:04d}" for i in range(len(t))]; t = t[["image", "unit", "label", "near_duplicate", *MODELS]]
            t.to_csv((PRIV if c == "PH2" else PRED) / f"{c}.csv.gz", index=False)
    np.savez_compressed(PRED / "PH2_draws.npz", **collect("PH2", pd.read_csv(PRIV / "PH2.csv.gz", float_precision="round_trip"))); save(PRED / "manifest.json", {p.name: lc.sha_file(p) for p in sorted(PRED.glob("*.*z"))}); print("PUBLISHED", [p.name for p in PRED.iterdir()])


def thresholds(): return {k: q["choice"]["threshold"] for k, q in json.load(open(RES / "choices.json"))["classifiers"].items()}


def poisson(units, seed, n=eb.N_BOOT, chunk=250):
    """fc.boot_weighted's own draws: (n, units) weights, units sorted."""
    ids = sorted(set(units)); g = np.random.default_rng(seed); W = []
    for b in range(0, n, chunk): B = min(chunk, n - b); W.append(g.poisson(1.0, size=(B, len(ids))).astype(np.float64)); g.multinomial(1, np.ones(1), size=B)
    j = {u: i for i, u in enumerate(ids)}; return np.concatenate(W)[:, [j[u] for u in units]]


def collect(c, t):
    """All aggregates of one collection: points and draws of the AUROC (all images, without near-duplicates) and of the four measures at two thresholds."""
    o = {"n": np.array([len(t), int(t.label.sum()), t.unit.nunique(), int(t.near_duplicate.sum())])}; th = thresholds()
    for s, d in (("all", t), ("without", t[t.near_duplicate == 0])): p, D = eb.draws(d, MODELS, seed=eb.seed_of(c)); o.update({f"auroc|{s}|{k}": np.r_[p[k], D[k]] for k in MODELS})
    W = np.vstack([np.ones(len(t)), poisson(t.unit.tolist(), eb.seed_of(c))]); y = t.label.to_numpy() == 1
    for k in MODELS:
        for w, h in (("0.5", .5), ("validation", th[k])):
            q = t[k].to_numpy() > h; tp, fn, tn, fp = (W @ z.astype(float) for z in (y & q, y & ~q, ~y & ~q, ~y & q)); M = FB.ratios(tp, fn, tn, fp); o.update({f"{a}|{w}|{k}": np.asarray(M[a]) for a in list(M)[:4]})
    return o


def compute():
    G = {c: dict(np.load(PRED / "PH2_draws.npz")) if c == "PH2" else collect(c, pd.read_csv(PRED / f"{c}.csv.gz", float_precision="round_trip")) for c in eb.COLL}; rows, meas = [], []; mean = lambda q: np.mean([G[c][q] for c in eb.COLL], 0)
    for s in ("all", "without"):
        A = {(k, c): G[c][f"auroc|{s}|{k}"] for k in MODELS for c in eb.COLL} | {(k, "Mean"): mean(f"auroc|{s}|{k}") for k in MODELS}; im = "all images" if s == "all" else "without near-duplicates"
        for (k, c), a in A.items(): rows.append(eb.row(a[0], a[1:], 95.0, kind="auroc", images=im, collection=c, quantity=label(k)))
        for e in eb.ENCODERS:
            for b in ("N0", "T4", "RW-all"):
                for c in (*eb.COLL, "Mean"): d = A[(f"{e}|T5", c)] - A[(f"{e}|{b}", c)]; rows.append(eb.row(d[0], d[1:], 95.0, kind="contrast", images=im, collection=c, quantity=f"T5 - {b}, {eb.NAMES[e]}"))
        for k in MODELS: d = A[(k, "Mean")] - eb.BEST; rows.append(eb.row(d[0], d[1:], 95.0, kind="against 0.8577", images=im, collection="Mean", quantity=label(k)))
        if s == "all": z = A
    p1 = eb.row((z[("PD|T5", "Mean")] - eb.BEST)[0], (z[("PD|T5", "Mean")] - eb.BEST)[1:], eb.LEVEL, kind="primary", images="all images", collection="Mean", quantity="P1: T5, PanDerm-L - 0.8577"); d = z[("PD|T5", "Mean")] - z[("PD|N0", "Mean")]; p2 = eb.row(d[0], d[1:], eb.LEVEL, kind="primary", images="all images", collection="Mean", quantity="P2: T5 - N0, PanDerm-L")
    two = pd.concat([pd.read_csv(PRED / f"Derm7pt-{q}.csv.gz", float_precision="round_trip") for q in "DC"]); u = dict(zip(two.image, two.unit)); C = {(q, k): (t.image.tolist(), t.label.to_numpy(), t[k].to_numpy(), np.ones(len(t))) for q, t in two.groupby(two.image.str[:9]) for k in ("PD|T5", "PD|N0")}; _, J = eb.L.boot_weighted(u, C, n=eb.N_BOOT, seed=eb.seed_of("Derm7pt-D"))        # both images of a Derm7pt case drawn together
    jm = {k: (J[("Derm7pt-D", k)] + J[("Derm7pt-C", k)] + z[(k, "PAD")][1:] + z[(k, "PH2")][1:]) / 4 for k in ("PD|T5", "PD|N0")}; note = "check: Derm7pt cases drawn together for both collections"; rows += [p1, p2, eb.row(p1["estimate"], jm["PD|T5"] - eb.BEST, eb.LEVEL, kind="check", images=note, collection="Mean", quantity=p1["quantity"]), eb.row(p2["estimate"], jm["PD|T5"] - jm["PD|N0"], eb.LEVEL, kind="check", images=note, collection="Mean", quantity=p2["quantity"])]
    for k in MODELS:
        for w in ("0.5", "validation"):
            for a in FB.METRICS[:4]:
                q = f"{a}|{w}|{k}"
                for c in (*eb.COLL, "Mean"): x = mean(q) if c == "Mean" else G[c][q]; meas.append(eb.row(x[0], x[1:], 95.0, measure=a, threshold=w, collection=c, classifier=label(k)))
    n0 = z[("PD|N0", "Mean")][0]; w = eb.wording(p1, p2, n0 > eb.BEST); V = {"P1": {**p1, "result": "pass" if p1["ok"] and p1["lo"] > 0 else "fail"}, "P2": {**p2, "result": "pass" if p2["ok"] and p2["lo"] > 0 else "fail"}, "N0_PanDerm-L_mean": float(n0), "N0_above_0.8577": bool(n0 > eb.BEST), "wording_P1": w[0], "wording_P2": w[1], "main_table_and_abstract": bool(p1["ok"] and p2["ok"] and p1["lo"] > 0 and p2["lo"] > 0), "counts": {c: dict(zip(("images", "melanomas", "units", "near_duplicates"), map(int, G[c]["n"]))) for c in eb.COLL}, "published_higher_than_T5": {c: [p for p, v in eb.PUBLISHED.items() if v[i] / 100 > z[("PD|T5", c)][0]] for i, c in enumerate((*eb.COLL, "Mean"))}}
    return pd.DataFrame(rows), pd.DataFrame(meas), V, tables(z, V)


def tables(z, V):
    cols = (*eb.COLL, "Mean"); T = [(label(k), [100 * z[(k, c)][0] for c in cols]) for k in MODELS] + [(f"{p} (published)", list(v)) for p, v in eb.PUBLISHED.items()]; best = [max(round(r[1][i], 2) for r in T) for i in range(5)]
    f = lambda v, i: f"**{v:.2f}**" if round(v, 2) == best[i] else f"{v:.2f}"; o = ["# A85: AUROC in %, trained on ISIC 2019 (bias 0, split 1)", "", "| Classifier | " + " | ".join(cols) + " |", "|---|" + "---|" * 5] + [f"| {n} | " + " | ".join(f(v, i) for i, v in enumerate(r)) + " |" for n, r in T]
    return "\n".join(o + ["", "Bold: highest value of the column.  Published values: Table 1 of APDG (MICCAI 2026); other encoder and training.", ""])


def write(D): a, b, v, t = compute(); a.to_csv(D / "results.csv", index=False); b.to_csv(D / "measures.csv", index=False); save(D / "verdict.json", v); (D / "TABLES.md").write_text(t); return v, t


def stats(): v, t = write(RES); print(t); print(json.dumps(v, indent=1))


def verify():
    import tempfile
    with tempfile.TemporaryDirectory() as d: write(Path(d)); [print("IDENTICAL" if (Path(d) / f).read_bytes() == (RES / f).read_bytes() else "DIFFERENT", f) for f in ("results.csv", "measures.csv", "verdict.json", "TABLES.md")]


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])

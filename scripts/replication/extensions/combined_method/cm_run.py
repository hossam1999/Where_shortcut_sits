"""A84, all steps after the features (CPU, float64, CUDA hidden).
    python cm_run.py inventory                       reused files by hash; committed T4 and RW-all numbers reproduced from results/predictions/ -> inventory.json
    python cm_run.py select <set> <split> <arm>      the whole grid of one arm on training and validation rows; arms V1 V2 V3 T3 T4 RW-all
    python cm_run.py refit <set> <split>             Part 3: T3 and T4 at their recorded settings (stages.fit8)
    python cm_run.py nine <split> plain|erase        Part 6: T4-9-Z plus weights, its own grid, clean validation weighted F1
    python cm_run.py table                           balanced validation AUROC of every version and set, and the version the rule gives
CM_THREADS sets the threads of one process (default 4)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = os.environ.get("CM_THREADS", "4")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import cm, cm_sets as Q; lc, N, H, L, ROOT = cm.lc, cm.N, cm.H, cm.fc, cm.ROOT; import fc_run as A83; A77 = A83.A77; git, save = A77.git, A83.save
SEL = cm.PRIV / "select"; HEADS = cm.PRIV / "heads"; name = lambda s, k, a: f"{s}_{k}_{a}"


def mods(): m = lc.cpu_mods(); m.torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); return m


# ------------------------------------------------------------------ step 1
def features_bcn():
    P = [Q.D / f"final/pd/{q}.npz" for q in ("bcn", "bcnloc_inside", "bcnloc_outside")] + [Q.D / f"v7l_p1/zoom_{q}.npy" for q in ("bcn", "bcnloc_inside", "bcnloc_outside")] + [Q.D / "v7l_p1/disc_table.csv"]; return {str(p): lc.sha_file(p) for p in P}


def inventory():
    i = {**cm.el.inventory(), **A83.reused_features()}; n = json.load(open(N.RES / "choices.json"))["inputs_sha256"]; a = json.load(open(cm.el.A74C))["datasets"]["HIBA"]["features_sha256"]; want = {**{N.PRIV / f"pd/n19_{v}.npz": n[f"pd/n19_{v}.npz"] for v in lc.POS}, **{cm.el.HIBA / f"pd/HIBA_{v}.npz": a[f"pd/HIBA_{v}.npz"] for v in cm.VIEWS}}
    c = json.load(open(ROOT / "results/extensions/cpt_20261222/choices.json")); c5 = {k: v for k, v in c["inputs_sha256"].items() if "cbd" in str(k)}; now = {k: lc.sha_file(next(p for p in (Path(k), Q.D / "final/pd" / Path(k).name, Q.CBD / Path(k).name) if p.exists())) for k in c5 if any(p.exists() for p in (Path(k), Q.D / "final/pd" / Path(k).name, Q.CBD / Path(k).name)) and isinstance(c5[k], str)}
    for p, h in want.items(): assert lc.sha_file(p) == h, f"{p} differs from the frozen hash"; i[str(p)] = h
    assert all(now[k] == c5[k] for k in now), "an ISIC 2018 input differs from A75's"; i.update({f"A75 {k}": v for k, v in now.items()}); own = features_bcn(); own.update({str(p): lc.sha_file(p) for p in (Q.D / "final/pd/cbdloc_inside.npz", Q.D / "final/pd/cbdloc_outside.npz")}); print("INVENTORY_OK", len(i), "files equal their frozen hashes;", len(own), "files of A80 / A75 hashed now", flush=True)
    M = json.load(open(cm.fo.PRED / "manifest.json"))["files"]; assert all(cm.fo.sha(cm.fo.PRED / f) == q["sha256"] for f, q in M.items()); import fo_check as K; R = K.A75() + K.A77() + K.A79() + [r for r in K.A74() if r["contrast"].startswith("HIBA")]; assert all(r["equal"] for r in R), [r for r in R if not r["equal"]]
    old = pd.read_csv(L.RES / "results.csv"); old = old[(old.part.astype(str) == "3") & (old.kind == "auroc")]; out = []
    for b, f in (("2018", "part3_2018"), ("2019", "part3_2019")):
        d = A83.base3(b); new = pd.read_csv(cm.fo.PRED / f"A83_final_checks/part3_isic{b}_traps.csv.gz", dtype={"image": str}, float_precision="round_trip"); keep = [q for q in d.columns if q in new.columns]; z = pd.concat([d[keep], new[keep]]); g = [r for r in getattr(L, f)(z) if r["kind"] == "auroc" and r["quantity"].split(",")[0] in ("T4", "RW-all", "N1", "N0")]
        for r in g:
            w = old[(old.quantity == r["quantity"]) & (old.benchmark == r["benchmark"])]; assert len(w) == 1; w = w.iloc[0]; out += [{"study": "A83", "contrast": f"{r['benchmark']} {r['quantity']}", "number": q, "recomputed": float(r[q]), "reported": float(w[q]), "difference": float(r[q]) - float(w[q]), "equal": abs(float(r[q]) - float(w[q])) < 1e-9} for q in ("estimate", "lo95", "hi95")]
    assert len(out) == 24 and all(r["equal"] for r in out), out; save(cm.RES / "inventory.json", {"utc": time.strftime("%F %H:%M", time.gmtime()), "files_equal_to_their_frozen_hash": i, "files_hashed_now": own, "trap_set_files_sha256": A83.trap_files(), "reproduced": R + out})
    print("REPRODUCED", len(R + out), "numbers; largest difference", max(abs(r["difference"]) for r in R + out)); print(pd.DataFrame(out)[lambda d: d.number == "estimate"][["contrast", "recomputed"]].to_string(index=False))


# ------------------------------------------------------------------ step 4: selection
def keep(m, n, P, V, s):
    """Write one classifier; the stored copy must give the fitted one's validation scores back."""
    f = HEADS / f"{n}.npz"; f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, **P); assert np.array_equal(cm.predict(m, dict(np.load(f)), V), cm.predict(m, P, V)); return lc.sha_file(f)


def select(s, k, arm):
    k = k if s == "hair" else int(k); nm = name(s, k, arm); o = SEL / f"{nm}.json"; assert k in Q.SPLITS[s] and not o.exists() and not (cm.RES / "choices.json").exists(); t0 = time.time(); m = mods(); out = {"set": s, "split": k, "arm": arm}
    if arm == "RW-all":                                                             # A83's own rule and code: unmodified images, C by the validation AUROC
        R, _ = Q.raw(m, s, k, clean_only=True); c, g, h = L.fit_baseline(m, "RW-all", R, None, None); c["head_sha256"] = keep(m, nm, N.pack(h, lambda q: q), R["clean"](R["va"]), None); out.update(choice=c, grid=g)
    else:
        R, va = Q.raw(m, s, k, crop=cm.ARMS[arm][2]); res, rep, get = cm.fit_arm(m, R, arm, va); out.update(info=res["info"], training_ids_sha256=lc.sha_text(np.asarray(R["ids"])[R["tr"]]), grid=rep); V = R["clean"](R["va"])
        rules = {"balanced": "balanced"} if arm in cm.VERSIONS else {"plain": "plain", "balanced": "balanced"}                              # T3, T4: their own rule; T4-bal: the balanced score
        for r, q in rules.items():
            c = cm.choose(m, res[q], res["fails"]); out[f"choice_{r}"] = c
            if c["C"] is not None: c["head_sha256"] = keep(m, f"{nm}_{r}", get((c["lambda"], c["C"])), V, c)
        w = Q.recorded(s, k, arm) if arm in ("T3", "T4") else None
        if w: c = out["choice_plain"]; out["recorded"] = {**w, "score_at_recorded_setting_now": res["plain"][(w["lambda"], w["C"])], "same_setting": [c["lambda"], c["C"]] == [w["lambda"], w["C"]]}
    out["seconds"] = round(time.time() - t0); save(o, out); c = out.get("choice_balanced", out.get("choice")); print("SELECT_DONE", nm, {q: c.get(q) for q in ("lambda", "C", "score", "val_auroc", "status")}, out.get("recorded"), f"{time.time() - t0:.0f}s; peak {A77.peak():.1f} GB", flush=True)


# ------------------------------------------------------------------ fits that need no choice of version: T3 and T4 at their recorded settings (Part 3)
def refit(s, k):
    """The committed code (stages.fit8) at the recorded setting, on the same features as the versions."""
    k = int(k); m = mods(); o = SEL / f"refit_{s}_{k}.json"; assert s in ("BCN20000", "PAD", "HAM10000") and not o.exists() and not (cm.RES / "choices.json").exists(); R, _ = Q.raw(m, s, k); S = m.St.a8_sets(s, raw=[R])[0]; out = {"set": s, "split": k, "arms": {}}; t0 = time.time()
    for a in ("T3", "T4"):
        w = Q.recorded(s, k, a); h, tf, v = m.St.fit8(a, S, w["C"], w["lambda"]); mf = m.X.material_failure(h); assert not mf, mf; P = N.pack(h, tf); V = R["clean"](R["va"]); assert np.abs(cm.predict(m, P, V) - h.predict_proba(tf(V))).max() < 1e-12
        out["arms"][a] = {"lambda": w["lambda"], "C": w["C"], "val_recorded": w["val"], "val_now": float(np.mean(list(v.values()))), "originals_now": S["n_orig"], "originals_recorded": w["n_originals"], "n_iter": h.n_iter, "head_sha256": keep(m, f"refit_{s}_{k}_{a}", P, V, None)}
    save(o, out); print("REFIT_DONE", s, k, {a: (round(q["val_recorded"], 4), round(q["val_now"], 4)) for a, q in out["arms"].items()}, f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ nine diagnoses: T4-9-Z plus weights (erasure only if V2 is the chosen version)
def nine(split, erase):
    erase = {"plain": False, "erase": True}[erase]; o = SEL / f"nine_{split}_{'erase' if erase else 'plain'}.json"; assert not o.exists() and not (cm.RES / "choices.json").exists(); t0 = time.time(); m = mods(); sys.path.insert(0, str(cm.EXT / "final_outputs")); import fo_bcn as F; common, core, bench, ad = F.tools(); assert cm.GRID9 == tuple(bench.GRID)
    d = common.load_df(); ix = common.split_idx(d, common.fold_ids(d), split); tr, va = ix["train"], ix["val"]; X = F.Blocks(cm.VIEWS, d); y = d.label.to_numpy().astype(int); good = X.feasible[tr]; orig, w, trip = bench.prepare(y[tr], good); fl, _ = common.flags(d.iloc[tr]); u, wi = cm.rake_labels(m, fl, y[tr]); assert np.allclose(w, 1 / np.bincount(orig)[orig])
    B = [np.concatenate(t) for t in zip(X.get("clean", tr), X.get("inside", tr[good]), X.get("outside", tr[good]))]; A = np.column_stack((np.arange(len(orig)) >= len(tr), fl[orig])).astype(int); e, used = None, []
    if erase: used = common.eligible(A, y[tr][orig]); q = ad.leace_state(np.concatenate(B, 1), y[tr][orig], A[:, used]); e = (q["mu"], q["L"], q["R"]); B = cm.apply(e, B)
    h = core.PairHead(1.0).fit_stats(B); x = h.features(B); del B; G = cm.fit_grid(m, x, y[tr][orig], orig, trip, u, list(cm.GRID9), K=9, maxiter=500); del x; V = h.features(cm.apply(e, X.get("clean", va))); T = []
    for (l, C), r in G.items(): ok = r["converged"] and np.isfinite(r["W"]).all(); T.append({"lambda": l, "C": C, "wf1": bench.wf1(y[va], bench.predict(V, r["W"])) if ok else None, "n_iter": r["n_iter"], "message": r["message"]})
    c = bench.choose(T); P = cm.pack(h.stats, G[(c["lambda"], c["C"])]["W"], e, list(map(int, used))); f = HEADS / f"nine_{split}_{'erase' if erase else 'plain'}.npz"; f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, **P)
    save(o, {"set": "nine", "split": split, "erase": erase, "choice": {**c, "head_sha256": lc.sha_file(f)}, "grid": T, "training_weights": wi, "erased": P["used"].tolist(), "originals": len(tr), "with_copies": len(trip), "validation_images": len(va), "seconds": round(time.time() - t0)}); print("NINE_DONE", split, c, f"{time.time() - t0:.0f}s; peak {A77.peak():.1f} GB", flush=True)


def version_table():
    T = {}
    for v in cm.VERSIONS:
        for s in cm.SETS:
            f = [SEL / f"{name(s, k, v)}.json" for k in Q.SPLITS[s]]
            if all(p.exists() for p in f): c = [json.load(open(p))["choice_balanced"] for p in f]; T.setdefault(v, {})[s] = float(np.mean([q["score"] if q["C"] is not None else np.nan for q in c]))
    return T


def table():
    T = version_table(); print(pd.DataFrame(T).reindex(cm.SETS).round(5).to_string())
    if all(len(T.get(v, {})) == len(cm.SETS) for v in cm.VERSIONS): print("CHOICE", *cm.choose_version(T))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])

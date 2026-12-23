"""A81 step 4 (CPU, float64, 4 threads per process, CUDA hidden).
    python el_run.py select HIBA DINO 0        A1-in and A1-out of one fold (lc.select_a1): training and validation rows only
    python el_run.py select hair DINO 0 inside M0 and N0 of one fold and training position (hl.fit_arm): training and validation rows only
    python el_run.py freeze DINO               choices_DINO.json (commit and push it next)
    python el_run.py score HIBA DINO           one of the four tests, once, behind a start marker, only if the pushed choices file is identical
    python el_run.py publish DINO              results/predictions/A81_encoder_location (A80's columns)
    python el_run.py stats | verify            from the committed predictions"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import el as L; lc, H, N, fo = L.lc, L.H, L.N, L.fo; import n19_run as A77
CODE = ("el.py", "el_prep.py", "el_run.py"); X = "scripts/replication/extensions/"; REUSED = tuple(X + p for p in ("loc_confirm/lc.py", "hair_location/hl.py", "hair_location/hl_prep.py", "hair_location/hl_run.py", "natural19/n19.py", "natural19/n19_run.py", "natural19/n19_prep.py", "a7_a8_pad/core.py", "a7_a8_pad/stages.py", "final_outputs/fo.py", "final_outputs/fo_binary.py")) + tuple("scripts/replication/" + p for p in ("final/ablate.py", "final/dlsame.py", "v8/v8feats.py", "arm_v3/armv3.py", "v17/v17feat.py", "v7l_p1/boot.py"))
HAIR = [(k, t) for k in range(5) for t in H.POSITIONS]; git, plain = A77.git, None


def sel_file(part, enc, k, t=""): return L.PRIV / f"select/{part}_{enc}_{k}{'_' + t if t else ''}.json"


def head_file(enc, k, t, a): return L.PRIV / f"heads/hair_{enc}_{k}_{t}_{a}.npz"


def choices_file(enc): return L.RES / f"choices_{enc}.json"


def save(o, d): import n19_stats; o.parent.mkdir(parents=True, exist_ok=True); o.write_text(json.dumps(n19_stats.plain(d), indent=1, default=str))


# ------------------------------------------------------------------ selection
def select_disc(m, F, k): c = {}; g = {}; [(c.__setitem__(n, r[0]), g.__setitem__(n, r[1])) for v, n in (("inside", "A1-in"), ("outside", "A1-out")) for r in [lc.select_a1(m, F, k, v)]]; return c, g


def select_hair(m, enc, k, t, tr, va, st):
    ch, grid, size = {}, {}, {}
    for a in L.ARMS:
        c, g, best, R = H.fit_arm(m, a, tr, va, st, f"{enc}_{k}_{t}", None); grid[a] = g; y = R["y"]; size[a] = {"train": len(R["tr"]), "train_melanoma": int(y[R["tr"]].sum()), "val": len(R["va"]), "val_melanoma": int(y[R["va"]].sum()), "training_ids_sha256": lc.sha_text(np.asarray(R["ids"])[R["tr"]])}
        if best is not None:
            h, tf = best; f = head_file(enc, k, t, a); f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, **N.pack(h, tf)); V = R["clean"](R["va"]); assert np.array_equal(N.predict(m, dict(np.load(f)), V), h.predict_proba(tf(V))[:, 1]) and not list(h.used); c.update(head_sha256=lc.sha_file(f))
        ch[a] = c
    return ch, grid, size


def select(part, enc, k, t=""):
    k = int(k); t0 = time.time(); o = sel_file(part, enc, k, t); assert not o.exists() and not choices_file(enc).exists(); assert json.load(open(L.RES / f"features_{enc}.json"))["features_sha256"] == L.feature_hashes(enc), "features changed"; m = lc.cpu_mods(); m.torch.set_num_threads(4)
    if part == "HIBA": F = L.disc_feats(enc); ch, grid = select_disc(m, F, k); r = lc.split_rows(F.fold, k); size = {s: {"images": len(r[s]), "melanoma": int(F.y[r[s]].sum())} for s in ("train", "val")}
    else: e = L.main_design(); e = e[e.fold == k]; tr, va = (e[e.set == f"{s}_{t}"].reset_index(drop=True) for s in ("train", "val")); ch, grid, size = select_hair(m, enc, k, t, tr, va, L.hair_store(enc, set(tr.image) | set(va.image)))
    save(o, {"part": part, "encoder": enc, "fold": k, "position": t, "choices": ch, "grid": grid, "sizes": size, "seconds": round(time.time() - t0)}); print("SELECT_DONE", part, enc, k, t, {a: {q: c.get(q) for q in ("alpha", "C", "val_auroc", "status", "n_failed_candidates")} for a, c in ch.items()}, f"{time.time() - t0:.0f}s", flush=True)


def freeze(enc):
    o = choices_file(enc); assert not o.exists(); here = [str((L.HERE / c).relative_to(L.ROOT)) for c in CODE]; assert not git("status", "--porcelain", "--", *here, *REUSED, str(L.DOC / "PROTOCOL.md")), "commit the code first"
    f = json.load(open(L.RES / f"features_{enc}.json")); assert f["features_sha256"] == L.feature_hashes(enc); inv = L.inventory(); S = {"HIBA": [json.load(open(sel_file("HIBA", enc, k))) for k in range(5)], "hair": [json.load(open(sel_file("hair", enc, k, t))) for k, t in HAIR]}; bad = [(s["part"], s["fold"], s["position"], a, c["status"]) for q in S.values() for s in q for a, c in s["choices"].items() if c["status"] != "ok"]; assert not bad, bad
    a79 = json.load(open(L.A79C))["sets"]
    for s in S["hair"]:
        for a in L.ARMS: assert s["sizes"][a]["training_ids_sha256"] == a79[f"main_{s['fold']}_{s['position']}"]["originals"][a]["training_ids_sha256"], "training images differ from A79"
    save(o, {"study": "A81 ENCLOC-20261223-v1", "encoder": L.ENC[enc]["name"], "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(L.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(L.ROOT / c) for c in [*here, *REUSED]}, "reused_files_sha256": inv, "features_sha256": f["features_sha256"], "weights": f["sha256"], "grids": {"A1": {"alpha": lc.ALPHAS, "C": lc.CS}, "M0, N0": {"C": lc.CS}}, "primary_interval": L.LEVEL, "bootstrap": {"draws": lc.N_BOOT, "min_valid": L.MIN_VALID, "seed HIBA": lc.SEED, "seed hair": H.SEED}, "selection": S}); print("FROZEN", enc, lc.sha_file(o), flush=True)


# ------------------------------------------------------------------ one scoring run per test
def frozen(enc):
    rel = choices_file(enc).relative_to(L.ROOT); git("fetch", "-q", "origin", L.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (L.ROOT / rel).read_bytes(), "the choices file is not the pushed copy"; ch = json.load(open(L.ROOT / rel))
    assert ch["protocol_sha256"] == lc.sha_file(L.DOC / "PROTOCOL.md") and all(lc.sha_file(L.ROOT / c) == h for c, h in ch["code_sha256"].items()) and ch["features_sha256"] == L.feature_hashes(enc) and ch["reused_files_sha256"] == L.inventory(), "code, protocol or inputs changed after the freeze"; return ch


def marker(part, enc, root=None): return Path(root or L.RES / "scored") / f"{part}_{enc}.started"


def raw_file(part, enc): return L.PRIV / f"scores/{part}_{enc}.csv.gz"


def disc_heads(m, F, S):
    """Refit of the chosen settings on the training folds; the weights must equal those recorded at selection."""
    out = {}
    for s in S:
        for v, n in (("inside", "A1-in"), ("outside", "A1-out")): c = s["choices"][n]; h = lc.fit_a1(m, F, s["fold"], v, c["alpha"], c["C"]); assert lc.sha_array(h.m.weights) == c["weights_sha1"], f"{n} fold {s['fold']}: refit differs"; out[(s["fold"], n)] = h
    return out


def disc_predict(F, G):
    out = []
    for (k, n), h in G.items():
        te = lc.split_rows(F.fold, k)["test"]; pres = F.rev[te]
        for v in ("outside", "inside", "clean"): out.append(pd.DataFrame({"fold": k, "model": n, "train_condition": "disc inside" if n == "A1-in" else "disc outside", "test_condition": L.INV[v], "image": F.ids[te], "score": h.predict_proba(F.masked(v, te, pres))[:, 1]}))
    return pd.concat(out)


def score(part, enc):
    assert not marker(part, enc).exists() and not raw_file(part, enc).exists(), "already started once; not scored again"; ch = frozen(enc); m = lc.cpu_mods(); m.torch.set_num_threads(4); L.reproduce(); print("PanDerm-L reproduced before scoring", flush=True)
    if part == "HIBA": F = L.disc_feats(enc); G = disc_heads(m, F, ch["selection"]["HIBA"]); A77.start(marker(part, enc)); P = disc_predict(F, G)
    else:
        W = {}
        for s in ch["selection"]["hair"]:
            for a in L.ARMS: f = head_file(enc, s["fold"], s["position"], a); assert lc.sha_file(f) == s["choices"][a]["head_sha256"]; W[(s["fold"], s["position"], a)] = dict(np.load(f))
        e = L.main_design(); e = e[e.set.isin(H.TEST_SETS)]; st = L.hair_store(enc, set(e.image)); A77.start(marker(part, enc)); out = []
        for (k, t, a), w in W.items(): im = sorted(set(e.image[e.fold == k])); out.append(pd.DataFrame({"fold": k, "model": a, "train_condition": f"hair {t}", "image": im, "score": N.predict(m, w, st.w("masked" if a == "M0" else "clean", im))}))
        P = pd.concat(out)
    assert np.isfinite(P.score).all(); o = raw_file(part, enc); o.parent.mkdir(parents=True, exist_ok=True); t = o.with_name("tmp_" + o.name); P.to_csv(t, index=False); os.replace(t, o); print("SCORED", part, enc, len(P), "rows", lc.sha_file(o), flush=True)


def publish(enc):
    f = L.PRED / "manifest.json"; M = json.load(open(f)) if f.exists() else {"script": X + "encoder_location/el_run.py", "files": {}}
    for part in L.PARTS:
        k = f"{part}/{enc}.csv.gz"; assert k not in M["files"]; q = pd.read_csv(raw_file(part, enc), dtype={"image": str}, float_precision="round_trip"); q["image"] = q.image.str.replace(r"\.\w+$", "", regex=True); d = L.public(part, enc, q); h = fo.write_gz(d, L.pred_file(part, enc)); M["files"][k] = {"rows": len(d), "images": int(d.image.nunique()), "columns": list(d.columns), "sha256": h, "bytes": L.pred_file(part, enc).stat().st_size}; print("PUBLISHED", k, len(d))
    f.write_text(json.dumps(M, indent=1))


def compute(): E = [e for e in L.ENC if all(L.pred_file(p, e).exists() for p in L.PARTS)]; import n19_stats; return n19_stats.plain({p: L.analyse(p, {e: L.load(p, e) for e in ["PD", *E]}) for p in L.PARTS})


def stats(): save(L.RES / "stats.json", compute()); print("STATS_DONE")


def verify(): assert json.dumps(json.loads(json.dumps(compute())), sort_keys=True) == json.dumps(json.load(open(L.RES / "stats.json")), sort_keys=True), "differs"; print("IDENTICAL statistics recomputed from the committed predictions")


if __name__ == "__main__": {"select": select, "freeze": freeze, "score": score, "publish": publish, "stats": stats, "verify": verify}[sys.argv[1]](*sys.argv[2:])

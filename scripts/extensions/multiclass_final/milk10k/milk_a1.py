"""Addendum A1 to MILK-T4-20261220-v1 (append-only; milk.py itself is unchanged, sha 28ec61c7...).
Changes: (1) cost ceiling 25 -> 26 (author, 2026-12-20); deadline END unchanged unless the author extends it (then set here, dated);
(2) model-blind audit (exact duplicates, eleven classes per training fold, rare-class support, cross-dataset overlap with BCN20000);
(3) Route A = T4-LP 'location' block appended to the post-LEACE features (local map fitted on each fold's training rows only, groups =
lesion IDs joined by exact-duplicate links, package parameters), everything else as registered; Route B = milk.py unchanged;
(4) descriptive per-class report for the selected setting (F1, recall, support, predicted counts). No other change.
    audit | feat | dev --route A|B --fold f | select --route A|B | report --route A|B | final --route A|B | predict --route A|B --seal S
"""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/milk10k_v1"); import milk as M
M.CAP = 26.0                                    # A1 (author-authorized cumulative ceiling incl. US$1 reserve)
END_EXTENSION = None                            # set only after the author authorizes a later deadline (dated note in the addendum)
if END_EXTENSION: M.END = END_EXTENSION
M.STAGE_H.update({"audit": 0.2, "report": 0.1})
OUT_A = M.OUT / "route_a"; LPDIR = "/workspace/t4lp_v1"


def audit():
    M.guard("audit", 1.0); d = pd.read_csv(M.OUT / "table.csv"); tr, f = M.folds(d)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex: h = list(ex.map(M.sha, d.file, chunksize=64))
    d["sha"] = h; M.save(M.OUT / "image_sha256.npz", {"key": d.key.to_numpy().astype(str), "sha256": np.asarray(h, dtype=str)})
    dup = d[d.duplicated("sha", keep=False)]
    groups = dup.groupby("sha").agg(n=("key", "size"), lesions=("lesion_id", "nunique"), parts=("part", lambda s: ",".join(sorted(set(s)))))
    tr_lab = tr.drop_duplicates("lesion_id"); folds_cls = []
    for k in range(M.NFOLD):
        les_tr = set(tr.lesion_id[f != k]); c = np.bincount(tr_lab[tr_lab.lesion_id.isin(les_tr)].y, minlength=M.K)
        cv = np.bincount(tr_lab[~tr_lab.lesion_id.isin(les_tr)].y, minlength=M.K); folds_cls.append({"fold": k, "train_lesions_by_class": c.tolist(), "val_lesions_by_class": cv.tolist(), "all_11_in_train": bool((c > 0).all())})
    # cross-dataset overlap with BCN20000 (model-blind): ISIC identifiers, exact bytes, PanDerm-L feature cosine >= 0.99
    bh = np.load("/workspace/data/extensions/t4lp_v1/image_sha256.npz"); bcn_ids = {Path(n).stem for n in bh["image"]}
    id_overlap = d[d.key.isin(bcn_ids)].groupby("part").size().to_dict(); byte_overlap = d[d.sha.isin(set(bh["sha256"]))].groupby("part").size().to_dict()
    zm = np.load(M.OUT / "pd/milk_clean.npz"); zb = np.load("/workspace/data/final/pd/bcn.npz")
    def emb(F): F = F.astype(np.float32).reshape(len(F), -1); F -= F.mean(0); return F / np.linalg.norm(F, axis=1, keepdims=True)
    A, B = emb(zm["F"]), emb(zb["F"]); mx = np.concatenate([(A[i:i + 512] @ B.T).max(1) for i in range(0, len(A), 512)])
    part = d.set_index("key").loc[zm["keys"]].part.to_numpy()
    H = emb(np.load("/workspace/data/final/pd/ham.npz")["F"]); mh = np.concatenate([(A[i:i + 512] @ H.T).max(1) for i in range(0, len(A), 512)])
    out = {"images": int(len(d)), "unique_bytes": int(d.sha.nunique()), "exact_duplicate_groups": int(len(groups)),
           "exact_duplicate_groups_spanning_lesions": int((groups.lesions > 1).sum()), "exact_duplicate_groups_by_parts": groups.parts.value_counts().to_dict(),
           "train_lesions": int(tr.lesion_id.nunique()), "lesions_by_class": dict(zip(M.CLS, np.bincount(tr_lab.y, minlength=M.K).tolist())),
           "folds": folds_cls, "all_folds_have_11_classes": all(r["all_11_in_train"] for r in folds_cls),
           "bcn20000_isic_id_overlap_by_part": id_overlap, "bcn20000_exact_byte_overlap_by_part": byte_overlap,
           "bcn20000_feature_cosine_ge_0.99_by_part": {p: int(((mx >= 0.99) & (part == p)).sum()) for p in ("train", "test")},
           "ham10000_feature_cosine_ge_0.99_by_part": {p: int(((mh >= 0.99) & (part == p)).sum()) for p in ("train", "test")},
           "note": "cosine on centred concatenated PanDerm-L blocks (clean, 8-view mean); candidates only, not confirmed duplicates; encoder pretraining exposure cannot be excluded"}
    M.save(M.OUT / "audit_a1.json", out); M.log({"event": "A1 audit", **{k: out[k] for k in ("exact_duplicate_groups", "all_folds_have_11_classes", "bcn20000_isic_id_overlap_by_part", "bcn20000_exact_byte_overlap_by_part")}})
    print(json.dumps(out, indent=1, default=int))


def groups(rows, tr):
    sys.path.insert(0, "/workspace/t4lp_v1"); import t4lp
    z = np.load(M.OUT / "image_sha256.npz"); hm = dict(zip(z["key"], z["sha256"]))
    return t4lp.groups_for(tr.lesion_id.to_numpy()[rows].astype(str), [hm[k] for k in tr.key.to_numpy()[rows]])


def _fit_common(rows, tr, core, Bm, Ad, common, route):
    y = tr.y.to_numpy()[rows]; feas = tr.feasible.to_numpy(bool)[rows]; keys = tr.key.to_numpy()[rows]
    orig, w, pairs = Bm.prepare(y, feas); flags = (tr[M.FLAGS].to_numpy()[rows] >= 0.5).astype(int)
    A = np.column_stack((np.arange(len(orig)) >= len(rows), flags[orig])).astype(int); used = common.eligible(A, y[orig]); assert 0 in used
    cl = M.W("milk_clean", list(keys)); di = M.W("milk_inside", list(keys[feas])); do = M.W("milk_outside", list(keys[feas]))
    blocks = [np.concatenate(t) for t in zip(cl, di, do)]; del cl, di, do
    state = Ad.leace_state(np.concatenate(blocks, 1), y[orig], A[:, used]); state.update(cuts=np.cumsum([0] + [b.shape[1] for b in blocks]), flags=np.asarray(used), n_triplets=np.array(len(pairs)))
    x = Ad.transform(blocks, state, core, train=True); del blocks; lp = None
    if route == "A":
        sys.path.insert(0, LPDIR); import local_map as LP
        lp = LP.fit_from_t4(x, pairs, len(rows), groups(rows, tr)); LP.validate_state(lp); x = LP.extend(x, lp, "location")
    return y, orig, w, pairs, used, state, x, lp


def _feat(keys, state, lp, core, Ad):
    x = Ad.transform(M.W("milk_clean", list(keys)), state, core)
    if lp is not None:
        sys.path.insert(0, LPDIR); import local_map as LP; x = LP.extend(x, lp, "location")
    return x


def _out(route): return M.OUT if route == "B" else OUT_A


def dev(route, fold):
    if route == "B": return M.dev(fold)
    core, Bm, Ad, common = M.cpu_ctx(); M.guard("dev", 2.5)
    OUT_A.mkdir(exist_ok=True, mode=0o700)
    with open(OUT_A / f"dev_f{fold}.started.json", "x") as fh: json.dump({"t": time.strftime("%F %T", time.gmtime()), "registration": M.REG + "-A1"}, fh)
    t = time.time(); d = pd.read_csv(M.OUT / "table.csv"); tr, f = M.folds(d)
    rows, vrows = np.flatnonzero(f != fold), np.flatnonzero(f == fold); assert set(tr.lesion_id[rows]).isdisjoint(set(tr.lesion_id[vrows]))
    y, orig, w, pairs, used, state, x, lp = _fit_common(rows, tr, core, Bm, Ad, common, "A"); xv = _feat(tr.key.to_numpy()[vrows], state, lp, core, Ad); res = []
    for la, c in M.GRID:
        M.guard("dev", 2.0)
        try:
            mat, steps = Bm.fit(x, y[orig], w, pairs, len(rows), M.K, c, la); P = Bm.predict(xv, mat)
            les, Pl = M.lesion_probs(tr.key.to_numpy()[vrows], tr.lesion_id.to_numpy()[vrows], P); yl = tr.drop_duplicates("lesion_id").set_index("lesion_id").loc[les].y.to_numpy()
            res.append({"lambda": la, "C": c, "n_iter": steps, "macro_f1": M.macro_f1(yl, M.encode(Pl))})
            M.save(OUT_A / "dev" / f"f{fold}_oof_{la}_{c}.npz", {"lesion": les.astype(str), "y": yl, "P": Pl})
        except ArithmeticError as e: res.append({"lambda": la, "C": c, "failed": str(e)})
    M.save(OUT_A / "dev" / f"f{fold}.json", {"fold": fold, "trials": res, "flags_used": np.asarray(used).tolist(), "n_train_images": int(len(rows)), "n_val_lesions": int(tr.lesion_id[vrows].nunique()),
                                             "n_triplets": int(len(pairs)), "lp_presence_rho_pos": int((lp["presence_rho"] > 0).sum()), "lp_location_rho_pos": int((lp["location_rho"] > 0).sum()), "minutes": round((time.time() - t) / 60, 1)})
    M.log({"event": f"A1 route A dev fold {fold} complete", "trials": res})


def select(route):
    if route == "A": M.OUT, keep = OUT_A, M.OUT
    try: M.select()
    finally:
        if route == "A": M.OUT = keep


def report(route):
    """Descriptive, after selection: per-class F1, recall, support, predicted counts of the selected setting (OOF, encoded)."""
    from sklearn.metrics import precision_recall_fscore_support
    o = _out(route); ch = json.loads((o / "selection.json").read_text())["choice"]
    Z = [np.load(o / "dev" / f"f{k}_oof_{ch['lambda']}_{ch['C']}.npz") for k in range(M.NFOLD)]
    y = np.concatenate([z["y"] for z in Z]); q = M.encode(np.concatenate([z["P"] for z in Z])); pred = (q >= 0.5).argmax(1)
    p, r, f1, s = precision_recall_fscore_support(y, pred, labels=list(range(M.K)), zero_division=0)
    out = {"route": route, "choice": ch, "classes": [{"class": c, "f1": float(f1[i]), "recall": float(r[i]), "precision": float(p[i]), "support": int(s[i]), "predicted": int((pred == i).sum())} for i, c in enumerate(M.CLS)],
           "lesions_without_positive": int(((q >= 0.5).sum(1) == 0).sum()), "lesions_with_multiple_positives": int(((q >= 0.5).sum(1) > 1).sum())}
    M.save(o / "report_a1.json", out); M.log({"event": f"A1 report route {route}"}); print(json.dumps(out, indent=1))


def final(route):
    if route == "B": return M.final()
    core, Bm, Ad, common = M.cpu_ctx(); M.guard("final", 0.8)
    with open(OUT_A / "final.started.json", "x") as fh: json.dump({"t": time.strftime("%F %T", time.gmtime())}, fh)
    ch = json.loads((OUT_A / "selection.json").read_text())["choice"]; d = pd.read_csv(M.OUT / "table.csv"); tr, _ = M.folds(d); rows = np.arange(len(tr))
    y, orig, w, pairs, used, state, x, lp = _fit_common(rows, tr, core, Bm, Ad, common, "A")
    mat, steps = Bm.fit(x, y[orig], w, pairs, len(rows), M.K, ch["C"], ch["lambda"])
    state.update(mat=mat, C=np.array(ch["C"]), lam=np.array(ch["lambda"]), **{f"lp_{k}": np.asarray(v) for k, v in lp.items()})
    M.save(OUT_A / "final_state.npz", state); s = M.sha(OUT_A / "final_state.npz"); M.log({"event": "A1 route A final state SEALED before test prediction", "sha256": s, "n_iter": steps}); print("seal sha256:", s)


def predict(route, seal):
    if route == "B": return M.predict(seal)
    core, Bm, Ad, common = M.cpu_ctx(); M.guard("predict", 0.3); assert M.sha(OUT_A / "final_state.npz") == seal
    with open(OUT_A / "predict.started.json", "x") as fh: json.dump({"t": time.strftime("%F %T", time.gmtime())}, fh)
    d = pd.read_csv(M.OUT / "table.csv"); te = d[d.part == "test"]
    with np.load(OUT_A / "final_state.npz", allow_pickle=False) as z:
        z = dict(z); lp = {k[3:]: z[k] for k in z if k.startswith("lp_")}; P = Bm.predict(_feat(te.key.to_numpy(), z, lp, core, Ad), z["mat"])
    les, Pl = M.lesion_probs(te.key.to_numpy(), te.lesion_id.to_numpy(), P); q = M.encode(Pl); sub = pd.DataFrame(q, columns=M.CLS); sub.insert(0, "lesion", les)
    assert len(sub) == 479 and sub.lesion.is_unique and ((sub[M.CLS] >= 0) & (sub[M.CLS] <= 1)).all().all() and ((sub[M.CLS] >= 0.5).sum(1) == 1).all()
    M.save(OUT_A / "test_probs.npz", {"lesion": les.astype(str), "P": Pl}); sub.to_csv(OUT_A / "submission_milk10k_t4lp.csv", index=False, float_format="%.6f")
    M.log({"event": "A1 route A test predicted once; submission CSV written", "csv_sha256": M.sha(OUT_A / "submission_milk10k_t4lp.csv"), "predicted_class_counts": dict(zip(M.CLS, np.bincount(q.argmax(1), minlength=M.K).tolist()))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["audit", "feat", "dev", "select", "report", "final", "predict"]); ap.add_argument("--route", choices=["A", "B"]); ap.add_argument("--fold", type=int); ap.add_argument("--seal")
    a = ap.parse_args(); sys.argv = [sys.argv[0]]
    if a.stage in ("dev", "select", "report", "final", "predict"): assert a.route, "--route required"
    {"audit": audit, "feat": M.feat}.get(a.stage, lambda: None)()
    if a.stage == "dev": dev(a.route, a.fold)
    if a.stage == "select": select(a.route)
    if a.stage == "report": report(a.route)
    if a.stage == "final": final(a.route)
    if a.stage == "predict": predict(a.route, a.seal)

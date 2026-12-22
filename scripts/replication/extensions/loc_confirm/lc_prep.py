"""A74 Step 2, label-free preparation.  Labels are used only for stratified folds, disc assignment, support counts and copies with different labels.
    python lc_prep.py table HIBA     CPU: PanDerm archive table (s3prep.table), overlap assertion, exclusions, groups, folds, clean arrays
    python lc_prep.py regroup HIBA   CPU: addendum 1, groups that share a lesion ID merged, folds rebuilt with the same function and seed
    python lc_prep.py masks HIBA     GPU: P27.masks (unchanged) on the clean arrays
    python lc_prep.py place HIBA     CPU: placements, feasibility, assignment, support, render audit of every rendered image (0 tolerance)
    python lc_prep.py feats HIBA     GPU: pdfeat.run (W blocks) and v8feats.run (masked view); every input is checked against its audited hash"""
import os, sys
STAGE, DS_ = (sys.argv[1], sys.argv[2]) if __name__ == "__main__" else ("", "")
if STAGE in ("table", "regroup", "place"): os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["OMP_NUM_THREADS"] = "1"
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import lc
WORKERS = 10; RAW = Path("/workspace/data/raw")


def save_json(p, o): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(o, indent=1, default=str))


def id_lists():
    """ISIC 2018 Task 1/2 IDs from the official Task 1-2 image archive's file list; ISIC 2019 training IDs from the repository's flag file."""
    t12 = {l.strip() for l in open(RAW / "isic2018/task12_ids.txt") if l.strip()}; assert len(t12) == 2594, len(t12)
    i19 = set(lc.isic_id(pd.read_csv(lc.ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv", usecols=["image"]).image).dropna()); return t12, i19


def _clean(a):
    f, out = a; x = lc.clean_image(f); tmp = out + ".tmp.npy"; np.save(tmp, x); os.replace(tmp, out); return x.shape[0], x.shape[1], lc.sha_array(x)


def table(ds):
    sys.path[:0] = [str(lc.REP / "final"), str(lc.ROOT / "src")]; import s3prep as P; lc.check_modules("s3prep")
    P.table(ds); t = P.load_table(ds); E = lc.EXPECT[ds]; assert len(t) == E["rows"], len(t); t12, i19 = id_lists()
    ov = lc.overlap_counts(t.image, t12, i19); print("OVERLAP", ds, ov, flush=True); assert ov == {k: E[k] for k in ov}, ("overlap differs from the registration", ov)
    with ProcessPoolExecutor(WORKERS) as ex: sha = list(ex.map(lc.sha_file, t.file, chunksize=16))
    d = pd.DataFrame({"image": t.image.astype(str), "file": t.file, "y": t.y, "group": t.cluster.astype(str), "image_type": t.meta_image_type, "sha256": sha})
    d, cnt, types_ = lc.exclude(d, t12, i19); d["fold"] = lc.make_folds(d.y.to_numpy(), d.group.to_numpy()); lc.assert_separate(d.fold.to_numpy(), d.group.to_numpy())
    od = lc.PRIV / ds; (od / "clean").mkdir(parents=True, exist_ok=True); d["clean"] = [str(od / "clean" / (Path(n).stem + ".npy")) for n in d.image]; assert d.clean.is_unique
    with ProcessPoolExecutor(WORKERS) as ex: r = list(ex.map(_clean, zip(d.file, d.clean), chunksize=8))
    d["h"], d["w"], d["clean_sha1"] = zip(*r); assert max(d.h.max(), d.w.max()) <= lc.MAXSIDE; d.to_csv(od / "eligible.csv", index=False)
    save_json(od / "prep_table.json", {"overlap": ov, "image_type_values": types_, "counts": cnt, "patient_id_missing": int(t.cluster.astype(str).str.startswith("img_").sum()),
              "folds_all": {k: {"images": int((d.fold == k).sum()), "melanoma": int(d.y[d.fold == k].sum()), "groups": int(d.group[d.fold == k].nunique())} for k in range(5)}})
    print(json.dumps(json.load(open(od / "prep_table.json")), indent=1), flush=True)


def regroup(ds):
    """Protocol addendum 1 (before any fit).  Lesion IDs come from the released table; links are taken over all released images, as for byte-identical files."""
    import shutil; sys.path[:0] = [str(lc.REP / "final"), str(lc.ROOT / "src")]; import s3prep as P; lc.check_modules("s3prep"); od = lc.PRIV / ds
    if list(od.glob("select_fold*.json")) or (lc.RES / "choices.json").exists(): sys.exit("a fit exists: stop and ask the author")
    if (od / "prep_regroup.json").exists(): sys.exit(f"{ds}: already regrouped")
    r = pd.read_csv(P.S3 / P.SRC[ds][0], usecols=["image", "lesion_id", "patient_id"], dtype=str); d = pd.read_csv(od / "eligible.csv", dtype={"image": str, "group": str}); n0 = list(d.columns)
    t = P.load_table(ds)[["image", "cluster"]].astype(str).merge(r, on="image", how="left", validate="one_to_one"); d = d.merge(r, on="image", how="left", validate="one_to_one"); before = lc.crossing(d); old_f, old_g = d.fold.to_numpy().copy(), d.group.copy()
    link = dict(zip(d.image, d.group)); full = pd.DataFrame({"image": t.image, "group": [link.get(i, c) for i, c in zip(t.image, t.cluster)], "lesion_id": t.lesion_id}); full["merged"] = lc.merge_lesions(full.group, full.lesion_id)
    kept_only = lc.merge_lesions(d.group, d.lesion_id); d["group"] = d.image.map(dict(zip(full.image, full.merged))); d["fold"] = lc.make_folds(d.y.to_numpy(), d.group.to_numpy()); lc.assert_separate(d.fold.to_numpy(), d.group.to_numpy()); after = lc.crossing(d)
    assert after["lesion_ids_in_more_than_one_group"] == after["lesion_ids_in_more_than_one_fold"] == 0; no = d.patient_id.isna()
    out = {"images": len(d), "images_without_patient_id": int(no.sum()), "images_without_patient_id_but_with_lesion_id": int((no & d.lesion_id.notna()).sum()), "images_without_either_id": int((no & d.lesion_id.isna()).sum()), "before": before, "after": after,
           "groups_before": int(old_g.nunique()), "groups_after": int(d.group.nunique()), "groups_after_if_only_kept_images_link": int(pd.Series(kept_only).nunique()), "images_whose_fold_changed": int((d.fold != old_f).sum()),
           "folds_all": {k: {"images": int((d.fold == k).sum()), "melanoma": int(d.y[d.fold == k].sum()), "groups": int(d.group[d.fold == k].nunique())} for k in range(5)}}
    shutil.copy2(od / "eligible.csv", od / "eligible_before_addendum1.csv"); d[n0 + ["lesion_id", "patient_id"]].to_csv(od / "eligible.csv", index=False); save_json(od / "prep_regroup.json", out); print("REGROUP", ds, json.dumps(out, indent=1), flush=True)


def masks(ds):
    import types, torch; from PIL import Image
    assert torch.cuda.is_available(); sys.path.insert(0, str(lc.REP / "p27_padufes")); import evaluate as P27; lc.check_modules("evaluate")
    d = pd.read_csv(lc.PRIV / ds / "eligible.csv", dtype={"image": str}); by = {Path(n).stem: c for n, c in zip(d.image, d.clean)}; assert len(by) == len(d)
    P27.Image = types.SimpleNamespace(open=lambda p: Image.fromarray(np.load(by[Path(p).stem])), BILINEAR=Image.BILINEAR)        # P27.masks itself is unchanged; it reads our clean arrays
    M = P27.masks(d.rename(columns={"image": "img_id"})); assert M.shape == (len(d), 224, 224); np.save(lc.PRIV / ds / "masks224.npy", M)
    print("MASKS", ds, M.shape, "all-ones (empty):", int(M.reshape(len(M), -1).all(1).sum()), "mean area", round(float(M.mean()), 4), flush=True)


def _place(a): return lc.place(*a)


def _audit(a):
    """One feasible image: draw every version it needs, count changed pixels outside the drawn footprint, hash each array, and compare the masked view of clean and disc outside."""
    r, mask = a; m = _M; x = np.load(r.clean); assert lc.sha_array(x) == r.clean_sha1; out = {"image": r.image, "bad": 0, "renders": 0}
    for v in ("inside", "outside") + (("neutral_inside", "neutral_outside") if r.pres_rev else ()):
        xy = lc.xy_of(r, v); b = lc.version(x, xy, v, _P27.render, m.p4.render_disc, m.p4.MEAN_RGB); ch = (b != x).any(2); fp = m.St.disc_footprint(x.shape, xy)
        out["bad"] += int((ch & ~fp).sum()) + int(b.shape != x.shape); out["renders"] += 1; out["sha_" + v] = lc.sha_array(b)
        out["bad"] += int((b[fp] != np.asarray(m.p4.MEAN_RGB if v.startswith("neutral") else (0, 0, 0), np.uint8)).any())
        if v == "outside": out["masked_differs"] = bool((_armv3.mask_image(b, mask) != _armv3.mask_image(x, mask)).any())
    return out


def place(ds):
    global _M, _P27, _armv3
    _M = lc.cpu_mods(); sys.path.insert(0, str(lc.REP / "p27_padufes")); import evaluate as _P27, armv3 as _armv3; lc.check_modules("evaluate", "armv3"); from wtss.synthetic import presence_vector
    od = lc.PRIV / ds; d = pd.read_csv(od / "eligible.csv", dtype={"image": str, "group": str}); M = np.load(od / "masks224.npy"); assert len(M) == len(d)
    import multiprocessing as mp, types; cx = mp.get_context("fork")
    with ProcessPoolExecutor(WORKERS, mp_context=cx) as ex: r = list(ex.map(_place, zip(M, d.image), chunksize=16))
    d = pd.concat([d, pd.DataFrame([a for a, _ in r])], axis=1); d["feasible"] = [b for _, b in r]
    for c, env in (("pres_corr", "train_corr"), ("pres_rev", "test_rev")): d[c] = presence_vector(d.image.tolist(), d.y.tolist(), 0, env)
    n, ok = lc.support(d); f = d[d.feasible]; print("SUPPORT", ds, n, "ok" if ok else "INSUFFICIENT", flush=True); lc.assert_separate(d.fold.to_numpy(), d.group.to_numpy())
    with ProcessPoolExecutor(WORKERS, mp_context=cx) as ex: a = pd.DataFrame(list(ex.map(_audit, [(types.SimpleNamespace(**q), M[i]) for i, q in f.to_dict("index").items()], chunksize=8)))
    assert int(a.bad.sum()) == 0, f"render audit failed: {int(a.bad.sum())}"
    d = d.merge(a.drop(columns=["bad", "renders"]), on="image", how="left", validate="one_to_one"); d.to_csv(od / "table.csv", index=False); f = d[d.feasible]; mk = f[f.pres_rev]
    tab = {k: {"test_images": int((f.fold == k).sum()), "test_melanoma": int(f.y[f.fold == k].sum()), "test_groups": int(f.group[f.fold == k].nunique()), "test_marked": int(f.pres_rev[f.fold == k].sum()),
               "train_marked": int(f.pres_corr.to_numpy()[lc.split_rows(f.fold.to_numpy(), k)["train"]].sum())} for k in range(5)}
    save_json(od / "prep_place.json", {"empty_mask": int(d.empty_mask.sum()), "outside_not_feasible": int((~d.empty_mask & (d.ach_out > 0.02)).sum()), "inside_not_feasible": int((~d.empty_mask & (d.ach_in < 0.95)).sum()),
              "feasible": {"images": len(f), "melanoma": int(f.y.sum()), "groups": int(f.group.nunique()), "no_patient_id": int(f.patient_id.isna().sum()), "no_patient_or_lesion_id": int((f.patient_id.isna() & f.lesion_id.isna()).sum()), "marked_test": len(mk), "marked_test_melanoma": int(mk.y.sum())}, "folds": tab,
              "support_melanoma_per_test_fold": n, "support_ok": ok, "render_audit": {"images": len(a), "renders": int(a.renders.sum()), "changed_pixels_outside_footprint": int(a.bad.sum())},
              "masked_input_clean_vs_disc_outside": {"marked_test_images": len(mk), "differ": int(mk.masked_differs.astype(bool).sum()), "all_test_images": len(f)},
              "sha256": {"fold_assignment": lc.sha_text(f"{i},{g},{k},{b}" for i, g, k, b in zip(d.image, d.group, d.fold, d.feasible)), "eligible_images": lc.sha_text(d.image), "masks224": lc.sha_file(od / "masks224.npy"),
                         "placements": lc.sha_text(d[["image", "ox", "oy", "ix", "iy"]].astype(str).agg(",".join, axis=1)), "assignment": lc.sha_text(f"{i},{int(a_)},{int(b_)}" for i, a_, b_ in zip(d.image, d.pres_corr, d.pres_rev))}})
    print(json.dumps(json.load(open(od / "prep_place.json")), indent=1), flush=True)


def feats(ds):
    import torch; assert torch.cuda.is_available(); torch.cuda.init()
    sys.path[:0] = [str(lc.REP / "p27_padufes"), str(lc.REP / "v8"), str(lc.REP / "final"), str(lc.ROOT / "src")]; import evaluate as P27, pdfeat, v8feats, v17feat      # noqa: F401  (pdfeat imports v17feat only when it runs)
    from wtss.utils import MEAN_RGB; lc.check_modules("evaluate", "pdfeat", "v8feats", "armv3", "common", "v17feat")
    sys.path.insert(0, str(lc.EXT)); import p4; lc.check_modules("p4", "run")          # after torch.cuda.init(): importing run hides CUDA only for processes started later
    od = lc.PRIV / ds; d = pd.read_csv(od / "table.csv", dtype={"image": str, "group": str}); f = d[d.feasible].reset_index(drop=True); M = np.load(od / "masks224.npy"); Md = {n: M[i] for i, n in enumerate(d.image)}; R = {q.image: q for q in f.itertuples()}
    def loader(v):
        def load(n):
            q = R[n]; a = lc.version(np.load(q.clean), lc.xy_of(q, v) if v != "clean" else None, v, P27.render, p4.render_disc, MEAN_RGB); want = q.clean_sha1 if v == "clean" else getattr(q, "sha_" + v)
            if lc.sha_array(a) != want: raise RuntimeError(f"{n} {v}: input differs from the audited array")
            return a
        return load
    pdfeat.OUT = od / "pd"; pdfeat.OUT.mkdir(exist_ok=True); v8feats.OUT = od / "feats"; v8feats.OUT.mkdir(exist_ok=True); names = list(f.image); marked = list(f.image[f.pres_rev.astype(bool)])
    pdfeat.loaders = lambda name: (names, loader(name.split("_", 1)[1]))
    t0 = time.time()
    for v in ("clean",) + lc.POS: pdfeat.run(f"{ds}_{v}")
    for v in lc.VERSIONS:
        nm = marked if v.startswith("neutral") else names; pd.DataFrame({"name": nm}).to_csv(v8feats.OUT / f"{ds}_{v}_names.csv", index=False)
        v8feats.run(None, "pd", ["masked"], names=nm, loader=loader(v), M=Md, tag=f"{ds}_{v}")
    F = lc.load_feats(ds, neutral=True); mk = F.rev; diff = np.abs(F.M["clean"][mk].astype(np.float64) - F.M["outside"][mk]); same = ~f.masked_differs[mk].astype(bool).to_numpy()
    save_json(od / "prep_feats.json", {"seconds": round(time.time() - t0), "n": len(names), "neutral_n": len(marked), "sha256": lc.feature_hashes(ds),
              "masked_view_clean_vs_disc_outside_marked_test": {"n": int(mk.sum()), "input_differs": int((~same).sum()), "features_differ": int((diff.max(1) > 0).sum()), "largest_feature_difference": float(diff.max()),
                  "largest_difference_where_input_is_identical": float(diff[same].max()) if same.any() else None, "largest_clean_feature": float(np.abs(F.M["clean"]).max())}})
    print("FEATS_DONE", ds, json.dumps(json.load(open(od / "prep_feats.json")), indent=1), flush=True)


if __name__ == "__main__": {"table": table, "regroup": regroup, "masks": masks, "place": place, "feats": feats}[STAGE](DS_)

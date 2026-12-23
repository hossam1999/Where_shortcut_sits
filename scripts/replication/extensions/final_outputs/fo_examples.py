"""A80 Part 4: example photographs with the models' scores.   python fo_examples.py cells | licences | choose | render | verify
cells: candidate images of the eight cells.  licences: ISIC's public metadata (no login).  choose: eligible = licence CC-0 or CC-BY; rank by |change in score - median of the cell|, ties by image ID; first three.  No image is opened before `render`."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import time, types, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
WORK = DATA / "final_outputs"; OUT = RES / "examples"; LOC = DATA / "extensions/loc_confirm_20261222"; HL = DATA / "hair_location"; API = "https://api.isic-archive.com/api/v2/images/"; LICENCES = ("CC-0", "CC-BY"); N_PICK, SIDE, MAX_FILES, MAX_BYTES = 3, 900, 120, 40_000_000


def allowed(licence): return licence in LICENCES                              # exact match: CC-BY-NC and unknown values are refused


def rank(d):
    """Rank inside each cell by closeness of `change` to the cell's median; ties by image ID."""
    d = d.copy(); d["median_change"] = d.groupby("cell").change.transform("median"); d["distance"] = (d.change - d.median_change).abs(); d = d.sort_values(["cell", "distance", "image"]); d["rank"] = d.groupby("cell").cumcount() + 1; return d


def cells():
    """Disc: images marked in the reversed test with the disc at least half visible at both positions (A74's visible subset); change = A1-in, inside minus outside.  Hair: every hair image of the main design's test sets of that position (reversed or correlated); change = M0 trained inside minus M0 trained outside."""
    out = []
    for ds in ("HIBA", "MSKCC"):
        p = pd.read_csv(LOC / ds / "predictions.csv.gz", dtype={"image": str}); v = pd.read_csv(LOC / ds / "visible_subset.csv", dtype={"image": str}); keep = set(v.image[v.keep & v.marked]); q = p[p.image.isin(keep) & (p.classifier == "A1-in")].pivot(index="image", columns="version", values="p1"); lab = p.drop_duplicates("image").set_index("image").label
        out.append(pd.DataFrame({"image": q.index, "study": "A74", "cell": [f"disc {ds} {'melanoma' if lab[i] else 'other'}" for i in q.index], "label": lab[q.index].to_numpy(), "change": (q.inside - q.outside).to_numpy()}))
    e = pd.read_csv(HL / "design.csv", dtype={"image": str}); p = pd.read_csv(HL / "scores/predictions.csv.gz", dtype={"image": str}); p = p[(p.design == "main") & (p.arm == "M0")].pivot(index="image", columns="trained", values="p1")
    for t in ("inside", "outside"): g = e[(e.design == "main") & e.set.isin([f"rev_{t}", f"corr_{t}"]) & (e.a == 1)].drop_duplicates("image"); q = p.loc[g.image]; out.append(pd.DataFrame({"image": g.image.to_numpy(), "study": "A79", "cell": [f"hair {t} {'melanoma' if y else 'other'}" for y in g.y], "label": g.y.to_numpy(), "change": (q.inside - q.outside).to_numpy()}))
    return pd.concat(out).reset_index(drop=True).assign(isic_id=lambda d: d.image.str.extract(r"(ISIC_\d{7})")[0])


def fetch(ids):
    """ISIC's public search, up to 100 images per request; one JSON file per image."""
    u = API + "search/?" + urllib.parse.urlencode({"limit": 100, "query": " OR ".join(f"isic_id:{i}" for i in ids)})
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=60) as r: j = json.loads(r.read())
            for q in j["results"]: assert q["isic_id"] in ids; (WORK / "meta" / f"{q['isic_id']}.json").write_text(json.dumps(q))
            return
        except Exception as e: err = e; time.sleep(2 ** t)
    print("request failed", ids[0], repr(err), flush=True)


def lookup(ids):
    (WORK / "meta").mkdir(parents=True, exist_ok=True); ids = sorted(set(ids)); need = [i for i in ids if not (WORK / "meta" / f"{i}.json").exists()]
    with ThreadPoolExecutor(8) as ex: list(ex.map(fetch, [need[k:k + 100] for k in range(0, len(need), 100)]))
    print("LOOKUP_DONE", sum((WORK / "meta" / f"{i}.json").exists() for i in ids), "of", len(ids), flush=True)


def licences(): lookup(cells().isic_id)


def meta(i):
    f = WORK / "meta" / f"{i}.json"
    if not f.exists(): return {"licence": None}
    j = json.loads(f.read_text()); c = j["metadata"]["clinical"]; dx = [c[k] for k in ("diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4", "diagnosis_5") if c.get(k)]; return {"licence": j["copyright_license"], "attribution": j["attribution"], "diagnosis": "; ".join(dx)}


def is_melanoma(diagnosis): return isinstance(diagnosis, str) and "Melanoma" in diagnosis            # ISIC's own diagnosis; "melanocytic" does not match


def choose():
    """A74's MSKCC label 1 also covers carcinomas, so a melanoma cell needs ISIC's diagnosis melanoma as well, and an "other" cell needs a known diagnosis that is not melanoma."""
    d = cells(); m = pd.DataFrame([meta(i) for i in d.isic_id]); d = pd.concat([d, m], axis=1); ok = d.diagnosis.map(is_melanoma) == (d.label == 1); print("label and ISIC diagnosis disagree"); print(d[~ok & d.diagnosis.notna()].groupby("cell").size().to_string()); d = d[ok & d.diagnosis.notna()].reset_index(drop=True); n = d.groupby("cell").agg(candidates=("image", "size"), licensed=("licence", lambda s: int(s.map(allowed).sum()))); print(n.to_string()); print(d.groupby(["cell", "licence"], dropna=False).size().to_string()); r = rank(d[d.licence.map(allowed)]); r = r.join(n, on="cell"); r = r[r["rank"] <= N_PICK]; assert (r.groupby("cell").size() == N_PICK).all() and r.cell.nunique() == 8; r.to_csv(WORK / "chosen.csv", index=False); print(r[["cell", "rank", "isic_id", "licence", "attribution", "diagnosis", "change", "median_change"]].to_string())


def scores():
    a, h = (lambda ds: pd.read_csv(LOC / ds / "predictions.csv.gz", dtype={"image": str})), pd.read_csv(HL / "scores/predictions.csv.gz", dtype={"image": str}); A = {ds: a(ds).set_index(["image", "classifier", "version"]).p1 for ds in ("HIBA", "MSKCC")}; h = h[h.design == "main"].set_index(["image", "arm", "trained"]).p1; return A, h


def versions(r, T, M, place, cohort):
    """{version: array} exactly as given to the classifiers' preprocessing (hash-checked against the audited arrays), and the lesion mask at full size."""
    import lc, evaluate as P27, armv3, hl_prep as HP
    if r.study == "A74":
        ds = r.cell.split()[1]; q = T[ds].loc[r.image]; m = M[ds][q.row]; clean = np.load(q.clean); assert lc.sha_array(clean) == q.clean_sha1; v = {"unmodified": clean}
        for k in ("outside", "inside"): x = P27.render(clean, lc.xy_of(q, k)); assert lc.sha_array(x) == q["sha_" + k]; v["disc_" + k] = x
        v = {**v, **{k + "_masked": armv3.mask_image(x, m) for k, x in v.items()}}
    else:
        m = M["hair"][cohort.loc[r.image].row]; x = HP.read(r.image); y = armv3.mask_image(x, m); q = place.loc[r.image]; assert lc.sha_array(x) == q.sha_clean and lc.sha_array(y) == q.sha_masked; v = {"unmodified": x, "unmodified_masked": y}
    from PIL import Image
    return v, np.asarray(Image.fromarray((np.asarray(m) > 0).astype(np.uint8) * 255).resize((v["unmodified"].shape[1], v["unmodified"].shape[0]), Image.NEAREST)) > 127


def outline(mask, side):
    """Transparent PNG of the lesion outline alone, at the size of the photograph."""
    import cv2; from PIL import Image
    s = min(1, side / max(mask.shape)); w, h = max(1, round(mask.shape[1] * s)), max(1, round(mask.shape[0] * s)); m = (np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((w, h), Image.BILINEAR)) > 127).astype(np.uint8); c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); o = np.zeros((h, w, 4), np.uint8); cv2.drawContours(o, c, -1, (255, 255, 0, 255), 3); return Image.fromarray(o, "RGBA")


def shrink(a, side):
    from PIL import Image
    im = Image.fromarray(a); s = min(1, side / max(im.size)); return im if s == 1 else im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)


def render():
    import shutil; sys.path[:0] = [str(EXT / d) for d in ("loc_confirm", "hair_location", "natural19")] + [str(ROOT / "scripts/replication" / d) for d in ("p27_padufes", "arm_v3")] + [str(ROOT / "src")]
    r = pd.read_csv(WORK / "chosen.csv", dtype={"image": str}); assert r.licence.map(allowed).all(); T, M = {}, {"hair": np.load(HL / "masks224.npy", mmap_mode="r")}
    for ds in ("HIBA", "MSKCC"): t = pd.read_csv(LOC / ds / "table.csv", dtype={"image": str}); M[ds] = np.load(LOC / ds / "masks224.npy", mmap_mode="r"); assert len(t) == len(M[ds]); T[ds] = t.assign(row=np.arange(len(t))).set_index("image")
    place = pd.read_csv(HL / "place.csv", dtype={"image": str}).set_index("image"); cohort = pd.read_csv(HL / "cohort.csv", dtype={"image": str}).set_index("image"); A, H = scores(); V = [versions(q, T, M, place, cohort) for q in r.itertuples()]; side = SIDE
    while True:
        shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True); rows = []
        for q, (v, m) in zip(r.itertuples(), V):
            stem = f"{q.cell.replace(' ', '_')}_{q.rank}_{q.isic_id}"; base = {"cell": q.cell, "rank": q.rank, "isic_id": q.isic_id, "study": q.study, "label": q.label, "diagnosis": q.diagnosis, "licence": q.licence, "attribution": q.attribution, "change_in_score": q.change, "median_change_of_cell": q.median_change, "eligible_in_cell": q.licensed, "candidates_before_licence": q.candidates}
            for k, x in v.items():
                f = OUT / f"{stem}_{k}.png"; shrink(x, side).save(f, optimize=True); key = k.replace("_masked", ""); s = {}
                if q.study == "A74":
                    ver = {"unmodified": "clean", "disc_outside": "outside", "disc_inside": "inside"}[key]; z = A[q.cell.split()[1]]; mk, wh = k.endswith("_masked"), not k.endswith("_masked"); s = {"score_masked_classifier_trained_inside": z[(q.image, "A1-in", ver)], "score_masked_classifier_trained_outside": z[(q.image, "A1-out", ver)], "score_T4": z[(q.image, "T4", ver)]}
                else: s = {"score_masked_classifier_trained_inside": H[(q.image, "M0", "inside")], "score_masked_classifier_trained_outside": H[(q.image, "M0", "outside")], "score_whole_image_erasure_trained_inside": H[(q.image, "N1", "inside")], "score_whole_image_erasure_trained_outside": H[(q.image, "N1", "outside")]}
                rows.append({**base, "version": key, "view": "masked" if k.endswith("_masked") else "whole image", "file": f.name, **s})
            f = OUT / f"{stem}_outline.png"; outline(m, side).save(f, optimize=True); rows.append({**base, "version": "lesion outline", "view": "outline", "file": f.name})
        size = sum(p.stat().st_size for p in OUT.glob("*.png")); print("longer side", side, "files", len(rows), "bytes", size, flush=True)
        if size <= MAX_BYTES: break
        side -= 50
    d = pd.DataFrame(rows); d["sha256"] = [sha(OUT / f) for f in d.file]; assert len(d) <= MAX_FILES and d.file.is_unique; d.to_csv(OUT / "examples.csv", index=False); print("RENDERED", len(d), side)


def verify():
    """Committed files: only licensed images, hashes, sizes, number."""
    from PIL import Image
    d = pd.read_csv(OUT / "examples.csv"); assert d.licence.map(allowed).all() and {p.name for p in OUT.glob("*.png")} == set(d.file) and len(d) <= MAX_FILES and sum((OUT / f).stat().st_size for f in d.file) <= MAX_BYTES
    for q in d.itertuples(): assert sha(OUT / q.file) == q.sha256 and q.isic_id in q.file and max(Image.open(OUT / q.file).size) <= SIDE
    print("EXAMPLES_VERIFIED", len(d))


if __name__ == "__main__": WORK.mkdir(exist_ok=True); globals()[sys.argv[1]]()

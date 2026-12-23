"""A80 Part 1: the per-image predictions of A74 to A79 in the allowed columns.   python fo_predictions.py build | readme
Scores are copied as the text that was saved, not reformatted."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
S = {"image": str, "group": str, "bias": str, "p1": str, "logit_difference": str}; rd = lambda p: pd.read_csv(p, dtype=S); LOC, PDL, CPT, N19, SE, HL = DATA / "extensions/loc_confirm_20261222", DATA / "extensions/panderm_loc_20261222", DATA / "cpt", DATA / "natural19", DATA / "same_encoder", DATA / "hair_location"
TEST = {"clean": "unmodified", "outside": "disc outside", "inside": "disc inside", "neutral_inside": "neutral disc inside", "neutral_outside": "neutral disc outside"}
TRAIN = {"A1-in": "disc inside", "A1-out": "disc outside", "T4": "unmodified + disc inside + disc outside", "T0": "disc, position random per image", "P-in": "disc inside", "P-out": "disc outside", "P-clean": "unmodified", "P-3v": "unmodified + disc inside + disc outside"}


def tables():
    for ds in ("HIBA", "MSKCC"):
        a, b = rd(LOC / ds / "predictions.csv.gz"), rd(PDL / ds / "predictions.csv.gz"); g = anonymous(a.group); assert set(b.group) == set(a.group)
        for q, study, f in ((a, "A74", "A74_loc_confirm"), (b, "A76", "A76_panderm_loc")): yield f"{f}/{ds}.csv.gz", pd.DataFrame({"image": q.image.str.replace(r"\.\w+$", "", regex=True), "study": study, "fold": q.fold, "model": q.classifier, "train_condition": q.classifier.map(TRAIN), "test_condition": q.version.map(TEST), "label": q.label, "score": q.p1, "group": q.group.map(g)})
    q = rd(CPT / "scores/cpt_predictions.csv.gz"); t = rd(CPT / "t4/t4_predictions.csv.gz"); yield "A75_cpt/isic2018_traps.csv.gz", pd.concat([pd.DataFrame({"image": q.image, "study": "A75", "split": q.split, "model": "CPT variant " + q.variant, "train_condition": "seed " + q.seed.astype(str), "test_condition": q.version, "label": q.label, "score": q.logit_difference}), pd.DataFrame({"image": t.image, "study": "A75", "split": t.split, "model": "T4", "train_condition": "one fit", "test_condition": "best", "label": t.label, "score": t.p1})])
    sys.path.insert(0, str(EXT / "natural19")); import n19 as N; les = N.lesions(); q = rd(N19 / "scores/predictions.csv.gz"); im = sorted(set(q.image)); u = dict(zip(im, N.groups_of(im, les))); g = anonymous(u.values())
    yield "A77_natural19/isic2019_traps.csv.gz", pd.DataFrame({"image": q.image, "study": "A77", "split": q.split, "model": q.arm, "train_condition": "bias " + q.bias, "test_condition": q.test.map({"own": "reversed test of the same bias", "unbiased": "unbiased test"}), "label": q.label, "score": q.p1, "group": q.image.map(u).map(g)})
    q = rd(SE / "scores/predictions_cbd.csv.gz"); yield "A78_same_encoder/isic2018_traps_cpt_encoder.csv.gz", pd.DataFrame({"image": q.image, "study": "A78", "split": q.split, "model": q.arm, "train_condition": "CPT's encoder", "test_condition": "reversed test", "label": q.label, "score": q.p1})
    q = rd(SE / "scores/predictions_n19.csv.gz"); im = sorted(set(q.image)); u = dict(zip(im, N.groups_of(im, les))); yield "A78_same_encoder/isic2019_traps_epvt_encoder.csv.gz", pd.DataFrame({"image": q.image, "study": "A78", "split": q.split, "model": q.arm, "train_condition": "EPVT's encoder, bias 1", "test_condition": "reversed test of the same bias", "label": q.label, "score": q.p1, "group": q.image.map(u).map(g)})
    k = pd.read_csv(HL / "cohort.csv", dtype={"image": str, "group": str}); u = dict(zip(k.image, k.group)); g = anonymous(k.group); e = pd.read_csv(HL / "design.csv", dtype={"image": str}); e = e[~e.set.str.match("train|val")]; q = rd(HL / "scores/predictions.csv.gz"); nm = lambda s: "unmodified, no hair" if s == "clean" else f"{'reversed' if s[:3] == 'rev' else 'correlated'}, hair {s.split('_')[1]}"
    for d in ("main", "source", "nocorner"):
        z = e[e.design == d][["fold", "set", "image", "y"]].merge(q[q.design == d], on=["fold", "image"], how="left", validate="many_to_many"); assert len(z) == 10 * (e.design == d).sum() and z.p1.notna().all(); z = z.sort_values(["arm", "trained", "fold", "set"], kind="stable")
        yield f"A79_hair_location/{d}_design.csv.gz", pd.DataFrame({"image": z.image, "study": "A79", "fold": z.fold, "model": z.arm, "train_condition": "hair " + z.trained, "test_condition": z.set.map(nm), "label": z.y, "score": z.p1, "group": z.image.map(u).map(g)})
    q = rd(HL / "scores/predictions_cbd.csv.gz"); yield "A79_hair_location/part_b_isic2018_traps.csv.gz", pd.DataFrame({"image": q.image, "study": "A79", "split": q.split, "model": q.arm, "train_condition": "unmodified", "test_condition": "reversed test", "label": q.label, "score": q.p1})


def build():
    M = {}
    for f, d in tables(): d = check_table(d.reset_index(drop=True)); M[f] = {"rows": len(d), "images": int(d.image.nunique()), "columns": list(d.columns), "sha256": write_gz(d, PRED / f), "bytes": (PRED / f).stat().st_size}; print(f, M[f]["rows"], M[f]["bytes"], flush=True)
    assert sum(q["bytes"] for q in M.values()) < MAX_ALL; (PRED / "manifest.json").write_text(json.dumps({"code_commit": git("rev-parse", "HEAD"), "script": "scripts/replication/extensions/final_outputs/fo_predictions.py", "files": M}, indent=1))


def readme():
    J = json.load(open(PRED / "manifest.json")); M = J["files"]; heads = {}
    for n, r in (("A74 (refitted at scoring, never stored as files)", None), ("A75", DATA / "cpt/runs"), ("A76", PDL), ("A77", N19 / "heads"), ("A78", SE / "heads"), ("A79", HL / "heads")):
        if r is not None: heads[n] = {str(p.relative_to(r)): sha(p) for q in ("*/best.pt", "*/*.pt", "*/weights_fold*.npz", "*.npz") for p in sorted(r.glob(q))}
    size = sum(p.stat().st_size for r in (DATA / "cpt/runs", N19 / "heads", SE / "heads", HL / "heads") for p in r.rglob("*") if p.suffix in (".pt", ".npz")); (PRED / "classifier_hashes.json").write_text(json.dumps({"committed": False, "reason": f"{size / 1e6:.0f} MB in all, above the 20 MB limit of the protocol", "sha256": heads}, indent=1))
    T = ["# Per-image predictions of studies A74 to A79", "", "Committed under Part 1 of `docs/extensions/final_outputs_20261223/PROTOCOL.md` so that every number can be recomputed. Public ISIC image IDs, labels and scores only: no patient ID, clinical field, path or image.", "",
         f"Made by `{J['script']}` (commit of the repository before this file: `{J['code_commit'][:7]}`). `fo_check.py` recomputes every primary contrast from these files; its result is `recomputed_primary_contrasts.csv`.", "",
         "| Column | Meaning |", "|---|---|", "| image | public ISIC image ID |", "| study | A74 to A79 |", "| split or fold | released split, or cross-validation fold used as test set |", "| model | classifier, named as in the study's report |", "| train_condition | what differed in training (mark position, seed, bias, encoder) |", "| test_condition | test set or image version |", "| label | 1 melanoma, 0 any other diagnosis; **except MSKCC (A74, A76)**, where 1 is PanDerm's `binary_label`: 1,194 of the 2,386 positives are melanoma, the others are mostly basal and squamous cell carcinomas |",
         "| score | as saved: probability of melanoma; for CPT the logit difference (0 is probability 0.5) |", "| group | bootstrap unit as an anonymous number. The numbers follow the sort order of the original names, so the published bootstrap draws are reproduced. One numbering for A74 and A76 per data set, one for A77 and A78, one for A79. Without this column the unit is the image |", "",
         "In A74 and A76, whether a test image carries the disc in the versions \"disc inside\" and \"disc outside\" follows from its ID (with the suffix `.JPG`) and label: `wtss.synthetic.presence_vector(ids, labels, 0, \"test_rev\")`. In A79 an image appears once per test set it belongs to.", "",
         "| File | Rows | Images | sha256 |", "|---|---|---|---|"] + [f"| `{f}` | {q['rows']:,} | {q['images']:,} | `{q['sha256']}` |" for f, q in M.items()] + ["", f"The fitted classifiers are {size / 1e6:.0f} MB in all, above the 20 MB limit, so only their hashes are kept (`classifier_hashes.json`). A74's classifiers were refitted at scoring and never stored; their weight hashes are in that study's `choices.json`.", ""]
    (PRED / "README.md").write_text("\n".join(T)); print("README", len(M), "files", sum(q["bytes"] for q in M.values()), "bytes; heads", size)


if __name__ == "__main__": {"build": build, "readme": readme}[sys.argv[1]]()

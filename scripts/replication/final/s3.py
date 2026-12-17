"""A73 Step 3 (docs/PREREGISTRATION_VF.md Step 3 + Amendment 1; datasets and protocol in results/final/datasets.md; vF frozen in
results/final/frozen.json).
  choose   non-test only: vF-img (all datasets), vF (HIBA, MSKCC), PanDerm-L + M and DermFM-Zero-Open + M settings on the archive's
           validation split (fit on its training split), headline metric (AUROC binary / W-F1 multi-class).  -> step3_choices.json
  gate     PanDerm's linear_eval.py unmodified (PanDerm_Large_LP, as their lp_reproduce.sh) per dataset; DermFM-Zero-Open's official
           linear_eval.py (reported beside).  One-time marker results/final/scored/<ds>_gate.started.
  score    vF-img / vF fitted on the training split with the chosen settings, scored once on test; contrasts; Holm.
           One-time marker results/final/scored/step3.started."""
import json, re, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, s3prep as P
from probe import BlockProbe
RES = ROOT / "results/final"; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
DS = ("HIBA", "MSKCC", "PATCH16", "Dermnet"); META = ("HIBA", "MSKCC"); NCLS = {"HIBA": 2, "MSKCC": 2, "PATCH16": 16, "Dermnet": 23}
PUB = {"HIBA": ("auroc", 0.948), "MSKCC": ("auroc", 0.761), "PATCH16": ("wf1", 0.903), "Dermnet": ("wf1", 0.619)}
CSVS = {"HIBA": ("HIBA/HIBA/hiba.csv", "HIBA/HIBA/images/"), "MSKCC": ("MSKCC/MSKCC/mskcc.csv", "MSKCC/MSKCC/images/"),
        "PATCH16": ("PATCH16/WSI_patch_data/patch.csv", "PATCH16/WSI_patch_data/images/"),
        "Dermnet": ("Dermnet/Dermnet/dermnet.csv", "Dermnet/Dermnet/images/")}
USE = (15, 18, 21, "G"); LAYERS = (6, 9, 12, 15, 18, 21, "G")


def metric(ds): return PUB[ds][0]


def once(tag):
    m = MARK / f"{tag}.started"
    if m.exists(): sys.exit(f"{tag} already started once ({m}); refusing to rescore")
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + "\n")


def data(ds):
    """table t, y, idx, and blocks {name: array} in table order."""
    t = P.load_table(ds); y = t.y.to_numpy(); idx = {s: np.flatnonzero((t.split == s).to_numpy()) for s in ("train", "val", "test")}
    z = np.load(P.S3 / ds / "feat_dfz.npz", allow_pickle=True); assert (z["keys"] == t.image.to_numpy()).all(); F = z["F"]; B = {}
    for b in USE:
        j = LAYERS.index(b); B[b] = np.concatenate([F[i:i + 4096, :, j].astype(np.float32).mean(1) for i in range(0, len(F), 4096)]).astype(np.float64)
    B["OpenG"] = F[:, 0, -1].astype(np.float64); del F
    B["L"] = VFm.V.V11.L(f"s3_{ds}", list(t.image))
    if ds in META:
        B["M"] = P.metadata(ds, t); lp = np.load(P.S3 / ds / "feat_lp.npz", allow_pickle=True); assert (lp["keys"] == t.image.to_numpy()).all(); B["LP"] = lp["X"].astype(np.float64)
    return t, y, idx, B


def ev(ds, y, P_): return VFm.score(metric(ds), y, P_)


def choose():
    out = {}
    for ds in DS:
        t, y, idx, B = data(ds); tr, va = idx["train"], idx["val"]
        for img in ((True, False) if ds in META else (True,)):
            bl = [B[b] for b in USE] + [B["L"]] + ([] if img else [B["M"]]); name = "vF-img" if img else "vF"
            a, c, sc = VFm.grid(lambda a, c: ev(ds, y[va], VFm.VF(a, c, img).fit([b[tr] for b in bl], y[tr]).predict_proba([b[va] for b in bl])))
            out[f"{ds}|{name}"] = {"alpha": a, "C": c, "val_scores": sc, "flags": "none"}; print(ds, name, a, c, flush=True)
        if ds in META:
            for name, f in (("PanDerm-L+M", "LP"), ("Open+M", "OpenG")):
                sc = {}
                for C in VFm.CS:
                    m = BlockProbe([1.0, 1.0], C, maxiter=500).fit([B[f][tr], B["M"][tr]], y[tr]); sc[C] = ev(ds, y[va], m.predict_proba([B[f][va], B["M"][va]]))
                best = max(sc.values()); C = min(c for c in VFm.CS if sc[c] == best); out[f"{ds}|{name}"] = {"C": C, "val_scores": sc}; print(ds, name, C, flush=True)
    json.dump(out, open(RES / "step3_choices.json", "w"), indent=1, default=str); print("S3_CHOICES_DONE", flush=True)


def gate(ds):
    once(f"{ds}_gate"); import common as C
    csv, root = CSVS[ds]; od = Path(f"/workspace/data/final/step3/runs/{ds}_panderm"); od.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", str(NCLS[ds]), "--percent_data", "1.0",
           "--num_workers", "5", "--csv_filename", f"PanDerm_Large_LP_{ds}.csv", "--output_dir", str(od), "--csv_path", str(P.S3 / csv),
           "--root_path", str(P.S3 / root) + "/", "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
    r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(od / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
    if r.returncode != 0: print("GATE_RUN_FAILED", ds, r.stderr[-2000:], flush=True); sys.exit(1)
    pred = pd.read_csv(od / f"{Path(csv).stem}.csv"); res = pd.read_csv(od / f"PanDerm_Large_LP_{ds}.csv").iloc[-1].to_dict()
    t = P.load_table(ds); te = t[t.split == "test"]; Pp = probs(pred, te.file, NCLS[ds])
    val = VFm.score(metric(ds), te.y.to_numpy(), Pp); m, target = PUB[ds]
    g = {"dataset": ds, "metric": m, "published": target, "their_code": val, "diff": val - target, "reproduced_0.05": abs(val - target) <= 0.05,
         "their_results_csv": {k: str(v) for k, v in res.items()}}
    json.dump(g, open(RES / f"step3_gate_{ds}.json", "w"), indent=1); print("GATE", g, flush=True)
    # DermFM-Zero-Open's official probe on the same split (reported beside, never a verdict)
    import v13open
    oc = Path(f"/workspace/data/final/step3/runs/{ds}_open.csv"); link = Path("/workspace/third_party/DermFM-Zero/data/final_s3")
    if not link.exists(): link.symlink_to(P.S3)
    pd.DataFrame({"image_path": ["data/final_s3/" + str(Path(f).relative_to(P.S3)) for f in t.file], "label": t.y, "split": t.split}).to_csv(oc, index=False)
    _, po = v13open.their(str(oc), f"final_s3_{ds}_open")
    Po = probs(po, te.file, NCLS[ds])
    pd.DataFrame({"image": te.image.to_numpy(), **{f"p{c}": Po[:, c] for c in range(Po.shape[1])}}).to_csv(f"/workspace/data/final/step3/runs/{ds}_open_test.csv", index=False)
    pd.DataFrame({"image": te.image.to_numpy(), **{f"p{c}": Pp[:, c] for c in range(Pp.shape[1])}}).to_csv(f"/workspace/data/final/step3/runs/{ds}_panderm_test.csv", index=False)
    print("OPEN_OFFICIAL", ds, VFm.score(metric(ds), te.y.to_numpy(), Po), flush=True)


def probs(pred, files, K):
    """Their test predictions aligned to our test rows: by position when the file-name sequence matches (needed for Dermnet's
    duplicated names), else by unique file name."""
    want = [Path(f).name for f in files]; got = pred.filename.astype(str).str.split("/").str[-1].tolist()
    if got == want: p = pred.reset_index(drop=True)
    else:
        assert len(set(want)) == len(want), "duplicated names and order mismatch"; p = pred.assign(image=got).set_index("image").loc[want]
    if K == 2:
        p1 = p["probability"].to_numpy() if "probability" in p else p["probability_class_1"].to_numpy(); return np.c_[1 - p1, p1]
    return p[[f"probability_class_{c}" for c in range(K)]].to_numpy()


def boot_contrast(y, cl, Pa, Pb, m, B=10000, seed=20261215, chunk=1000):
    """Paired cluster bootstrap (boot.lesion_weights draws, seed 20261215): returns diff, draws of diff."""
    import boot
    key = {"auroc": "auroc", "wf1": "wf1", "accuracy": "err"}[m]; sgn = -1 if m == "accuracy" else 1
    which = ("auroc_w",) if key == "auroc" else ()
    rng = np.random.default_rng(seed); W = boot.lesion_weights(cl, B, rng); d = []
    for i in range(0, B, chunk):
        Wi = W[i:i + chunk]; a = boot.metrics_w(y, Pa, Wi, which=which)[key]; b = boot.metrics_w(y, Pb, Wi, which=which)[key]; d.append((sgn * (a - b)).cpu().numpy())
    pa = VFm.score(m, y, Pa); pb = VFm.score(m, y, Pb); return pa, pb, np.concatenate(d)


def score():
    once("step3"); ch = json.load(open(RES / "step3_choices.json")); rows, sc = [], []
    for ds in DS:
        g = json.load(open(RES / f"step3_gate_{ds}.json")); t, y, idx, B = data(ds); tr, te = idx["train"], idx["test"]; yt = y[te]; cl = t.cluster.to_numpy()[te]
        K = NCLS[ds]; m = metric(ds); P_ = {}
        for name, img in (("vF-img", True), ("vF", False)):
            if f"{ds}|{name}" not in ch: continue
            s = ch[f"{ds}|{name}"]; bl = [B[b] for b in USE] + [B["L"]] + ([] if img else [B["M"]])
            P_[name] = VFm.VF(s["alpha"], s["C"], img).fit([b[tr] for b in bl], y[tr]).predict_proba([b[te] for b in bl])
        if ds in META:
            for name, f in (("PanDerm-L+M", "LP"), ("Open+M", "OpenG")):
                P_[name] = BlockProbe([1.0, 1.0], ch[f"{ds}|{name}"]["C"], maxiter=500).fit([B[f][tr], B["M"][tr]], y[tr]).predict_proba([B[f][te], B["M"][te]])
        rd = lambda f: pd.read_csv(f).set_index("image").loc[t.image.to_numpy()[te]][[f"p{c}" for c in range(K)]].to_numpy()
        P_["PanDerm-L"] = rd(f"/workspace/data/final/step3/runs/{ds}_panderm_test.csv"); P_["Open"] = rd(f"/workspace/data/final/step3/runs/{ds}_open_test.csv")
        for a, p in P_.items(): sc.append(pd.DataFrame({"dataset": ds, "arm": a, "image": t.image.to_numpy()[te], "cluster": cl, "label": yt, **{f"p{c}": p[:, c] for c in range(K)}}))
        pairs = [("vF-img", "PanDerm-L", "primary"), ("vF-img", "Open", "reported")]
        if ds in META: pairs += [("vF", "PanDerm-L+M", "secondary"), ("vF", "Open+M", "reported"), ("vF", "PanDerm-L", "reported")]
        subsets = {"all": np.ones(len(te), bool)}
        if ds == "MSKCC": subsets["not_in_ISIC2018_T12_or_ISIC2019"] = ~t.image.str.extract(r"(ISIC_\d{7})")[0].isin(_isic_ids()).to_numpy()[te]
        if ds == "Dermnet":
            fn = t.file.map(lambda f: Path(f).name); subsets["file_name_unique_in_csv"] = (~fn.duplicated(keep=False)).to_numpy()[te]
        for sub, keep in subsets.items():
            for a, b, fam in pairs:
                if sub != "all" and fam != "primary": continue
                pa, pb, d = boot_contrast(yt[keep], cl[keep], P_[a][keep], P_[b][keep], m)
                rows.append({"dataset": ds, "subset": sub, "n": int(keep.sum()), "metric": m, "method": a, "comparator": b, "family": fam if sub == "all" else "reported",
                             "method_val": pa, "comparator_val": pb, "diff": pa - pb, "p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
                             "draws_sorted": np.sort(d), "gate_passed": bool(g["reproduced_0.05"]), "gate_value": g["their_code"], "published": g["published"]})
    R = pd.DataFrame(rows); R["p_holm"] = np.nan; R["lo_adj"] = np.nan; R["hi_adj"] = np.nan; R["lo95"] = np.nan; R["hi95"] = np.nan; R["verdict"] = "reported"
    for i, r in R.iterrows(): R.loc[i, ["lo95", "hi95"]] = np.percentile(r.draws_sorted, [2.5, 97.5])
    for fam in ("primary", "secondary"):
        mk = (R.family == fam) & R.gate_passed; k = int(mk.sum())
        if not k: continue
        R.loc[mk, "p_holm"] = _holm(R.loc[mk, "p"].to_numpy())
        for i in R.index[mk]: R.loc[i, ["lo_adj", "hi_adj"]] = np.percentile(R.draws_sorted[i], [2.5 / k, 100 - 2.5 / k])
        R.loc[mk, "verdict"] = np.where((R.loc[mk, "diff"] > 0) & (R.loc[mk, "p_holm"] < 0.05), "beaten", "not beaten")
    R.loc[(R.family.isin(["primary", "secondary"])) & ~R.gate_passed, "verdict"] = "gate not reproduced (descriptive)"
    R.drop(columns="draws_sorted").to_csv(RES / "step3.csv", index=False); pd.concat(sc).to_csv(RES / "step3_scores.csv.gz", index=False)
    print(R.drop(columns="draws_sorted").round(4).to_string(), flush=True); print("S3_DONE", flush=True)


def _holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def _isic_ids():
    import glob, os
    s = set()
    for root in ("/workspace/data/isic2018/ISIC2018_Task1-2_Training_Input", "/workspace/data/isic2019/ISIC_2019_Training_Input"):
        for f in glob.glob(root + "/**/*", recursive=True):
            m = re.search(r"(ISIC_\d{7})", os.path.basename(f))
            if m: s.add(m.group(1))
    return s


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "gate": gate(sys.argv[2])
    else: {"choose": choose, "score": score}[a]()

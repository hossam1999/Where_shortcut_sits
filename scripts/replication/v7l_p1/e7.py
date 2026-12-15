"""E7 — DermLIP (Derm1M, ICCV 2025) as a competitor for v7 / v7L (PREREGISTRATION_V7L_P1.md, Part 2; targets in targets.md, Derm1M
Table 3, PDF page 6, accuracy, full-shot). Splits: the HAM / PAD linear-probe splits of the same group's DermFM-Zero benchmark
(Google Drive folder 1lH53xfkdkBLSMDn6WShjCRV9gi7xQTvM, linear_probe.zip: HAM-official-7-lp/meta.csv, pad-lp/meta.csv), used because
Derm1M's own archive is gone (STATUS.md, author's decision, before any E7 run); the gate shows whether they reproduce Table 3.
  gate   Derm1M @ 92d8fa9 linear_probe/linear_eval.py, unmodified, exactly as script/linear_prob_benchmark.sh (batch 1000,
         percent_data 1, image_key image_path), for both released DermLIP models on HAM and PAD; within 0.05 of the published
         accuracy -> reproduced (per dataset x model).
  resplit  the same script on the five E6 lesion-disjoint HAM re-splits (csv with E6's fold assignment), both models.
  run    R7 and R5 on their split (HAM: E6 features of the byte-identical images, ISIC 2019 flags; PAD: P27 prep features of the same
         images, no artifact flags exist, so R7 / R5 have no flag to erase - stated), selected on their validation split by the arm's own
         rule. Primary per dataset x model (reproduced pairs only): R7 - DermLIP probe, accuracy; bootstrap clusters: HAM lesion_id,
         PAD patient; Holm over the reproduced pairs. HAM re-splits: R7 (E6 scores) - DermLIP probe, descriptive. Not reproduced ->
         descriptive."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
import common as C, boot

D1M = Path("/workspace/third_party/Derm1M/linear_probe"); LPD = Path("/workspace/data/p1_dermfmzero/lp/linear_probe")
OUT = Path("/workspace/data/p1_dermlip/runs"); CSVD = Path("/workspace/data/p1_dermlip/csv")
MODELS = {"DermLIP_ViT-B-16": "open_clip_hf-hub:redlessone/DermLIP_ViT-B-16",
          "DermLIP_PanDerm-B": "open_clip_hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256"}
DATA = {"HAM": LPD / "HAM-official-7-lp/meta.csv", "PAD": LPD / "pad-lp/meta.csv"}
TARGET = {("HAM", "DermLIP_ViT-B-16"): 0.852, ("PAD", "DermLIP_ViT-B-16"): 0.761,
          ("HAM", "DermLIP_PanDerm-B"): 0.881, ("PAD", "DermLIP_PanDerm-B"): 0.740}
ENV = {**os.environ, "HF_HOME": "/workspace/.hf_home", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "../src", "CUDA_VISIBLE_DEVICES": "0"}
HAMC = Path("/workspace/data/p1_ham/HAM10000_clean/ISIC2018_splits/HAM_clean.csv")


def their(model, csv, tag):
    od = OUT / tag; od.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "linear_eval.py", "--batch_size", "1000", "--model", MODELS[model], "--csv_filename", f"{tag}_results.csv",
           "--output_dir", str(od), "--csv_path", str(csv), "--image_key", "image_path", "--percent_data", "1"]
    r = subprocess.run(cmd, cwd=D1M, env=ENV, capture_output=True, text=True); open(od / "log.txt", "w").write(r.stdout + "\n" + r.stderr)
    if r.returncode != 0: print("FAILED", tag, r.stderr[-1500:], flush=True); sys.exit(1)
    res = pd.read_csv(od / f"{tag}_results.csv").iloc[-1].to_dict(); pred = pd.read_csv(od / f"{Path(csv).stem}.csv")
    return res, pred


def gate():
    rows = []
    for ds, csv in DATA.items():
        for mo in MODELS:
            res, pred = their(mo, csv, f"gate_{ds}_{mo}"); acc = float(res["ACC"]); t = TARGET[(ds, mo)]
            pred.to_csv(OUT / f"gate_{ds}_{mo}_pred.csv", index=False)
            rows.append({"dataset": ds, "model": mo, "published_acc": t, "their_code_acc": acc, "diff": acc - t, "reproduced_0.05": abs(acc - t) <= 0.05,
                         "their_code_wf1": float(res["W_F1"]), "their_code_bacc": float(res["BACC"]), "their_code_auroc": float(res["AUROC"]), "n_test": len(pred)})
            print("E7_GATE", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.RES / "e7_gate.csv", index=False)


def ham_frame():
    m = pd.read_csv(DATA["HAM"]); m["image"] = m.image_path.str.split("/").str[-1]
    h = pd.read_csv(HAMC).set_index("image"); assert set(m.image) == set(h.index)
    assert (h.loc[m.image, "label"].to_numpy() == m.label.to_numpy()).all(), "label coding differs from HAM_clean"
    m["lesion_id"] = h.loc[m.image, "lesion_id"].to_numpy(); return m, h


def resplit():
    from sklearn.model_selection import StratifiedGroupKFold
    m, h = ham_frame(); hc = pd.read_csv(HAMC)                                     # E6's fold assignment is defined on HAM_clean order
    fo = np.empty(len(hc), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(hc)), hc.label, hc.lesion_id)): fo[te] = f
    fold = dict(zip(hc.image, fo)); CSVD.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        f = m.image.map(fold).to_numpy(); sp = np.where(f == k, "test", np.where(f == (k + 1) % 10, "val", "train"))
        csv = CSVD / f"HAM_rs{k}.csv"; m.assign(split=sp)[["image_path", "label", "split", "diag"]].to_csv(csv, index=False)
        for mo in MODELS:
            _, pred = their(mo, csv, f"rs{k}_{mo}"); pred.to_csv(OUT / f"rs{k}_{mo}_pred.csv", index=False); print("E7 resplit", k, mo, len(pred), flush=True)


def probs_of(pred, names):
    p = pred.assign(image=pred.filename.astype(str).str.split("/").str[-1]).set_index("image").loc[names]
    return p[[c for c in p.columns if c.startswith("probability_class_")]].to_numpy()


def acc_contrast(FB, pa, pb):
    r = FB.contrast(pa, pb)["err"]                                                  # accuracy = 1 - error
    return {"acc_r7": 1 - r["val_a"], "acc_dermlip": 1 - r["val_b"], "diff": -r["diff"], "lo": -r["hi"], "hi": -r["lo"], "lo95": -r["hi95"], "hi95": -r["lo95"], "p": r["p"]}


def run():
    from e1 import record, save_tables
    G = pd.read_csv(C.RES / "e7_gate.csv"); rows, rows_ch, rows_fl, sc = [], [], [], []
    fl = pd.read_csv(C.ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
    # ---- HAM, their split
    m, h = ham_frame(); e6i = {n: i for i, n in enumerate(pd.read_csv(HAMC).image)}; V = np.load(C.FE / "e6_v7.npy").astype(np.float32)
    sets = {}
    for ds in ("HAM", "PAD"):
        if ds == "HAM":
            d = m; X = V[[e6i[n] for n in d.image]]; clus = d.lesion_id.to_numpy()
            A = fl.reindex(d.image.str.replace(".jpg", "", regex=False))[C.FLAGS].fillna(False).astype(int).to_numpy()
        else:
            d = pd.read_csv(DATA["PAD"]); d["image"] = d.image_path.str.split("/").str[-1]
            sys.path.insert(0, str(C.ROOT / "scripts/replication/p27_padufes")); import evaluate as P27
            md = pd.read_csv(P27.W / "table.csv"); gi = {n: i for i, n in enumerate(md.img_id)}; assert set(d.image) <= set(gi), "PAD image ids differ from P27"
            X = np.load(P27.W / "v7l.npy").astype(np.float32)[[gi[n] for n in d.image]]; clus = d.image.str.split("_").str[1].to_numpy(); A = None
        idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.label.to_numpy()[i] for s, i in idx.items()}
        Xs = {s: X[i] for s, i in idx.items()}; P = {}
        for arm in ("R5", "R7"):
            P[arm], ch = C.fit_arm(arm, None, Xs, y, None if A is None else A[idx["train"]]); record(f"E7_{ds}", rows_ch, rows_fl, arm, "their", ch, C.FLAGS if A is not None else [])
            print("E7", ds, arm, ch, round(float((P[arm]["test"].argmax(1) == y["test"]).mean()), 4), flush=True)
        names = d.image.to_numpy()[idx["test"]]; FB = boot.FoldBoot([(y["test"], clus[idx["test"]])])
        for mo in MODELS:
            pd_ = probs_of(pd.read_csv(OUT / f"gate_{ds}_{mo}_pred.csv"), names); rep = bool(G[(G.dataset == ds) & (G.model == mo)]["reproduced_0.05"].iloc[0])
            for arm in ("R7", "R5"):
                rows.append({"dataset": ds, "setting": "their split", "comparison": f"{arm} - {mo}", "arm": arm, "model": mo, "reproduced": rep,
                             "primary": arm == "R7" and rep, **acc_contrast(FB, [P[arm]["test"]], [pd_])})
        for arm in ("R5", "R7"):
            sc.append(pd.DataFrame({"dataset": ds, "split": "their", "arm": arm, "image": names, "cluster": clus[idx["test"]], "label": y["test"],
                                    **{f"p{c}": P[arm]["test"][:, c] for c in range(P[arm]["test"].shape[1])}}))
    # ---- HAM, E6 lesion-disjoint re-splits (descriptive)
    E6 = pd.read_csv(C.RES / "e6_scores.csv.gz"); E6 = E6[E6.arm == "R7"]; pc = [f"p{c}" for c in range(7)]
    for mo in MODELS:
        pa, pb, folds = [], [], []
        for k in range(5):
            e = E6[E6.split == f"rs{k}"]; pa.append(e[pc].to_numpy()); pb.append(probs_of(pd.read_csv(OUT / f"rs{k}_{mo}_pred.csv"), e.image.to_numpy()))
            folds.append((e.label.to_numpy(), e.lesion_id.to_numpy()))
        rows.append({"dataset": "HAM", "setting": "E6 lesion-disjoint re-splits (mean of 5)", "comparison": f"R7 - {mo}", "arm": "R7", "model": mo,
                     "reproduced": None, "primary": False, **acc_contrast(boot.FoldBoot(folds), pa, pb)})
    R = pd.DataFrame(rows); fam = R.primary.to_numpy(); R["p_holm"] = np.nan
    if fam.any():
        p = R.loc[fam, "p"].to_numpy(); o = np.argsort(p); adj = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o])); pa_ = np.empty_like(p); pa_[o] = adj
        R.loc[fam, "p_holm"] = pa_
    R["improved"] = np.where(R.primary, (R.p_holm < 0.05) & (R["diff"] > 0), None)
    R.to_csv(C.RES / "e7_comparison.csv", index=False); pd.concat(sc).to_csv(C.RES / "e7_scores.csv.gz", index=False); save_tables(rows_ch, rows_fl)
    md = ["# E7 — DermLIP (Derm1M) vs v7L, full-shot linear probe (accuracy)", "", "## Gate (Derm1M's linear_eval.py, unmodified; DermFM-Zero benchmark splits)", "",
          G.round(4).to_markdown(index=False), "", "## Comparisons (bootstrap clusters: HAM lesion, PAD patient; 95 % intervals and 97.5 % beside; Holm over reproduced pairs)", "",
          "| dataset | setting | comparison | acc arm | acc DermLIP | diff | 95 % | 97.5 % | p | p Holm | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        v = ("improved" if r.improved else "not improved") if r.primary else "descriptive"
        md.append(f"| {r.dataset} | {r.setting} | {r.comparison} | {r.acc_r7:.4f} | {r.acc_dermlip:.4f} | {r['diff']:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] | "
                  f"[{r.lo:+.4f}, {r.hi:+.4f}] | {r.p:.4f} | {'' if np.isnan(r.p_holm) else f'{r.p_holm:.4f}'} | {v} |")
    md += ["", "PAD-UFES-20 has no artifact flags, so R7 and R5 there erase nothing (the v7 view head only). HAM uses the ISIC 2019 flags (missing = 0)."]
    open(C.RES / "e7_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md), flush=True); print("E7_DONE", flush=True)


if __name__ == "__main__":
    {"gate": gate, "resplit": resplit, "run": run}[sys.argv[1]]()

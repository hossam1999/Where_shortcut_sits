"""A71 amendment 3 (P1 Part 2 trim): E8 and E9 on vF-img-PD, all reported (no verdict).
  e8          MONET label-free flags (v7l_p1/e8.py registered rule: concept scores for vignetting / dark corner and purple pen / ink, the
              top-scoring training images flagged so that each flag's training prevalence equals the matching human flag's) replace the
              human ISIC flags in vF-img-PD's within-class LEACE on the BCN20000 lesion-disjoint folds rs0-rs4: E1 natural task (8 classes,
              selection by validation W-F1 as a3.panderm_bcn) and E2 location test (disc flag kept; training-environment validation by
              AUROC as a3.loc_bcn).  vF-img-PD(MONET) - vF-img-PD(human) and - the PanDerm-L probe (R0), lesion-level FoldBoot.
  budget_pad / budget_bcn <pos>   label budget: flags (disc; for BCN also the ISIC flags) kept for nested random 5 / 10 / 25 / 50 % of
              training images (rest 0 = unknown), seeds 0-2 (v7l_p1/e9.keep_mask: one permutation per seed and split), alpha / C by the
              same validation rule each time; 100 % = the a3 fit.  Reversed AUROC inside / outside and clean AUROC.
  calib       Brier and ECE (15 equal-width bins; v7l_p1/e9.ece) for vF-img-PD and the PanDerm-L probe on the four Step 3 datasets and
              the PAD E5 / BCN E2 location tests.
  cost        per-component cost table from results/final/efficiency_cost.json (+ head time).
  summary     tables + results/v7l_p1/e8e9_vfimgpd.md"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, vfpd, a3, ablate as AB
RES = ROOT / "results/v7l_p1"; FRES = ROOT / "results/final"; OUTD = Path("/workspace/data/final/p1pd"); OUTD.mkdir(exist_ok=True)
FRACS = (0.05, 0.10, 0.25, 0.50)


def _bcn():
    import common as C
    df = C.load_df(); return C, df, C.fold_ids(df), C.flags(df)[0], df.lesion_id.to_numpy(), df.image.to_numpy()


def e8():
    import boot, e8 as E8
    from wtss.synthetic import presence_vector
    C, df, fo, Ah, les, names = _bcn(); Y = df.label.to_numpy(); Yb = df.binary_label.to_numpy().astype(int)
    S = pd.read_csv(RES / "e8_monet_scores.csv.gz").set_index("image").loc[names].reset_index()
    B = a3.PDB("bcn", "bcn", list(names)); E1 = pd.read_csv(RES / "e1_scores.csv.gz"); pc = [f"p{c}" for c in range(C.K)]
    ref1 = pd.read_csv(FRES / "complete_rows/panderm_bcn.csv"); rows, sc, chs = [], [], []
    pr = {"MONET": [], "human": [], "R0": []}; folds = []
    for k in range(5):
        sp = f"rs{k}"; idx = C.split_idx(df, fo, sp); te = idx["test"]; Am = np.zeros((len(df), len(E8.CONCEPTS)), int); Am[idx["train"]] = E8.monet_flags(S, Ah, idx["train"])
        Pm, chm = a3.fit_vfimg(B, Y, idx, "wf1", A=Am); Ph, chh = a3.fit_vfimg(B, Y, idx, "wf1", A=Ah)
        r = ref1[ref1.split == sp].vF_img_PD.iloc[0]; assert abs(VFm.score("wf1", Y[te], Ph) - r) < 1e-9, ("human refit != a3", sp)
        e = E1[(E1.split == sp) & (E1.arm == "R0")].set_index("image").loc[names[te]]
        pr["MONET"].append(Pm); pr["human"].append(Ph); pr["R0"].append(e[pc].to_numpy()); folds.append((Y[te], les[te]))
        chs.append({"setting": "E1", "split": sp, "alpha_monet": chm["alpha"], "C_monet": chm["C"], "flags_used_monet": chm["leace_flags_used"], "alpha_human": chh["alpha"], "C_human": chh["C"], "flags_used_human": chh["leace_flags_used"]})
        sc.append(pd.DataFrame({"setting": "E1", "split": sp, "image": names[te], "lesion_id": les[te], "label": Y[te], **{c: Pm[:, n] for n, c in enumerate(pc)}}))
        print("E1", sp, chs[-1], flush=True)
    FB = boot.FoldBoot(folds)
    for name, b in (("vF-img-PD(MONET) - vF-img-PD(human)", "human"), ("vF-img-PD(MONET) - PanDerm-L probe (R0)", "R0")):
        r = FB.contrast(pr["MONET"], pr[b])
        for m in ("wf1", "bacc", "auroc_w", "auroc_m", "aupr_w", "aupr_m"): rows.append({"setting": "E1 natural task", "contrast": name, "position": "", "test": "", "metric": m, **r[m]})
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fn = list(tab.image[tab.feasible]); fpos = {n: j for j, n in enumerate(fn)}
    E2 = pd.read_csv(RES / "e2_scores.csv.gz"); E2 = E2[(E2.arm == "R0") & (E2.validation == "train_env")]
    H = pd.read_csv("/workspace/data/final/a3/vfimgpd_locbcn_scores.csv")
    for v in ("inside", "outside"):
        Bd = a3.PDB(f"bcnloc_{v}", f"bcnloc_{v}", fn); p2 = {(w, a): [] for w in ("reversed", "clean") for a in ("MONET", "human", "R0")}; folds2 = []
        for k in range(5):
            sp = f"rs{k}"; idx = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}; y = {s_: Yb[i] for s_, i in idx.items()}
            pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                    "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
            def bl(s_):
                rows_ = idx[s_]; o = [b[rows_].copy() for b in B]; p = pres[s_]; j = np.array([fpos[n] for n in names[rows_][p]], int)
                for t, b in enumerate(o): b[p] = Bd[t][j]
                return o
            Bs, ix = a3._stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", [b[idx["test"]] for b in B])])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + len(E8.CONCEPTS)), int)
            A[ix["train"]] = np.c_[pres["train"].astype(int), E8.monet_flags(S, Ah, idx["train"])]
            P, ch = a3.fit_vfimg(Bs, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]})
            h = H[(H.split == sp) & (H.position == v)].set_index("image").loc[names[idx["test"]]]; e = E2[(E2.split == sp) & (E2.position == v)].set_index("image").loc[names[idx["test"]]]
            for w, col in (("reversed", "p_reversed"), ("clean", "p_clean")):
                p2[(w, "MONET")].append(P[w]); p2[(w, "human")].append(np.c_[1 - h[col], h[col]]); p2[(w, "R0")].append(np.c_[1 - e[col], e[col]])
            folds2.append((y["test"], les[idx["test"]])); chs.append({"setting": f"E2 {v}", "split": sp, "alpha_monet": ch["alpha"], "C_monet": ch["C"], "flags_used_monet": ch["leace_flags_used"]})
            sc.append(pd.DataFrame({"setting": f"E2_{v}", "split": sp, "image": names[idx["test"]], "lesion_id": les[idx["test"]], "label": y["test"], "p_reversed": P["reversed"][:, 1], "p_clean": P["clean"][:, 1]}))
            print("E2", v, sp, chs[-1], flush=True)
        FB2 = boot.FoldBoot(folds2)
        for w in ("reversed", "clean"):
            for name, b in (("vF-img-PD(MONET) - vF-img-PD(human)", "human"), ("vF-img-PD(MONET) - PanDerm-L probe (R0)", "R0")):
                r = FB2.contrast(p2[(w, "MONET")], p2[(w, b)])
                for m in ("auroc", "bacc", "wf1"): rows.append({"setting": "E2 location test", "contrast": name, "position": v, "test": w, "metric": m, **r[m]})
    R = pd.DataFrame(rows); R["label"] = "reported"; R.to_csv(RES / "e8_vfimgpd.csv", index=False); pd.DataFrame(chs).to_csv(RES / "e8_vfimgpd_choices.csv", index=False)
    pd.concat(sc).to_csv(RES / "e8_vfimgpd_scores.csv.gz", index=False); print(R.round(4).to_string(), "\nE8PD_DONE", flush=True)


def budget_pad():
    from e9 import keep_mask
    Lc = Path("/workspace/data/final/loc"); d = pd.read_csv(Lc / "table_e5.csv"); nm = d.img_id.to_numpy(); st = np.array([Path(n).stem + ".png" for n in nm])
    pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int); idx = {s_: np.flatnonzero((d.split == s_).to_numpy()) for s_ in ("train", "val", "test")}; te = idx["test"]
    Bc = vfpd.whole("padloc_clean", list(st)) + [vfpd.lesion("pad", list(nm))]; rows = []
    from sklearn.metrics import roc_auc_score
    for v in ("inside", "outside"):
        dn = list(nm[pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = vfpd.whole(f"padloc_{v}", [Path(n).stem + ".png" for n in dn]) + [vfpd.lesion(f"padloc_{v}", dn)]
        def bl(rows_, disc=True):
            o = [b[rows_].copy() for b in Bc]
            if disc:
                pr = pres[rows_]; j = np.array([dpos[nm[r]] for r in rows_[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = a3._stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); ntr = len(idx["train"])
        for seed in range(3):
            for f in FRACS + (1.0,):
                keep = keep_mask(ntr, f, seed, "rs0") if f < 1 else np.ones(ntr, bool); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]] & keep
                P, ch = a3.fit_vfimg(B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]})
                rows.append({"setting": "PAD E5", "position": v, "split": "P27", "seed": seed, "frac": f, "alpha": ch["alpha"], "C": ch["C"], "flags_used": ch["leace_flags_used"],
                             "auroc_reversed": roc_auc_score(y[te], P["reversed"][:, 1]), "auroc_clean": roc_auc_score(y[te], P["clean"][:, 1])})
                print("pad", v, seed, f, round(rows[-1]["auroc_reversed"], 4), flush=True)
                if f == 1.0 and seed > 0: rows[-1]["note"] = "100 % is deterministic (same fit for every seed)"
    pd.DataFrame(rows).to_csv(OUTD / "budget_pad.csv", index=False); print("BUDGET_PAD_DONE", flush=True)


def budget_bcn(v):
    import boot
    from e9 import keep_mask
    from wtss.synthetic import presence_vector
    C, df, fo, Aall, les, names = _bcn(); Yb = df.binary_label.to_numpy().astype(int)
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fn = list(tab.image[tab.feasible]); fpos = {n: j for j, n in enumerate(fn)}
    B = a3.PDB("bcn", "bcn", list(names)); Bd = a3.PDB(f"bcnloc_{v}", f"bcnloc_{v}", fn); rows = []
    H = pd.read_csv("/workspace/data/final/a3/vfimgpd_locbcn_scores.csv")
    for k in range(5):
        sp = f"rs{k}"; idx = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}; y = {s_: Yb[i] for s_, i in idx.items()}
        pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
        def bl(s_):
            rows_ = idx[s_]; o = [b[rows_].copy() for b in B]; p = pres[s_]; j = np.array([fpos[n] for n in names[rows_][p]], int)
            for t, b in enumerate(o): b[p] = Bd[t][j]
            return o
        Bs, ix = a3._stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", [b[idx["test"]] for b in B])])
        yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); ntr = len(idx["train"])
        h = H[(H.split == sp) & (H.position == v)].set_index("image").loc[names[idx["test"]]]
        rows.append({"setting": "BCN E2", "position": v, "split": sp, "seed": -1, "frac": 1.0, "auroc_reversed": boot.point(y["test"], np.c_[1 - h.p_reversed, h.p_reversed])["auroc"],
                     "auroc_clean": boot.point(y["test"], np.c_[1 - h.p_clean, h.p_clean])["auroc"], "note": "100 % = the a3.loc_bcn fit (saved scores; deterministic)"})
        for seed in range(3):
            for f in FRACS:
                keep = keep_mask(ntr, f, seed, sp); A = np.zeros((len(yy), 1 + Aall.shape[1]), int)
                A[ix["train"]] = np.c_[(pres["train"] & keep).astype(int), Aall[idx["train"]] * keep[:, None]]
                P, ch = a3.fit_vfimg(Bs, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]})
                rows.append({"setting": "BCN E2", "position": v, "split": sp, "seed": seed, "frac": f, "alpha": ch["alpha"], "C": ch["C"], "flags_used": ch["leace_flags_used"],
                             "auroc_reversed": boot.point(y["test"], P["reversed"])["auroc"], "auroc_clean": boot.point(y["test"], P["clean"])["auroc"]})
                print("bcn", v, sp, seed, f, round(rows[-1]["auroc_reversed"], 4), flush=True)
        pd.DataFrame(rows).to_csv(OUTD / f"budget_bcn_{v}.csv", index=False)
    print("BUDGET_BCN_DONE", v, flush=True)


def calib():
    from e9 import ece
    rows = []
    def add(setting, arm, y, P, split=""):
        P = np.asarray(P, float); K = P.shape[1]; Yh = np.eye(K)[y]
        rows.append({"setting": setting, "split": split, "arm": arm, "n": len(y), "brier": float(((P - Yh) ** 2).sum(1).mean()) if K > 2 else float(((P[:, 1] - y) ** 2).mean()),
                     "ece15": ece(P.max(1), (P.argmax(1) == y).astype(float))})
    S = pd.read_csv(FRES / "step3_pd_scores.csv.gz")
    for (ds, arm), g in S.groupby(["dataset", "arm"]):
        pc = [c for c in g.columns if c.startswith("p") and c[1:].isdigit() and g[c].notna().all()]; add(f"Step 3 {ds}", arm, g.label.to_numpy().astype(int), g[pc].to_numpy())
    Lc = Path("/workspace/data/final/loc"); d = pd.read_csv(Lc / "table_e5.csv"); nm = d.img_id.to_numpy(); st = np.array([Path(n).stem + ".png" for n in nm])
    pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int); idx = {s_: np.flatnonzero((d.split == s_).to_numpy()) for s_ in ("train", "val", "test")}; te = idx["test"]
    Bc = vfpd.whole("padloc_clean", list(st)) + [vfpd.lesion("pad", list(nm))]
    for v in ("inside", "outside"):
        dn = list(nm[pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = vfpd.whole(f"padloc_{v}", [Path(n).stem + ".png" for n in dn]) + [vfpd.lesion(f"padloc_{v}", dn)]
        def bl(rows_, disc=True):
            o = [b[rows_].copy() for b in Bc]
            if disc:
                pr = pres[rows_]; j = np.array([dpos[nm[r]] for r in rows_[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = a3._stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
        P, _ = a3.fit_vfimg(B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]})
        for w in ("reversed", "clean"):
            q = pd.read_csv(Lc / f"probe_PanDerm_{v}_{w}.csv").set_index("image").loc[st[te]].p1.to_numpy()
            add(f"PAD E5 {v} {w}", "vF-img-PD", y[te], P[w]); add(f"PAD E5 {v} {w}", "PanDerm-L", y[te], np.c_[1 - q, q])
    H = pd.read_csv("/workspace/data/final/a3/vfimgpd_locbcn_scores.csv"); E2 = pd.read_csv(RES / "e2_scores.csv.gz"); E2 = E2[(E2.arm == "R0") & (E2.validation == "train_env")]
    for (v, sp), g in H.groupby(["position", "split"]):
        e = E2[(E2.position == v) & (E2.split == sp)].set_index("image").loc[g.image]
        for w, col in (("reversed", "p_reversed"), ("clean", "p_clean")):
            add(f"BCN E2 {v} {w}", "vF-img-PD", g.label.to_numpy(), np.c_[1 - g[col], g[col]], sp); add(f"BCN E2 {v} {w}", "PanDerm-L", e.label.to_numpy(), np.c_[1 - e[col], e[col]], sp)
    R = pd.DataFrame(rows); R.to_csv(OUTD / "calib_runs.csv", index=False)
    Sm = R.groupby(["setting", "arm"])[["brier", "ece15"]].mean().reset_index(); Sm["label"] = "reported"; Sm.to_csv(RES / "e9_calibration_vfimgpd.csv", index=False)
    print(Sm.round(4).to_string(), flush=True)


def cost():
    c = json.load(open(FRES / "efficiency_cost.json")); h = FRES / "efficiency_rows/head_ms_mskcc.json"; head = json.load(open(h)) if h.exists() else {}
    rows = [{"component": "PanDerm-L pass (one view, W hooks)", "ms_per_image": c["components"]["panderm_pass_1view"]["ms_per_image"], "peak_gpu_gb": c["components"]["panderm_pass_1view"]["peak_gpu_gb"]},
            {"component": "lesion segmenter (U-Net, flip TTA)", "ms_per_image": c["components"]["segmenter"]["ms_per_image"], "peak_gpu_gb": c["components"]["segmenter"]["peak_gpu_gb"]},
            {"component": "lesion view preparation (CPU)", "ms_per_image": c["components"]["lesion_view_prep_cpu_ms"], "peak_gpu_gb": 0.0},
            {"component": "LEACE + head (CPU, MSKCC test)", "ms_per_image": head.get("Full", np.nan), "peak_gpu_gb": 0.0},
            {"component": "vF-img-PD end to end (24 passes + segmenter + views)", "ms_per_image": c["variants"]["Full"]["gpu_ms_per_image"] + c["variants"]["Full"]["cpu_view_prep_ms_per_image"] + head.get("Full", 0),
             "peak_gpu_gb": c["variants"]["Full"]["peak_gpu_gb"]}]
    R = pd.DataFrame(rows); R["machine"] = c["gpu"]; R["label"] = "reported"; R.to_csv(RES / "e9_cost_vfimgpd.csv", index=False); print(R.round(3).to_string(), flush=True)


def summary():
    import glob
    B = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUTD / "budget_*.csv")))], ignore_index=True)
    S = B.groupby(["setting", "position", "frac"])[["auroc_reversed", "auroc_clean"]].agg(["mean", "std"]).reset_index()
    S.columns = ["_".join(c).strip("_") for c in S.columns]; S["label"] = "reported"; S.to_csv(RES / "e9_budget_vfimgpd.csv", index=False)
    B.to_csv(RES / "e9_budget_vfimgpd_runs.csv", index=False); print(S.round(4).to_string(), flush=True)


if __name__ == "__main__":
    f = globals()[sys.argv[1]]; f(*sys.argv[2:])

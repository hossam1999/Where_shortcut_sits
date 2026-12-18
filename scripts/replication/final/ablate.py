"""A73 amendment 7: component ablation of vF-img-PD (all rows "reported", no verdicts).  Cached PanDerm-L features only.
Arms (same BlockProbe head, grid and tie rule; alpha / C by the same rule on the same validation data as vF-img-PD):
  A0 PanDerm-L probe (their code; existing predictions)   A1 lesion-masked view only, no erasure   A2 W (15/18/21/G), no erasure
  A3 W + L (masked + ring), no erasure   A4 = vF-img-PD (W + L + within-class LEACE)   A5 W + LEACE   A6 L + LEACE
Head weights: 1 for each W block, alpha for the lesion block (as vF).  LEACE = vf.leace_map over the arm's concatenated blocks, eligible
flags only (vf.eligible), exactly as vF.  A4 is checked to reproduce the a3 / Step 3 vF-img-PD value.
    python ablate.py pad | step3 | a0_prep | a0_run | ham | cbd | bcn | table"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, vfpd, a3
from probe import BlockProbe
RES = ROOT / "results/final"; ROWS = RES / "ablation_rows"; ROWS.mkdir(exist_ok=True); SAVE = Path("/workspace/data/final/ablation"); SAVE.mkdir(exist_ok=True)
ARMS = {"A1": (False, "masked", False), "A2": (True, None, False), "A3": (True, "both", False), "A4": (True, "both", True), "A5": (True, None, True), "A6": (False, "both", True)}
CONTRASTS = [("A4", "A3", "erasure"), ("A3", "A2", "lesion views"), ("A2", "A0", "layers + head"), ("A4", "A5", "drop views"), ("A4", "A6", "drop layers"), ("A1", "A0", "masking")]
NAME = {"A0": "PanDerm-L probe", "A1": "masking alone", "A2": "layers (W)", "A3": "W + L", "A4": "vF-img-PD", "A5": "W + LEACE", "A6": "L + LEACE"}


class Arm:
    def __init__(self, arm, alpha, C): self.w, self.l, self.e = ARMS[arm]; self.alpha, self.C = alpha, C

    def _sel(self, B):
        return (list(B[:4]) if self.w else []) + ([B[4]] if self.l == "both" else [B[4][:, :2048]] if self.l == "masked" else [])

    def fit(self, B, y, A=None):
        S = self._sel(B); self.dims = [b.shape[1] for b in S]; self.used = VFm.eligible(A, y) if self.e else []; self.f = None
        if self.used: self.f = VFm.leace_map(np.concatenate(S, 1), y, np.asarray(A)[:, self.used])
        wts = ([1.0] * 4 if self.w else []) + ([self.alpha] if self.l else [])
        self.m = BlockProbe(wts, self.C, maxiter=500); self.m.fit(self._t(S), y); return self

    def _t(self, S):
        if self.f is None: return list(S)
        Z = self.f(np.concatenate(S, 1)).astype(np.float64); cut = np.cumsum([0] + self.dims); return [Z[:, cut[i]:cut[i + 1]] for i in range(len(S))]

    def predict_proba(self, B): return self.m.predict_proba(self._t(self._sel(B)))


def fit_arm(arm, B, y, ix, metric, A=None, extra=None):
    """As a3.fit_vfimg, for one arm: grid on ix['val'] by metric (ties -> smaller alpha, then smaller C), fit on ix['train']."""
    tr, va = ix["train"], ix["val"]; At = None if A is None else np.asarray(A)[tr]
    a, c, sc = VFm.grid(lambda a, c: VFm.score(metric, y[va], Arm(arm, a, c).fit([b[tr] for b in B], y[tr], At).predict_proba([b[va] for b in B])))
    m = Arm(arm, a, c).fit([b[tr] for b in B], y[tr], At)
    return {k: m.predict_proba([b[r] for b in B]) for k, r in extra.items()}, {"alpha": a, "C": c, "leace_flags_used": len(m.used or [])}


def _ci(d):
    d = np.asarray(d)[np.isfinite(d)]; p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)), "p": p, "p_text": "< 1e-4" if p == 0 else f"{p:.4g}", "n_draws_usable": len(d)}


# ---------------------------------------------------------------- location tests: one FoldBoot over both positions (same test images / clusters)
def _loc_rows(bench, unit, FB, P, ch, arms, positions=("inside", "outside")):
    """P[(arm, pos, which)] = list of per-fold (n x 2) probabilities; FB = boot.FoldBoot over the test folds (identical in both positions)."""
    import boot
    pt = {k: float(np.mean([boot.point(y, p)["auroc"] for y, p in zip(FB.y, v)])) for k, v in P.items()}
    D = {k: FB.dist(v)["auroc"] for k, v in P.items()}; rows, inter = [], []
    for v in positions:
        for which in ("reversed", "clean"):
            for a in arms:
                if (a, v, which) not in P: continue
                rows.append({"benchmark": bench, "position": v, "test": which, "metric": "auroc", "kind": "arm", "arm": a, "arm_name": NAME[a], "value": pt[(a, v, which)],
                             **_ci(D[(a, v, which)]), "alpha": ch.get((a, v), {}).get("alpha"), "C": ch.get((a, v), {}).get("C"), "leace_flags_used": ch.get((a, v), {}).get("leace_flags_used"),
                             "bootstrap_unit": unit, "label": "reported"})
            for a, b, what in CONTRASTS:
                if (a, v, which) not in P or (b, v, which) not in P: continue
                rows.append({"benchmark": bench, "position": v, "test": which, "metric": "auroc", "kind": "contrast", "arm": f"{a} - {b}", "arm_name": what,
                             "value": pt[(a, v, which)] - pt[(b, v, which)], **_ci(D[(a, v, which)] - D[(b, v, which)]), "bootstrap_unit": unit, "label": "reported"})
    for a in ("A1", "A4"):
        if not all((x, v, "reversed") in P for x in (a, "A0") for v in ("inside", "outside")): continue
        go = pt[(a, "outside", "reversed")] - pt[("A0", "outside", "reversed")]; gi = pt[(a, "inside", "reversed")] - pt[("A0", "inside", "reversed")]
        do = D[(a, "outside", "reversed")] - D[("A0", "outside", "reversed")]; di = D[(a, "inside", "reversed")] - D[("A0", "inside", "reversed")]
        for q, val, d in ((f"{a} - A0, disc outside", go, do), (f"{a} - A0, disc inside", gi, di), (f"interaction ({a} - A0) outside - ({a} - A0) inside", go - gi, do - di)):
            inter.append({"benchmark": bench, "arm": a, "arm_name": NAME[a], "quantity": q, "metric": "reversed-test auroc", "value": val, **_ci(d), "bootstrap_unit": unit, "label": "reported"})
    return rows, inter


def pad():
    """PAD-UFES-20 E5 location test (a3.loc_pad data); A0 = PanDerm-L probe refitted on the disc data with their code (probe_PanDerm_*)."""
    import boot
    Lc = Path("/workspace/data/final/loc"); d = pd.read_csv(Lc / "table_e5.csv"); nm = d.img_id.to_numpy(); st = np.array([Path(n).stem + ".png" for n in nm])
    pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int); idx = {s_: np.flatnonzero((d.split == s_).to_numpy()) for s_ in ("train", "val", "test")}
    Bc = vfpd.whole("padloc_clean", list(st)) + [vfpd.lesion("pad", list(nm))]; te = idx["test"]; FB = boot.FoldBoot([(y[te], d.patient_id.to_numpy()[te])])
    ref = pd.read_csv(RES / "complete_rows/loc_pad.csv"); P, ch = {}, {}
    for v in ("inside", "outside"):
        dn = list(nm[pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = vfpd.whole(f"padloc_{v}", [Path(n).stem + ".png" for n in dn]) + [vfpd.lesion(f"padloc_{v}", dn)]
        def bl(rows, disc=True):
            o = [b[rows].copy() for b in Bc]
            if disc:
                pr = pres[rows]; j = np.array([dpos[nm[r]] for r in rows[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = a3._stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
        for which in ("reversed", "clean"):
            q = pd.read_csv(Lc / f"probe_PanDerm_{v}_{which}.csv").set_index("image").loc[st[te]].p1.to_numpy(); P[("A0", v, which)] = [np.c_[1 - q, q]]
        for arm in ARMS:
            Pa, c = fit_arm(arm, B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]}); ch[(arm, v)] = c
            for which in ("reversed", "clean"): P[(arm, v, which)] = [Pa[which]]
            print("pad", v, arm, c, flush=True)
        for which in ("reversed", "clean"):                                           # A4 must reproduce the a3 vF-img-PD row
            r = ref[ref.benchmark.str.contains(f"disc {v} the lesion \\({which} test\\)")].vF_img_PD.iloc[0]; a4 = boot.point(y[te], P[("A4", v, which)][0])["auroc"]
            assert abs(a4 - r) < 1e-9, ("A4 != vF-img-PD", v, which, a4, r)
    rows, inter = _loc_rows("PAD-UFES-20 location test (E5)", "patient", FB, P, ch, ["A0"] + list(ARMS))
    pd.DataFrame(rows).to_csv(ROWS / "pad.csv", index=False); pd.DataFrame(inter).to_csv(ROWS / "pad_interaction.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(), "\n", pd.DataFrame(inter).round(4).to_string(), flush=True)


def step3():
    """The four Step 3 datasets: A0 (gate predictions), A2, A3, A4.  No flags -> LEACE inactive: A4 is fitted as vF-img-PD (vfpd.model at
    its recorded choice) and checked equal to A3 at the same alpha / C and to the Step 3 scores; A3 / A2 alpha / C by the same rule."""
    import s3
    ch3 = json.load(open(RES / "step3_pd_choices.json")); S = pd.read_csv(RES / "step3_pd_scores.csv.gz"); rows = []
    for ds in vfpd.DS:
        t, y, idx, B = vfpd.data(ds); tr, va, te = idx["train"], idx["val"], idx["test"]; yt = y[te]; cl = t.cluster.to_numpy()[te]; K = s3.NCLS[ds]; m = s3.metric(ds)
        unit = {"HIBA": "patient", "MSKCC": "patient", "PATCH16": "slide", "Dermnet": "image"}[ds]
        P = {"A0": pd.read_csv(f"/workspace/data/final/step3/runs/{ds}_panderm_test.csv").set_index("image").loc[t.image.to_numpy()[te]][[f"p{c}" for c in range(K)]].to_numpy()}
        s = ch3[f"{ds}|vF-img-PD"]; P["A4"] = vfpd.model(s["alpha"], s["C"]).fit([b[tr] for b in B], y[tr]).predict_proba([b[te] for b in B]); chs = {"A4": {"alpha": s["alpha"], "C": s["C"], "leace_flags_used": 0}}
        sv = S[(S.dataset == ds) & (S.arm == "vF-img-PD")].set_index("image").loc[t.image.to_numpy()[te]][[f"p{c}" for c in range(K)]].to_numpy()
        assert np.abs(sv - P["A4"]).max() < 1e-6, (ds, "A4 != Step 3 vF-img-PD")
        for arm in ("A2", "A3"):
            Pa, c = fit_arm(arm, B, y, idx, m, extra={"test": te}); P[arm] = Pa["test"]; chs[arm] = c; print(ds, arm, c, flush=True)
        a3same = Arm("A3", s["alpha"], s["C"]).fit([b[tr] for b in B], y[tr]).predict_proba([b[te] for b in B])
        eq = float(np.abs(a3same - P["A4"]).max()); assert eq < 1e-9, (ds, "A4 != A3 at the same alpha / C", eq)
        print(ds, "A4 = A3 at the same alpha / C (max |diff|", eq, "); A3 chosen", chs["A3"], "A4", chs["A4"], flush=True)
        for a in ("A0", "A2", "A3", "A4"):
            rows.append({"benchmark": ds, "position": "", "test": "Step 3 test", "metric": m, "kind": "arm", "arm": a, "arm_name": NAME[a], "value": VFm.score(m, yt, P[a]),
                         "alpha": chs.get(a, {}).get("alpha"), "C": chs.get(a, {}).get("C"), "leace_flags_used": 0 if a != "A0" else None, "bootstrap_unit": unit, "label": "reported",
                         "note": "LEACE inactive (no flags): A4 = A3 at the same alpha / C, checked" if a == "A4" else ""})
        for a, b, what in [c for c in CONTRASTS if c[0] in P and c[1] in P]:
            pa, pb, d = s3.boot_contrast(yt, cl, P[a], P[b], m)
            rows.append({"benchmark": ds, "position": "", "test": "Step 3 test", "metric": m, "kind": "contrast", "arm": f"{a} - {b}", "arm_name": what, "value": pa - pb, **_ci(d),
                         "bootstrap_unit": unit, "label": "reported",
                         "note": "A4 and A3 differ only by the alpha / C each selects (LEACE inactive)" if (a, b) == ("A4", "A3") else ""})
        print(pd.DataFrame(rows).round(4).tail(7).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(ROWS / "step3.csv", index=False)


# ---------------------------------------------------------------- A73 am. 8: A0 (PanDerm-L probe, their linear_eval.py unmodified) on the CBDebug E3 and HAM location data
A0D = Path("/workspace/data/final/a0loc"); CBD = Path("/workspace/data/p16_cbdebug")


def _cbd_pres():
    from wtss.synthetic import presence_vector
    pres = pd.read_pickle(CBD / "location/presence.pkl"); out = {}
    for k in range(1, 6):
        ii = {s_: list(pres[(k, s_)][0]) for s_ in ("train", "val", "test")}; y = {s_: np.asarray(pres[(k, s_)][1]).astype(int) for s_ in ii}
        pp = {s_: np.asarray(pres[(k, s_)][2]).astype(bool) for s_ in ii}
        pp["val"] = np.asarray(presence_vector(ii["val"], y["val"], 0, "train_corr")).astype(bool)        # as a3.loc_cbdebug (training-environment validation)
        out[k] = (ii, y, pp)
    return out


def a0_prep():
    """PNG files of the CBDebug location images (P16 224 clean images and disc renders, both positions) and one CSV per (split, position,
    test) in PanDerm's format: train / val = training environment (disc where present), test = reversed (disc where present) or clean."""
    from PIL import Image
    z = np.load(CBD / "images224.npz"); dz = np.load(CBD / "location/disc_images.npz")
    for name, ids, X in [("clean", z["ids"], z["X"])] + [(v, dz["ids"], dz[v]) for v in ("inside", "outside")]:
        o = A0D / "cbd" / name; o.mkdir(parents=True, exist_ok=True)
        for i, x in zip(ids, X):
            f = o / f"{i}.png"
            if not f.exists(): Image.fromarray(np.asarray(x, np.uint8)).save(f)
    have = {v: set(map(str, dz["ids"])) for v in ("inside", "outside")}
    for k, (ii, y, pp) in _cbd_pres().items():
        for v in ("inside", "outside"):
            for which in ("reversed", "clean"):
                rows = []
                for s_ in ("train", "val", "test"):
                    for i, lab, p in zip(ii[s_], y[s_], pp[s_]):
                        disc = p and not (s_ == "test" and which == "clean")
                        if disc: assert i in have[v], i
                        rows.append({"image": f"cbd/{v if disc else 'clean'}/{i}.png", "label": int(lab), "binary_label": int(lab), "split": s_})
                pd.DataFrame(rows).to_csv(A0D / f"cbd_{k}_{v}_{which}.csv", index=False)
    for v in ("inside", "outside"):
        for which in ("reversed", "clean"):
            t = pd.read_csv(Path("/workspace/data/final/hamloc") / f"{v}_{which}.csv")
            pd.DataFrame({"image": t.image_path.str.replace("data/final_hamloc/", "hamloc/", regex=False), "label": t.label, "binary_label": t.label, "split": t.split}).to_csv(A0D / f"ham_{v}_{which}.csv", index=False)
    (A0D / "hamloc").exists() or (A0D / "hamloc").symlink_to("/workspace/data/final/hamloc")
    print("A0_PREP_DONE", flush=True)


def a0_run():
    """PanDerm's linear_eval.py, unmodified (as the gates and E5): PanDerm_Large_LP, nb_classes 2; one run per CSV; test probabilities kept."""
    import common as C, subprocess, s3
    for cv in sorted(A0D.glob("*_*_*.csv")):
        if cv.stem.startswith("probe_"): continue
        out = A0D / f"probe_PanDerm_{cv.stem}.csv"
        if out.exists(): continue
        od = A0D / "runs" / cv.stem; od.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "2", "--percent_data", "1.0", "--num_workers", "4",
               "--csv_filename", "res.csv", "--output_dir", str(od), "--csv_path", str(cv), "--root_path", str(A0D) + "/",
               "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
        r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(od / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
        if r.returncode != 0: sys.exit("A0_RUN_FAILED " + cv.stem + " " + r.stderr[-1500:])
        t = pd.read_csv(cv); te = t[t.split == "test"]; Pp = s3.probs(pd.read_csv(od / f"{cv.stem}.csv"), list(te.image), 2)
        pd.DataFrame({"image": list(te.image), "p1": Pp[:, 1]}).to_csv(out, index=False); print("A0", cv.stem, flush=True)
    print("A0_RUN_DONE", flush=True)


def ham(am16=False):
    """HAM10000 (DermLIP split) location test (a3.loc_ham data), lesion-level FoldBoot; A0 from a0_run.
    am16 (A73 am. 16): no-disc lesion block rebuilt through the disc rows' path; only the arms using the lesion block (A1, A3, A4, A6) are
    refitted; A0 is read from its saved probe outputs; A2 / A5 are not rerun (their per-image probabilities were not saved, so the contrasts
    A3 - A2 and A4 - A5 are not formed here); per-image probabilities are saved."""
    if am16: a3.once("ablate_ham_am16")
    import boot
    from v13 import e7_meta
    H = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H / "table.csv"); nm = list(t.image); y = t.mal.to_numpy(); pres = t.pres.to_numpy().astype(bool)
    idx = {s_: np.flatnonzero((t.split == s_).to_numpy()) for s_ in ("train", "val", "test")}; te = idx["test"]
    Bc = a3.ham_clean_blocks(nm) if am16 else a3.PDB("ham", "ham", nm); cl = e7_meta("HAM").set_index("image").loc[nm].cluster.astype(str).to_numpy(); FB = boot.FoldBoot([(y[te], cl[te])])
    ref = pd.read_csv(RES / ("complete_rows/loc_ham_am16.csv" if am16 else "complete_rows/loc_ham.csv")); P, ch = {}, {}; arms = ("A1", "A3", "A4", "A6") if am16 else ARMS
    for v in ("inside", "outside"):
        dn = list(t.image[t.pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = a3.PDB(f"hamloc_{v}", f"a3_hamloc_{v}", dn)
        def bl(rows, disc=True):
            o = [b[rows].copy() for b in Bc]
            if disc:
                pr = pres[rows]; j = np.array([dpos[nm[r]] for r in rows[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = a3._stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        assert all(np.isfinite(b).all() for b in B), "a row without a disc lacks its am. 16 lesion block"
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
        stems = [Path(nm[r]).stem for r in te]
        for which in ("reversed", "clean"):
            q = pd.read_csv(A0D / f"probe_PanDerm_ham_{v}_{which}.csv"); q["stem"] = q.image.map(lambda s_: Path(s_).stem); q = q.set_index("stem").loc[stems].p1.to_numpy()
            P[("A0", v, which)] = [np.c_[1 - q, q]]
        for arm in arms:
            Pa, c = fit_arm(arm, B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]}); ch[(arm, v)] = c
            for which in ("reversed", "clean"): P[(arm, v, which)] = [Pa[which]]
            print("ham", v, arm, c, flush=True)
        for which in ("reversed", "clean"):
            r = ref[ref.benchmark.str.contains(f"disc {v} the lesion \\({which} test\\)")].vF_img_PD.iloc[0]; a4 = boot.point(y[te], P[("A4", v, which)][0])["auroc"]
            assert abs(a4 - r) < 1e-9, ("A4 != vF-img-PD", v, which, a4, r)
    rows, inter = _loc_rows("HAM10000 (DermLIP split) location test", "lesion", FB, P, ch, ["A0"] + list(arms))
    sx = ""
    if am16:
        sx = "_am16"; rows = [r for r in rows if not (r["kind"] == "arm" and r["arm"] == "A0")]   # A0 unchanged: its original row stands
        for r in rows + inter: r["label"] = "reported (Amendment 16 correction)"
        pd.concat([pd.DataFrame({"image": [Path(nm[r]).stem for r in te], "arm": a, "position": v, "test": w, "y": y[te], "p1": P[(a, v, w)][0][:, 1]})
                   for (a, v, w) in P if a != "A0"]).to_csv(RES / "ablation_ham_am16_scores.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(ROWS / f"ham{sx}.csv", index=False); pd.DataFrame(inter).to_csv(ROWS / f"ham{sx}_interaction.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(), "\n", pd.DataFrame(inter).round(4).to_string(), flush=True)


def cbd():
    """CBDebug trap sets location test (E3 / P16; a3.loc_cbdebug data), 5 splits; FoldBoot over the 5 test splits (image level: the trap sets
    have no lesion ids); A0 from a0_run (one PanDerm-L probe per split)."""
    import boot
    sys.path.insert(0, str(REP / "p16_cbdebug")); from data import ARTS, image_id
    sp = {k: pd.read_csv(CBD / f"split{k}_train.csv") for k in range(1, 6)}
    ids = list(np.load(CBD / "images224.npz")["ids"]); cpos = {n: i for i, n in enumerate(ids)}; Bc = a3.PDB("cbd224", "a3_cbd224", ids)
    did = list(np.load(CBD / "location/disc_images.npz")["ids"]); dpos = {n: i for i, n in enumerate(did)}; PR = _cbd_pres()
    FB = boot.FoldBoot([(PR[k][1]["test"], np.asarray(PR[k][0]["test"])) for k in range(1, 6)])
    ref = pd.read_csv(RES / "complete_rows/loc_cbdebug.csv"); P, ch = {}, {}
    for v in ("inside", "outside"):
        Bd = a3.PDB(f"cbdloc_{v}", f"a3_cbdloc_{v}", did)
        for k in range(1, 6):
            ii, y, pp = PR[k]
            def bl(s_, disc=True):
                return [np.stack([(Bd[t][dpos[i]] if (disc and p) else Bc[t][cpos[i]]) for i, p in zip(ii[s_], pp[s_])]) for t in range(len(Bc))]
            tr = sp[k].assign(iid=[image_id(n) for n in sp[k]["image"]]).set_index("iid").loc[ii["train"]]
            B, ix = a3._stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", bl("test", False))])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + len(ARTS)), int)
            A[ix["train"]] = np.c_[pp["train"].astype(int), (tr[ARTS].to_numpy() > 0.5).astype(int)]
            for which in ("reversed", "clean"):
                q = pd.read_csv(A0D / f"probe_PanDerm_cbd_{k}_{v}_{which}.csv"); q["iid"] = q.image.map(lambda s_: Path(s_).stem)
                assert len(q) == len(ii["test"]); q = q.set_index("iid").loc[ii["test"]].p1.to_numpy(); P.setdefault(("A0", v, which), []).append(np.c_[1 - q, q])
            for arm in ARMS:
                Pa, c = fit_arm(arm, B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]}); ch.setdefault((arm, v), []).append(c)
                for which in ("reversed", "clean"): P.setdefault((arm, v, which), []).append(Pa[which])
            print("cbd", v, k, flush=True)
        for which in ("reversed", "clean"):
            r = ref[ref.benchmark.str.contains(f"disc {v} the lesion \\({which} test\\)")].vF_img_PD.iloc[0]
            a4 = float(np.mean([boot.point(PR[k][1]["test"], p)["auroc"] for k, p in zip(range(1, 6), P[("A4", v, which)])]))
            assert abs(a4 - r) < 1e-6, ("A4 != vF-img-PD", v, which, a4, r)
    chj = {key: {"alpha": ";".join(str(c["alpha"]) for c in L), "C": ";".join(str(c["C"]) for c in L), "leace_flags_used": ";".join(str(c["leace_flags_used"]) for c in L)} for key, L in ch.items()}
    rows, inter = _loc_rows("CBDebug trap sets location test (E3 / P16)", "image, within split", FB, P, chj, ["A0"] + list(ARMS))
    pd.DataFrame(rows).to_csv(ROWS / "cbd.csv", index=False); pd.DataFrame(inter).to_csv(ROWS / "cbd_interaction.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(), "\n", pd.DataFrame(inter).round(4).to_string(), flush=True)


def bcn():
    """BCN20000 E2 location test (a3.loc_bcn data), 5 lesion-disjoint re-splits, lesion-level FoldBoot; A0 = R0 (PanDerm-L probe refitted,
    E2 run, training-environment validation)."""
    import common as C, boot
    from wtss.synthetic import presence_vector
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fn = list(tab.image[tab.feasible]); fpos = {n: j for j, n in enumerate(fn)}
    Bc = a3.PDB("bcn", "bcn", list(names)); E2 = pd.read_csv(ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[(E2.arm == "R0") & (E2.validation == "train_env")]
    ref = pd.read_csv(RES / "complete_rows/loc_bcn.csv"); P, ch, folds = {}, {}, None
    for v in ("inside", "outside"):
        Bd = a3.PDB(f"bcnloc_{v}", f"bcnloc_{v}", fn); fl = []
        for k in range(5):
            sp = f"rs{k}"; idx = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}; y = {s_: Yb[i] for s_, i in idx.items()}
            pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                    "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
            def bl(s_):
                rows = idx[s_]; out_ = [b[rows].copy() for b in Bc]; pr = pres[s_]; j = np.array([fpos[n] for n in names[rows][pr]], int)
                for t, b in enumerate(out_): b[pr] = Bd[t][j]
                return out_
            B, ix = a3._stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", [b[idx["test"]] for b in Bc])])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + Aall.shape[1]), int)
            A[ix["train"]] = np.c_[pres["train"].astype(int), Aall[idx["train"]]]
            e = E2[(E2.split == sp) & (E2.position == v)].set_index("image").loc[names[idx["test"]]]; assert (e.label.to_numpy() == y["test"]).all()
            for which, col in (("reversed", "p_reversed"), ("clean", "p_clean")): P.setdefault(("A0", v, which), []).append(np.c_[1 - e[col], e[col]])
            for arm in ARMS:
                Pa, c = fit_arm(arm, B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]}); ch.setdefault((arm, v), []).append(c)
                for which in ("reversed", "clean"): P.setdefault((arm, v, which), []).append(Pa[which])
            fl.append((y["test"], les[idx["test"]])); print("bcn", v, sp, flush=True)
        if folds is None: folds = fl
        assert all((a[0] == b[0]).all() and (a[1] == b[1]).all() for a, b in zip(folds, fl))      # same test images in both positions
    FB = boot.FoldBoot(folds)
    for v in ("inside", "outside"):
        for which in ("reversed", "clean"):
            r = ref[ref.benchmark.str.contains(f"disc {v} the lesion \\({which} test\\)")].vF_img_PD.iloc[0]
            a4 = float(np.mean([boot.point(f[0], p)["auroc"] for f, p in zip(folds, P[("A4", v, which)])])); assert abs(a4 - r) < 1e-9, ("A4 != vF-img-PD", v, which, a4, r)
    chj = {key: {"alpha": ";".join(str(c["alpha"]) for c in L), "C": ";".join(str(c["C"]) for c in L), "leace_flags_used": ";".join(str(c["leace_flags_used"]) for c in L)} for key, L in ch.items()}
    rows, inter = _loc_rows("BCN20000 location test (E2)", "lesion (per fold)", FB, P, chj, ["A0"] + list(ARMS))
    pd.DataFrame(rows).to_csv(ROWS / "bcn.csv", index=False); pd.DataFrame(inter).to_csv(ROWS / "bcn_interaction.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(), "\n", pd.DataFrame(inter).round(4).to_string(), flush=True)


def table():
    R = pd.concat([pd.read_csv(f) for f in sorted(ROWS.glob("*.csv")) if not f.stem.endswith("_interaction") and "_am12" not in f.stem and "_am16" not in f.stem], ignore_index=True)
    I = [pd.read_csv(f) for f in sorted(ROWS.glob("*_interaction.csv")) if "_am12" not in f.stem and "_am16" not in f.stem]   # 2026-12-18: historical aggregate only (corrected tables: canon.py)
    R.to_csv(RES / "ablation.csv", index=False)
    if I: pd.concat(I, ignore_index=True).to_csv(RES / "ablation_interaction.csv", index=False)
    print(len(R), "rows", flush=True)


def ham_am16(): ham(am16=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()

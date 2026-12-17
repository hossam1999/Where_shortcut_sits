"""A73 amendment 7: component ablation of vF-img-PD (all rows "reported", no verdicts).  Cached PanDerm-L features only.
Arms (same BlockProbe head, grid and tie rule; alpha / C by the same rule on the same validation data as vF-img-PD):
  A0 PanDerm-L probe (their code; existing predictions)   A1 lesion-masked view only, no erasure   A2 W (15/18/21/G), no erasure
  A3 W + L (masked + ring), no erasure   A4 = vF-img-PD (W + L + within-class LEACE)   A5 W + LEACE   A6 L + LEACE
Head weights: 1 for each W block, alpha for the lesion block (as vF).  LEACE = vf.leace_map over the arm's concatenated blocks, eligible
flags only (vf.eligible), exactly as vF.  A4 is checked to reproduce the a3 / Step 3 vF-img-PD value.
    python ablate.py pad | step3 | bcn | table"""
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


def table():
    R = pd.concat([pd.read_csv(f) for f in sorted(ROWS.glob("*.csv")) if not f.stem.endswith("_interaction")], ignore_index=True)
    I = [pd.read_csv(f) for f in sorted(ROWS.glob("*_interaction.csv"))]
    R.to_csv(RES / "ablation.csv", index=False)
    if I: pd.concat(I, ignore_index=True).to_csv(RES / "ablation_interaction.csv", index=False)
    print(len(R), "rows", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()

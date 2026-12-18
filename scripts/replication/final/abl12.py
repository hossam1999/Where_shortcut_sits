"""A73 amendment 12 (all rows "reported"): on the PAD-UFES-20 E5 and BCN20000 E2 location tests, cached PanDerm-L features only.
  1 diff of interactions: [(A1 - A0) out - (A1 - A0) in] - [(A4 - A0) out - (A4 - A0) in], reversed AUROC, one paired FoldBoot over
    both positions and both arms (the A1 / A4 predictions are the amendment 7 fits, re-derived deterministically and checked equal to
    the saved ablation values; A0 = saved predictions).
  2 matched settings: A3 at A4's alpha / C, A4 at A3's, A5 at A2's (per position, per fold on BCN); A4 - A3 under each matched setting
    and A5 - A2 at A2's setting, beside the separately tuned contrasts.
  3 label dependence of vF-img-PD (flags = disc; + the ISIC flags on BCN): noisy flags (each training flag flipped with probability
    0.1 / 0.2 / 0.3; seeds 0-2) and predicted flags (logistic regression on the PanDerm-L whole-image block W = [15, 18, 21, G]
    concatenated, standardised, sklearn defaults, trained on a random 10 % of training images with their true flags, seeds 0-2,
    threshold 0.5 on all training images; accuracy on the other 90 %).  alpha / C by the same validation rule each time.
    python abl12.py pad | bcn"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, vfpd, a3, ablate as AB
RES = ROOT / "results/final"; ROWS = RES / "ablation_rows"
PS = (0.1, 0.2, 0.3)


def fit_fixed(arm, B, y, ix, A, a, c, extra):
    m = AB.Arm(arm, a, c).fit([b[ix["train"]] for b in B], y[ix["train"]], None if A is None else np.asarray(A)[ix["train"]])
    return {k: m.predict_proba([b[r] for b in B]) for k, r in extra.items()}


def pad_units():
    """yield (position, [one fold: (B, yy, ix, A, y_test, clusters_test, {which: A0 probs})])"""
    Lc = Path("/workspace/data/final/loc"); d = pd.read_csv(Lc / "table_e5.csv"); nm = d.img_id.to_numpy(); st = np.array([Path(n).stem + ".png" for n in nm])
    pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int); idx = {s_: np.flatnonzero((d.split == s_).to_numpy()) for s_ in ("train", "val", "test")}; te = idx["test"]
    Bc = vfpd.whole("padloc_clean", list(st)) + [vfpd.lesion("pad", list(nm))]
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
        a0 = {}
        for which in ("reversed", "clean"):
            q = pd.read_csv(Lc / f"probe_PanDerm_{v}_{which}.csv").set_index("image").loc[st[te]].p1.to_numpy(); a0[which] = np.c_[1 - q, q]
        yield v, [(B, yy, ix, A, y[te], d.patient_id.to_numpy()[te], a0)]


def bcn_units():
    import common as C
    from wtss.synthetic import presence_vector
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fn = list(tab.image[tab.feasible]); fpos = {n: j for j, n in enumerate(fn)}
    Bc = a3.PDB("bcn", "bcn", list(names)); E2 = pd.read_csv(ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[(E2.arm == "R0") & (E2.validation == "train_env")]
    for v in ("inside", "outside"):
        Bd = a3.PDB(f"bcnloc_{v}", f"bcnloc_{v}", fn); units = []
        for k in range(5):
            sp = f"rs{k}"; idx = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}; y = {s_: Yb[i] for s_, i in idx.items()}
            pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                    "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
            def bl(s_):
                rows = idx[s_]; o = [b[rows].copy() for b in Bc]; pr = pres[s_]; j = np.array([fpos[n] for n in names[rows][pr]], int)
                for t, b in enumerate(o): b[pr] = Bd[t][j]
                return o
            B, ix = a3._stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", [b[idx["test"]] for b in Bc])])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + Aall.shape[1]), int)
            A[ix["train"]] = np.c_[pres["train"].astype(int), Aall[idx["train"]]]
            e = E2[(E2.split == sp) & (E2.position == v)].set_index("image").loc[names[idx["test"]]]
            units.append((B, yy, ix, A, y["test"], les[idx["test"]], {w: np.c_[1 - e[c], e[c]] for w, c in (("reversed", "p_reversed"), ("clean", "p_clean"))}))
        yield v, units


def _ch(R, arm, pos, k):
    r = R[(R.kind == "arm") & (R.arm == arm) & (R.position == pos) & (R.test == "reversed")].iloc[0]
    a = str(r.alpha).split(";"); c = str(r.C).split(";"); return float(a[k] if len(a) > 1 else a[0]), float(c[k] if len(c) > 1 else c[0])


def run(name):
    import boot
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    bench, unit, units, ab = {"pad": ("PAD-UFES-20 location test (E5)", "patient", pad_units, "pad"), "bcn": ("BCN20000 location test (E2)", "lesion (per fold)", bcn_units, "bcn")}[name]
    R = pd.read_csv(ROWS / f"{ab}.csv"); P = {}; folds = None; lab = []
    for v, U in units():
        fl = [(u[4], u[5]) for u in U]; folds = folds or fl
        for k, (B, yy, ix, A, yt, cl, a0) in enumerate(U):
            ex = {"reversed": ix["test"], "clean": ix["clean"]}; add = lambda key, p: [P.setdefault((key, v, w), []).append(p[w]) for w in ("reversed", "clean")]
            add("A0", a0)
            ch = {a: _ch(R, a, v, k) for a in ("A1", "A2", "A3", "A4", "A5")}
            for a in ("A1", "A2", "A3", "A4", "A5"): add(a, fit_fixed(a, B, yy, ix, A, *ch[a], ex))          # = the amendment 7 fits (checked below)
            add("A3@A4", fit_fixed("A3", B, yy, ix, A, *ch["A4"], ex)); add("A4@A3", fit_fixed("A4", B, yy, ix, A, *ch["A3"], ex)); add("A5@A2", fit_fixed("A5", B, yy, ix, A, *ch["A2"], ex))
            tr = ix["train"]; ntr = len(tr); At = np.asarray(A)[tr]
            for p_ in PS:
                for seed in range(3):
                    rng = np.random.default_rng([seed, int(round(p_ * 100)), k]); An = A.copy(); flip = rng.random(At.shape) < p_; An[tr] = np.where(flip, 1 - At, At)
                    Pn, c = AB.fit_arm("A4", B, yy, ix, "auroc", A=An, extra=ex); add(f"noisy{p_}|{seed}", Pn)
                    lab.append({"setting": f"noisy flags p={p_}", "position": v, "fold": k, "seed": seed, "alpha": c["alpha"], "C": c["C"], "flags_used": c["leace_flags_used"],
                                "flags_flipped_share": float(flip.mean())})
            Xw = np.concatenate([b[tr] for b in B[:4]], 1)
            for seed in range(3):
                rng = np.random.default_rng([seed, k]); sub = np.zeros(ntr, bool); sub[rng.permutation(ntr)[:int(np.ceil(0.10 * ntr))]] = True; Ap = A.copy(); accs = []
                for j in range(At.shape[1]):
                    t = At[sub, j]
                    if len(np.unique(t)) < 2: pred = np.full(ntr, int(t[0])); note = "single class in the 10 % sample: constant prediction"
                    else:
                        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xw[sub], t); pred = (clf.predict_proba(Xw)[:, 1] >= 0.5).astype(int); note = ""
                    Ap[tr, j] = pred; accs.append({"flag": j, "acc_heldout": float((pred[~sub] == At[~sub, j]).mean()), "prevalence_heldout": float(At[~sub, j].mean()), "note": note})
                Pp, c = AB.fit_arm("A4", B, yy, ix, "auroc", A=Ap, extra=ex); add(f"pred|{seed}", Pp)
                for a_ in accs: lab.append({"setting": "predicted flags (10 % labelled)", "position": v, "fold": k, "seed": seed, "alpha": c["alpha"], "C": c["C"], "flags_used": c["leace_flags_used"], **a_})
            print(name, v, k, flush=True)
    FB = boot.FoldBoot(folds); pt = {key: float(np.mean([boot.point(f[0], p)["auroc"] for f, p in zip(folds, val)])) for key, val in P.items()}
    for a in ("A1", "A2", "A3", "A4", "A5"):                                                                    # check: the amendment 7 values
        for v in ("inside", "outside"):
            for w in ("reversed", "clean"):
                r = R[(R.kind == "arm") & (R.arm == a) & (R.position == v) & (R.test == w)].value.iloc[0]; print("am7 check", a, v, w, pt[(a, v, w)], r, pt[(a, v, w)] - r, flush=True)
                assert abs(pt[(a, v, w)] - r) < 1e-4, (a, v, w, pt[(a, v, w)], r)          # 2026-12-18: was 1e-9; a 1.6e-6 GPU rounding difference (BCN A3) failed it
    D = {key: FB.dist(val)["auroc"] for key, val in P.items() if not key[0].startswith(("noisy", "pred"))}
    rows = []
    def row(q, val, d, **kw): rows.append({"benchmark": bench, "quantity": q, "value": val, **AB._ci(d), "bootstrap_unit": unit, "label": "reported", **kw})
    i1 = lambda a, f: f((a, "outside", "reversed")) - f(("A0", "outside", "reversed")) - (f((a, "inside", "reversed")) - f(("A0", "inside", "reversed")))
    row("difference of interactions: [(A1 - A0) out - (A1 - A0) in] - [(A4 - A0) out - (A4 - A0) in], reversed AUROC", i1("A1", pt.get) - i1("A4", pt.get), i1("A1", D.get) - i1("A4", D.get), item=1)
    for v in ("inside", "outside"):
        for w in ("reversed", "clean"):
            g = lambda a: (pt[(a, v, w)], D[(a, v, w)])
            for q, (x, y_) in (("A4 - A3, separately tuned", ("A4", "A3")), ("A4 - A3, both at A4's alpha / C", ("A4", "A3@A4")), ("A4 - A3, both at A3's alpha / C", ("A4@A3", "A3")),
                               ("A5 - A2, separately tuned", ("A5", "A2")), ("A5 - A2, both at A2's alpha / C", ("A5@A2", "A2"))):
                row(q, g(x)[0] - g(y_)[0], g(x)[1] - g(y_)[1], item=2, position=v, test=w)
    L = []
    for key in [k for k in P if k[0].startswith(("noisy", "pred")) and k[1] == "inside" and k[2] == "reversed"]:
        s, seed = key[0].split("|")
        for v in ("inside", "outside"):
            for w in ("reversed", "clean"):
                val = pt[(key[0], v, w)]; L.append({"benchmark": bench, "setting": s.replace("noisy", "noisy flags p=").replace("pred", "predicted flags (10 % labelled)"), "seed": int(seed),
                                                    "position": v, "test": w, "auroc": val, "auroc_true_flags": pt[("A4", v, w)], "change_vs_true_flags": val - pt[("A4", v, w)], "label": "reported"})
    L = pd.DataFrame(L); S = L.groupby(["benchmark", "setting", "position", "test"])[["auroc", "change_vs_true_flags"]].agg(["mean", "std"]).reset_index()
    S.columns = ["_".join(c).strip("_") for c in S.columns]; S["label"] = "reported"
    pd.DataFrame(rows).to_csv(ROWS / f"{ab}_am12.csv", index=False); L.to_csv(ROWS / f"{ab}_am12_labels_runs.csv", index=False); S.to_csv(ROWS / f"{ab}_am12_labels.csv", index=False)
    pd.DataFrame(lab).to_csv(ROWS / f"{ab}_am12_labels_fits.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(), "\n", S.round(4).to_string(), flush=True); print("AM12_DONE", name, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

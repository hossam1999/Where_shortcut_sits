"""A73 amendment 9: efficiency study of vF-img-PD (reported).  Variants (PanDerm-L only; same head, grid, tie rule, validation rule, flags):
  Full (= A4): W 8 views + L 8 views + LEACE | P1: W 1 + L 1 + LEACE | P2: W 2 + L 2 + LEACE | P3 (= A5): W 8 + LEACE | P4: W 1 + LEACE |
  P5: W 2 + LEACE.  1 view = identity; 2 views = mean of identity and horizontal flip (effeat.py); 8 views = the stored features.
Evaluated on the four Step 3 datasets (headline metric; vs the PanDerm-L probe and vs Full; paired cluster bootstrap as amendment 7)
and the PAD E5 / BCN20000 E2 location tests (reversed AUROC inside / outside, clean AUROC; FoldBoot as amendment 7).  Cost from
effeat.py cost + head time measured here.  Recommended light variant: the lowest-cost variant within 0.01 of Full on every Step 3
dataset's headline metric and within 0.02 of Full on inside-lesion reversed AUROC on both PAD and BCN20000; else none.
    python effic.py step3 | pad | bcn | perf | table"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, vfpd, a3, ablate as AB
RES = ROOT / "results/final"; ROWS = RES / "efficiency_rows"; ROWS.mkdir(exist_ok=True); EFF = Path("/workspace/data/final/eff")
VARIANTS = {"Full": ("A4", 8), "P1": ("A4", 1), "P2": ("A4", 2), "P3": ("A5", 8), "P4": ("A5", 1), "P5": ("A5", 2)}
PASSES = {"Full": 24, "P1": 3, "P2": 6, "P3": 8, "P4": 1, "P5": 2}


def whole(set_, keys, nv):
    if nv == 8: return vfpd.whole(set_, keys)
    z = np.load(EFF / f"W_{set_}.npz"); pos = {str(k): i for i, k in enumerate(z["keys"])}; F = z["F"][[pos[str(k)] for k in keys]].astype(np.float64)
    F = F[:, 0] if nv == 1 else F.mean(1); return [F[:, j] for j in range(4)]


def lesion(tag, keys, nv):
    if nv == 8: return vfpd.lesion(tag, keys)
    z = np.load(EFF / f"L_{tag}.npz"); pos = {str(k): i for i, k in enumerate(z["keys"])}; F = z["F"][[pos[str(k)] for k in keys]].astype(np.float64)
    F = F[:, :, 0] if nv == 1 else F.mean(2); return np.concatenate([F[:, 0], F[:, 1]], 1)


def blocks(set_, tag, keys, nv): return whole(set_, keys, nv) + [lesion(tag, keys, nv)]


def _head_ms(arm, B, y, ix, a, c, A=None):
    tr = ix["train"]; m = AB.Arm(arm, a, c).fit([b[tr] for b in B], y[tr], None if A is None else np.asarray(A)[tr]); te = ix["test"]
    t = time.perf_counter(); m.predict_proba([b[te] for b in B]); return (time.perf_counter() - t) / len(te) * 1000


def step3():
    import s3
    S = pd.read_csv(RES / "step3_pd_scores.csv.gz"); rows, head = [], {}
    for ds in vfpd.DS:
        t, y, idx, _ = vfpd.data(ds); keys = list(t.image); te = idx["test"]; yt = y[te]; cl = t.cluster.to_numpy()[te]; K = s3.NCLS[ds]; m = s3.metric(ds)
        unit = {"HIBA": "patient", "MSKCC": "patient", "PATCH16": "slide", "Dermnet": "image"}[ds]
        P = {"probe (A0)": pd.read_csv(f"/workspace/data/final/step3/runs/{ds}_panderm_test.csv").set_index("image").loc[t.image.to_numpy()[te]][[f"p{c}" for c in range(K)]].to_numpy()}
        ch = {}
        for v, (arm, nv) in VARIANTS.items():
            B = blocks(f"s3_{ds}", f"s3_{ds}", keys, nv); Pa, c = AB.fit_arm(arm, B, y, idx, m, extra={"test": te}); P[v] = Pa["test"]; ch[v] = c
            if v == "Full":
                sv = S[(S.dataset == ds) & (S.arm == "vF-img-PD")].set_index("image").loc[t.image.to_numpy()[te]][[f"p{k}" for k in range(K)]].to_numpy()
                assert np.abs(sv - P[v]).max() < 1e-6, (ds, "Full != Step 3 vF-img-PD")
            if ds == "MSKCC": head[v] = _head_ms(arm, B, y, idx, c["alpha"], c["C"])
            print(ds, v, c, round(VFm.score(m, yt, P[v]), 4), flush=True)
        for v in ["probe (A0)"] + list(VARIANTS):
            rows.append({"benchmark": ds, "position": "", "test": "Step 3 test", "metric": m, "kind": "variant", "variant": v, "value": VFm.score(m, yt, P[v]),
                         "alpha": ch.get(v, {}).get("alpha"), "C": ch.get(v, {}).get("C"), "bootstrap_unit": unit, "label": "reported"})
        for v in VARIANTS:
            for ref in ("probe (A0)", "Full"):
                if v == ref: continue
                pa, pb, d = s3.boot_contrast(yt, cl, P[v], P[ref], m)
                rows.append({"benchmark": ds, "position": "", "test": "Step 3 test", "metric": m, "kind": "contrast", "variant": f"{v} - {ref}", "value": pa - pb, **AB._ci(d),
                             "bootstrap_unit": unit, "label": "reported"})
    pd.DataFrame(rows).to_csv(ROWS / "step3.csv", index=False); json.dump(head, open(ROWS / "head_ms_mskcc.json", "w"), indent=1)
    print(pd.DataFrame(rows).round(4).to_string(), flush=True)


def _loc(bench, unit, FB, P, ch):
    import boot
    pt = {k: float(np.mean([boot.point(y, p)["auroc"] for y, p in zip(FB.y, v)])) for k, v in P.items()}; D = {k: FB.dist(v)["auroc"] for k, v in P.items()}; rows = []
    for pos in ("inside", "outside"):
        for which in ("reversed", "clean"):
            for v in ["probe (A0)"] + list(VARIANTS):
                rows.append({"benchmark": bench, "position": pos, "test": which, "metric": "auroc", "kind": "variant", "variant": v, "value": pt[(v, pos, which)],
                             "alpha": ch.get((v, pos), {}).get("alpha"), "C": ch.get((v, pos), {}).get("C"), "bootstrap_unit": unit, "label": "reported"})
            for v in VARIANTS:
                for ref in ("probe (A0)", "Full"):
                    if v == ref: continue
                    rows.append({"benchmark": bench, "position": pos, "test": which, "metric": "auroc", "kind": "contrast", "variant": f"{v} - {ref}",
                                 "value": pt[(v, pos, which)] - pt[(ref, pos, which)], **AB._ci(D[(v, pos, which)] - D[(ref, pos, which)]), "bootstrap_unit": unit, "label": "reported"})
    return rows


def pad():
    import boot
    Lc = Path("/workspace/data/final/loc"); d = pd.read_csv(Lc / "table_e5.csv"); nm = d.img_id.to_numpy(); st = np.array([Path(n).stem + ".png" for n in nm])
    pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int); idx = {s_: np.flatnonzero((d.split == s_).to_numpy()) for s_ in ("train", "val", "test")}; te = idx["test"]
    FB = boot.FoldBoot([(y[te], d.patient_id.to_numpy()[te])]); ref = pd.read_csv(RES / "complete_rows/loc_pad.csv"); P, ch = {}, {}
    for pos in ("inside", "outside"):
        for which in ("reversed", "clean"):
            q = pd.read_csv(Lc / f"probe_PanDerm_{pos}_{which}.csv").set_index("image").loc[st[te]].p1.to_numpy(); P[("probe (A0)", pos, which)] = [np.c_[1 - q, q]]
        dn = list(nm[pres]); dpos = {n: j for j, n in enumerate(dn)}
        for v, (arm, nv) in VARIANTS.items():
            Bc = whole("padloc_clean", list(st), nv) + [lesion("pad", list(nm), nv)]; Bd = whole(f"padloc_{pos}", [Path(n).stem + ".png" for n in dn], nv) + [lesion(f"padloc_{pos}", dn, nv)]
            def bl(rows, disc=True):
                o = [b[rows].copy() for b in Bc]
                if disc:
                    pr = pres[rows]; j = np.array([dpos[nm[r]] for r in rows[pr]], int)
                    for k, b in enumerate(o): b[pr] = Bd[k][j]
                return o
            B, ix = a3._stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
            yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
            Pa, c = AB.fit_arm(arm, B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]}); ch[(v, pos)] = c
            for which in ("reversed", "clean"): P[(v, pos, which)] = [Pa[which]]
            print("pad", pos, v, c, flush=True)
        for which in ("reversed", "clean"):
            r = ref[ref.benchmark.str.contains(f"disc {pos} the lesion \\({which} test\\)")].vF_img_PD.iloc[0]; f = boot.point(y[te], P[("Full", pos, which)][0])["auroc"]
            print("Full check", pos, which, f, r, f - r, flush=True); assert abs(f - r) < 1e-4, ("Full != vF-img-PD", pos, which, f, r)
    rows = _loc("PAD-UFES-20 location test (E5)", "patient", FB, P, ch); pd.DataFrame(rows).to_csv(ROWS / "pad.csv", index=False); print(pd.DataFrame(rows).round(4).to_string(), flush=True)


def bcn():
    import common as C, boot
    from wtss.synthetic import presence_vector
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fn = list(tab.image[tab.feasible]); fpos = {n: j for j, n in enumerate(fn)}
    E2 = pd.read_csv(ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[(E2.arm == "R0") & (E2.validation == "train_env")]
    ref = pd.read_csv(RES / "complete_rows/loc_bcn.csv"); P, ch, folds = {}, {}, []
    for k in range(5):
        sp = f"rs{k}"; idx = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}; folds.append((Yb[idx["test"]], les[idx["test"]]))
    for pos in ("inside", "outside"):
        for k in range(5):
            sp = f"rs{k}"; idx = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}
            e = E2[(E2.split == sp) & (E2.position == pos)].set_index("image").loc[names[idx["test"]]]
            for which, col in (("reversed", "p_reversed"), ("clean", "p_clean")): P.setdefault(("probe (A0)", pos, which), []).append(np.c_[1 - e[col], e[col]])
        for v, (arm, nv) in VARIANTS.items():
            Bc = blocks("bcn", "bcn", list(names), nv); Bd = blocks(f"bcnloc_{pos}", f"bcnloc_{pos}", fn, nv)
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
                Pa, c = AB.fit_arm(arm, B, yy, ix, "auroc", A=A, extra={"reversed": ix["test"], "clean": ix["clean"]}); ch.setdefault((v, pos), []).append(c)
                for which in ("reversed", "clean"): P.setdefault((v, pos, which), []).append(Pa[which])
            print("bcn", pos, v, flush=True)
        for which in ("reversed", "clean"):
            r = ref[ref.benchmark.str.contains(f"disc {pos} the lesion \\({which} test\\)")].vF_img_PD.iloc[0]
            f = float(np.mean([boot.point(fl[0], p)["auroc"] for fl, p in zip(folds, P[("Full", pos, which)])])); print("Full check", pos, which, f, r, f - r, flush=True); assert abs(f - r) < 1e-4, ("Full != vF-img-PD", pos, which, f, r)
    chj = {key: {"alpha": ";".join(str(c["alpha"]) for c in L), "C": ";".join(str(c["C"]) for c in L)} for key, L in ch.items()}
    rows = _loc("BCN20000 location test (E2)", "lesion (per fold)", boot.FoldBoot(folds), P, chj); pd.DataFrame(rows).to_csv(ROWS / "bcn.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(), flush=True)


def perf():
    """Performance rows only (efficiency.csv), before the cost timing exists (scheduling change 2026-12-17)."""
    R = pd.concat([pd.read_csv(f) for f in sorted(ROWS.glob("*.csv"))], ignore_index=True); R["label"] = "reported"; R.to_csv(RES / "efficiency.csv", index=False)
    print(R[R.kind == "variant"].pivot_table(index="variant", columns=["benchmark", "position", "test"], values="value").round(4).T.to_string(), flush=True)


def table():
    R = pd.concat([pd.read_csv(f) for f in sorted(ROWS.glob("*.csv"))], ignore_index=True)
    R["position"] = R.position.fillna("")                                   # engineering fix 2026-12-18: Step 3 rows' empty position is read back as NaN
    cost = json.load(open(RES / "efficiency_cost.json")); head = json.load(open(ROWS / "head_ms_mskcc.json")) if (ROWS / "head_ms_mskcc.json").exists() else {}
    C_ = []
    for v in list(VARIANTS) + ["probe (A0)"]:
        c = cost["variants"][v]; tot = c["gpu_ms_per_image"] + c["cpu_view_prep_ms_per_image"] + head.get(v, 0.0)
        C_.append({"variant": v, "panderm_passes": c["panderm_passes"], "segmenter": c["segmenter"], "gpu_ms_per_image": c["gpu_ms_per_image"],
                   "cpu_view_prep_ms_per_image": c["cpu_view_prep_ms_per_image"], "head_ms_per_image": head.get(v, np.nan), "total_ms_per_image": tot, "peak_gpu_gb": c["peak_gpu_gb"]})
    C_ = pd.DataFrame(C_); V = R[R.kind == "variant"]; full = V[V.variant == "Full"].set_index(["benchmark", "position", "test"]).value
    ok = {}
    for v in [x for x in VARIANTS if x != "Full"]:
        s = V[V.variant == v].set_index(["benchmark", "position", "test"]).value; d = (s - full).dropna()
        a = all(abs(d.loc[(ds, "", "Step 3 test")]) <= 0.01 for ds in vfpd.DS)          # "within 0.01 of Full"
        b = all(abs(d.loc[(bn, "inside", "reversed")]) <= 0.02 for bn in ("PAD-UFES-20 location test (E5)", "BCN20000 location test (E2)"))
        ok[v] = (a, b)
    C_["within_0.01_step3"] = C_.variant.map(lambda v: ok.get(v, (None, None))[0]); C_["within_0.02_inside_reversed"] = C_.variant.map(lambda v: ok.get(v, (None, None))[1])
    q = C_[C_["within_0.01_step3"].eq(True) & C_["within_0.02_inside_reversed"].eq(True)].sort_values("total_ms_per_image")
    rec = q.variant.iloc[0] if len(q) else None
    R["label"] = "reported"; R.to_csv(RES / "efficiency.csv", index=False); C_.to_csv(RES / "efficiency_cost.csv", index=False)
    json.dump({"recommended_light_variant": rec, "rule": "lowest total ms / image among variants within 0.01 of Full on every Step 3 headline metric and within 0.02 of Full on inside-lesion reversed AUROC on PAD E5 and BCN20000 E2"},
              open(RES / "efficiency_recommendation.json", "w"), indent=1)
    print(C_.round(3).to_string(), "\nrecommended:", rec, flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()

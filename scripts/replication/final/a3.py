"""A73 Amendment 3, rerun for vF-img-PD under Amendment 5 (PanDerm-L only; vfpd.py), scored ONCE on every benchmark of tables A and B, vs the published
number and the paper's method rerun with its own code (saved predictions reused where the split is identical).  alpha / C chosen per
benchmark on its own training / validation data by the frozen rule (grid alpha {0.5, 1}, C {0.3, 1, 3, 10, 30}; ties -> smaller
alpha, then smaller C; the benchmark's metric).  Labels from results/final/complete_untouched.md.  Each benchmark has a one-time
marker results/final/scored/a3_<bench>.started.  Rows -> results/final/complete_rows/<bench>.csv; complete_table.csv collects them.
    python a3.py <bench> | python a3.py panderm_pad_run | python a3.py table"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
import vf as VFm, s3, vfpd
RES = ROOT / "results/final"; ROWS = RES / "complete_rows"; ROWS.mkdir(parents=True, exist_ok=True); MARK = RES / "scored"
A3 = Path("/workspace/data/final/a3"); USE = (15, 18, 21, "G"); LAYERS = (6, 9, 12, 15, 18, 21, "G")
PDB = vfpd.blocks          # (pdfeat set, lesion tag, keys) -> [L15, L18, L21, G, lesion PanDerm-L masked + ring]


def once(tag):
    m = MARK / f"a3_{tag}.started"
    if m.exists(): sys.exit(f"{tag} already scored once ({m})")
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + "\n")


def fit_vfimg(B, y, idx, metric, fixed=None, A=None, extra=None):
    """B = [15, 18, 21, G, L] over all rows; idx = {train, val, test}; A = the benchmark's artifact flags over all rows (None if it
    ships none); LEACE uses the eligible ones (frozen rule).  Returns (P_test, choice)."""
    tr, va, te = idx["train"], idx["val"], idx["test"]; At = None if A is None else np.asarray(A)[tr]
    if fixed is None:
        a, c, sc = VFm.grid(lambda a, c: VFm.score(metric, y[va], VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr], At).predict_proba([b[va] for b in B])))
        ch = {"alpha": a, "C": c, "rule": f"val {metric}", "val_scores": sc}
    else:
        a, c = fixed["alpha"], fixed["C"]; ch = {"alpha": a, "C": c, "rule": "frozen (results/final/frozen.json)"}
    m = VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr], At); ch["leace_flags_used"] = len(m.used or [])
    if extra is not None: return {k: m.predict_proba([b[r] for b in B]) for k, r in extra.items()}, ch
    return m.predict_proba([b[te] for b in B]), ch


def rows_for(bench, paper, split, metric, label, y, cl, P, comps, published, choice, unit):
    out = []
    for name, Pc in comps.items():
        pa, pb, d = s3.boot_contrast(y, cl, P, Pc, metric)
        out.append({"benchmark": bench, "paper": paper, "split": split, "metric": metric, "label": label, "n_test": len(y), "bootstrap_unit": unit,
                    "vF_img_PD": pa, "comparator": name, "comparator_reproduced": pb, "published": published.get(name, np.nan),
                    "diff_vs_reproduced": pa - pb, "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)),
                    "p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "diff_vs_published": pa - published.get(name, np.nan),
                    "alpha": choice["alpha"], "C": choice["C"], "selection": choice["rule"], "leace_flags_used": choice.get("leace_flags_used", 0)})
    return out


def probs_rows(pred, files, K): return s3.probs(pred, files, K)


# ---------------------------------------------------------------- A: DermLIP / DermFM-Zero splits (T2 / T3), accuracy
def dermlip():
    once("dermlip"); S = pd.read_csv(ROOT / "results/v16/scores.csv.gz", low_memory=False); out = []
    for ds, test in (("HAM", "T2"), ("PAD", "T3")):
        d, _, y, idx = VFm.V.task_data(test); keys = list(d.image); B = PDB("ham" if ds == "HAM" else "pad", "ham" if ds == "HAM" else "pad_e7", keys); g = d.cluster.astype(str).to_numpy()
        P, ch = fit_vfimg(B, y, idx, "accuracy"); te = idx["test"]; names = d.image.to_numpy()[te]; K = P.shape[1]
        comps = {a: S[(S.protocol == ds) & (S.arm == a)].set_index("image").loc[names][[f"p{c}" for c in range(K)]].to_numpy() for a in ("DermLIP_ViT", "DermLIP_PanDerm")}
        pub = {"DermLIP_ViT": {"HAM": 0.852, "PAD": 0.761}[ds], "DermLIP_PanDerm": {"HAM": 0.881, "PAD": 0.740}[ds]}
        out += rows_for(f"{ds} (DermLIP split)", "DermLIP (ICCV 2025)", "their split", "accuracy", "reported",
                        y[te], g[te], P, comps, pub, ch, "lesion" if ds == "HAM" else "patient")
        np.save(A3 / f"vfimgpd_{ds}_T.npy", P)
    pd.DataFrame(out).to_csv(ROWS / "dermlip.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- A: PanDerm HAM10000_clean (W-F1)
def panderm_ham():
    once("panderm_ham"); import e6
    h = pd.read_csv(e6.CSV); h = h[h.split.isin(["train", "val", "test"])].reset_index(drop=True); keys = list(h.image)
    B = PDB("ham", "ham", keys); y = h.label.to_numpy()
    idx = {s: np.flatnonzero((h.split == s).to_numpy()) for s in ("train", "val", "test")}; te = idx["test"]
    P, ch = fit_vfimg(B, y, idx, "wf1"); K = P.shape[1]
    gp = pd.read_csv("/workspace/data/p1_ham/gate_out/HAM_clean.csv"); Pc = probs_rows(gp, h.image.to_numpy()[te], K)
    out = rows_for("HAM10000 (PanDerm HAM_clean)", "PanDerm (Nat. Med. 2025)", "their split", "wf1", "reported", y[te], h.lesion_id.to_numpy()[te], P,
                   {"PanDerm-L probe": Pc}, {"PanDerm-L probe": 0.8252}, ch, "lesion")
    pd.DataFrame(out).to_csv(ROWS / "panderm_ham.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- A: PanDerm PAD-UFES-20 archive split (= T3 split; W-F1)
def panderm_pad_run():
    """PanDerm-L probe with their linear_eval.py on their archive file 2000.csv (6 classes), saved test predictions."""
    import common as C, subprocess
    od = A3 / "runs/pad_panderm"; od.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "6", "--percent_data", "1.0",
           "--num_workers", "4", "--csv_filename", "PanDerm_Large_LP_PAD.csv", "--output_dir", str(od), "--csv_path", str(A3 / "PAD/pad-ufes/2000.csv"),
           "--root_path", str(A3 / "PAD/pad-ufes/images") + "/", "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
    r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(od / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
    if r.returncode != 0: sys.exit("PANDERM_PAD_FAILED " + r.stderr[-1500:])
    print("PANDERM_PAD_RUN", pd.read_csv(od / "PanDerm_Large_LP_PAD.csv").iloc[-1].to_dict(), flush=True)


def panderm_pad():
    """Their archive split equals the T3 split (all 2,298 rows, checked); alpha / C chosen on its validation rows by W-F1 (Step 3 rule)."""
    once("panderm_pad"); d, _, y, idx = VFm.V.task_data("T3"); keys = list(d.image); B = PDB("pad", "pad_e7", keys); te = idx["test"]
    arc = pd.read_csv(A3 / "PAD/pad-ufes/2000.csv").set_index("image"); assert (arc.loc[keys, "split"].to_numpy() == d.split.to_numpy()).all()
    ya = arc.loc[keys, "label"].to_numpy(); P, ch = fit_vfimg(B, ya, idx, "wf1")
    pr = pd.read_csv(A3 / "runs/pad_panderm/2000.csv"); Pc = probs_rows(pr, d.image.to_numpy()[te], 6)
    out = rows_for("PAD-UFES-20 (PanDerm archive split = T3 split)", "PanDerm (Nat. Med. 2025)", "their split", "wf1", "reported", ya[te], d.cluster.astype(str).to_numpy()[te], P,
                   {"PanDerm-L probe": Pc}, {"PanDerm-L probe": 0.768}, ch, "patient")
    pd.DataFrame(out).to_csv(ROWS / "panderm_pad.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- A: PanDerm BCN20000 released split (W-F1) + five lesion-disjoint re-splits (reported)
def panderm_bcn():
    once("panderm_bcn"); import common as C
    df = C.load_df(); fo = C.fold_ids(df); keys = list(df.image); y = df.label.to_numpy(); les = df.lesion_id.to_numpy(); A, _ = C.flags(df)
    B = PDB("bcn", "bcn", keys)
    E1 = pd.read_csv(ROOT / "results/v7l_p1/e1_scores.csv.gz"); out = []
    for sp in ["released"] + [f"rs{k}" for k in range(5)]:
        idx = C.split_idx(df, fo, sp); te = idx["test"]; P, ch = fit_vfimg(B, y, idx, "wf1", A=A); K = P.shape[1]; names = df.image.to_numpy()[te]
        if sp == "released":
            Pc = probs_rows(pd.read_csv(ROOT / "results/replication/panderm/lp/bcn20000.csv"), names, K); comps = {"PanDerm-L probe (their code, P26)": Pc}
            pub = {"PanDerm-L probe (their code, P26)": 0.772}
        else:
            e = E1[(E1.split == sp) & (E1.arm == "R0")].set_index("image").loc[names]; comps = {"PanDerm-L probe refitted (R0, E1)": e[[f"p{c}" for c in range(K)]].to_numpy()}; pub = {}
        out += rows_for("BCN20000 (PanDerm)", "PanDerm (Nat. Med. 2025)", sp, "wf1", "reported", y[te], les[te], P, comps, pub, ch, "lesion")
    pd.DataFrame(out).to_csv(ROWS / "panderm_bcn.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- A: CBDebug (ICLR 2026), Bissoto trap sets 1-5, AUROC
def _crossed(seeds_tbl, mine, names_key="image"):
    """{(split, seed): (images, y, ours, theirs)} for wtss paired_bootstrap (crossed seed x image, as P16 / P6)."""
    out = {}
    for k, t in seeds_tbl.items():
        o = mine[k[0]].set_index("image").loc[t[names_key].to_numpy()]
        assert (o.label.to_numpy() == t.label.to_numpy()).all(); out[k] = (t[names_key].to_numpy(), t.label.to_numpy(), o.score.to_numpy(), t.score.to_numpy())
    return out


def _dec(P): return np.log(P[:, 1] + 1e-12) - np.log(P[:, 0] + 1e-12)


def cbdebug():
    once("cbdebug"); sys.path.insert(0, str(REP / "p16_cbdebug")); from data import ARTS
    from wtss.replication_stats import paired_bootstrap
    sp = {k: {s: pd.read_csv(f"/workspace/data/p16_cbdebug/split{k}_{s}.csv") for s in ("train", "val", "test")} for k in range(1, 6)}
    keys = sorted({n for k in sp for d in sp[k].values() for n in d.image.astype(str)})
    B = PDB("cbdebug", "a3_cbdebug", keys); pos = {n: i for i, n in enumerate(keys)}; mine, chs = {}, []
    for k in range(1, 6):
        rows = {s: np.array([pos[n] for n in sp[k][s].image.astype(str)]) for s in ("train", "val", "test")}; order = np.concatenate([rows[s] for s in ("train", "val", "test")])
        n = {s: len(rows[s]) for s in rows}; idx = {"train": np.arange(n["train"]), "val": n["train"] + np.arange(n["val"]), "test": n["train"] + n["val"] + np.arange(n["test"])}
        y = np.concatenate([sp[k][s].label.to_numpy().astype(int) for s in ("train", "val", "test")])
        A = np.concatenate([(sp[k][s][ARTS].to_numpy() > 0.5).astype(int) for s in ("train", "val", "test")])
        P, ch = fit_vfimg([b[order] for b in B], y, idx, "auroc", A=A); chs.append({"split": k, **{a: b for a, b in ch.items() if a != "val_scores"}})
        mine[k] = pd.DataFrame({"image": sp[k]["test"].image.astype(str).to_numpy(), "label": y[idx["test"]], "score": _dec(P)})
    Cb = pd.read_csv(ROOT / "results/replication/cbdebug/cbdebug_scores.csv.gz"); Cb = Cb[Cb.method == "CBDebug"]
    seeds = _crossed({(k, s): t for (k, s), t in Cb.groupby(["split", "seed"])}, mine); r = paired_bootstrap(seeds, "auroc", n_boot=10000)
    out = [{"benchmark": "CBDebug trap sets 1-5 (Bissoto; DISC split rule)", "paper": "CBDebug (ICLR 2026)", "split": "5 splits", "metric": "auroc", "label": "reported",
            "n_test": int(sum(len(v) for v in mine.values())), "bootstrap_unit": "crossed (split x seed) x image, as P16", "vF_img_PD": r["ours_mean"], "comparator": "CBDebug (P16 run, 15 runs)",
            "comparator_reproduced": r["theirs_mean"], "published": 0.580, "diff_vs_reproduced": r["delta"], "lo95": r["ci95_lo"], "hi95": r["ci95_hi"], "p": r["p_boot_two_sided"],
            "diff_vs_published": r["ours_mean"] - 0.580, "alpha": ";".join(str(c["alpha"]) for c in chs), "C": ";".join(str(c["C"]) for c in chs),
            "selection": "val auroc per split", "leace_flags_used": ";".join(str(c["leace_flags_used"]) for c in chs)}]
    pd.concat([v.assign(split=k) for k, v in mine.items()]).to_csv(A3 / "vfimg_cbdebug_scores.csv", index=False)
    pd.DataFrame(out).to_csv(ROWS / "cbdebug.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- A: EPVT (MICCAI 2023), ISIC 2019 trap sets bias 1 / 0.9, AUROC
def epvt():
    once("epvt"); from wtss.replication_stats import paired_bootstrap
    TS = Path("/workspace/third_party/bissoto_ag/trap_sets"); FL = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches", "vasc"]
    S = pd.read_csv(ROOT / "results/replication/epvt/arms/scores_test_bias1_0.9.csv.gz"); out = []
    keys = [str(k) for k in np.load(vfpd.PD / "epvt.npz", allow_pickle=True)["keys"]]; B = PDB("epvt", "a3_epvt", keys); pos = {n: i for i, n in enumerate(keys)}
    for b, pub in (("1", 0.746), ("0.9", 0.786)):
        sp = {s: pd.read_csv(TS / f"{s}_bias_{b}_1.csv") for s in ("train", "val", "test")}; nm = {s: d.image.astype(str).str.extract(r"(ISIC_\d+)")[0].tolist() for s, d in sp.items()}
        order = np.array([pos[n] for s in ("train", "val", "test") for n in nm[s]]); n = {s: len(nm[s]) for s in nm}
        idx = {"train": np.arange(n["train"]), "val": n["train"] + np.arange(n["val"]), "test": n["train"] + n["val"] + np.arange(n["test"])}
        y = np.concatenate([sp[s].label.to_numpy().astype(int) for s in ("train", "val", "test")]); A = np.concatenate([(sp[s][FL] > 0.6).astype(int).to_numpy() for s in ("train", "val", "test")])
        P, ch = fit_vfimg([x[order] for x in B], y, idx, "auroc", A=A); dec = _dec(P); yt = y[idx["test"]]
        x = S[(S.bias == float(b)) & (S.method == "EPVT")]; per = {}
        for sd in range(5):
            e = x[x.seed == sd].set_index("image").loc[nm["test"]]; assert (e.label.to_numpy() == yt).all(); per[sd] = (nm["test"], yt, dec, e.score.to_numpy())
        r = paired_bootstrap(per, "auroc", n_boot=10000)
        out.append({"benchmark": f"EPVT ISIC 2019 trap set, bias {b} (split 1)", "paper": "EPVT (MICCAI 2023)", "split": "their split", "metric": "auroc", "label": "reported",
                    "n_test": len(yt), "bootstrap_unit": "crossed seed x image, as P6", "vF_img_PD": r["ours_mean"], "comparator": "EPVT (P6 runs, 5 seeds)", "comparator_reproduced": r["theirs_mean"],
                    "published": pub, "diff_vs_reproduced": r["delta"], "lo95": r["ci95_lo"], "hi95": r["ci95_hi"], "p": r["p_boot_two_sided"], "diff_vs_published": r["ours_mean"] - pub,
                    "alpha": ch["alpha"], "C": ch["C"], "selection": ch["rule"], "leace_flags_used": ch["leace_flags_used"]})
        pd.DataFrame({"image": nm["test"], "label": yt, "score": dec}).to_csv(A3 / f"vfimg_epvt_{b}_scores.csv", index=False); print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(ROWS / "epvt.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- B: PAD-UFES-20 location test (E5 protocol) - vF-img scored in Step 2; PanDerm probe added
def pd_loc_run():
    """PanDerm-L probe with their linear_eval.py on the Step 1b location CSVs (train / val = training environment, test = reversed or clean)."""
    import common as C, subprocess
    Lc = Path("/workspace/data/final/loc")
    for pos in ("inside", "outside"):
        for which in ("reversed", "clean"):
            out = Lc / f"probe_PanDerm_{pos}_{which}.csv"
            if out.exists(): continue
            t = pd.read_csv(Lc / f"{pos}_{which}.csv"); od = A3 / f"runs/loc_panderm_{pos}_{which}"; od.mkdir(parents=True, exist_ok=True)
            cv = od / f"pdloc_{pos}_{which}.csv"; pd.DataFrame({"image": t.image_path.str.replace("data/final_loc/", "", regex=False), "label": t.label, "binary_label": t.label, "split": t.split}).to_csv(cv, index=False)
            cmd = [sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "2", "--percent_data", "1.0", "--num_workers", "4",
                   "--csv_filename", "res.csv", "--output_dir", str(od), "--csv_path", str(cv), "--root_path", str(Lc) + "/",
                   "--pretrained_checkpoint", str(C.W / "ckpt/panderm_ll_data6_checkpoint-499.pth")]
            r = subprocess.run(cmd, cwd=C.PD, capture_output=True, text=True); open(od / "linear_eval.log", "w").write(r.stdout + "\n" + r.stderr)
            if r.returncode != 0: sys.exit("PD_LOC_FAILED " + r.stderr[-1500:])
            te = t[t.split == "test"]; Pp = probs_rows(pd.read_csv(od / f"{cv.stem}.csv"), list(te.image_path), 2)
            pd.DataFrame({"image": [Path(x).name for x in te.image_path], "p1": Pp[:, 1]}).to_csv(out, index=False); print("PD_LOC", pos, which, flush=True)


def loc_pad():
    """E5 protocol (Step 1b data, table_e5.csv).  vF-img-PD with LEACE on the disc flag; alpha / C on the training-environment validation
    by AUROC.  Comparators: PanDerm-L probe (their linear_eval.py) and both DermLIP probes (Derm1M's linear_eval.py), each refitted on the
    same disc data.  Patient-level bootstrap."""
    once("loc_pad"); import boot
    Lc = Path("/workspace/data/final/loc"); d = pd.read_csv(Lc / "table_e5.csv"); nm = d.img_id.to_numpy(); st = np.array([Path(n).stem + ".png" for n in nm])
    pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int); idx = {s_: np.flatnonzero((d.split == s_).to_numpy()) for s_ in ("train", "val", "test")}
    Bc = vfpd.whole("padloc_clean", list(st)) + [vfpd.lesion("pad", list(nm))]; out = []
    for v in ("inside", "outside"):
        dn = list(nm[pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = vfpd.whole(f"padloc_{v}", [Path(n).stem + ".png" for n in dn]) + [vfpd.lesion(f"padloc_{v}", dn)]
        def bl(rows, disc=True):
            o = [b[rows].copy() for b in Bc]
            if disc:
                pr = pres[rows]; j = np.array([dpos[nm[r]] for r in rows[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = _stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
        P, ch = fit_vfimg(B, yy, ix, "auroc", A=A, extra={"test": ix["test"], "clean": ix["clean"]}); te = idx["test"]; FB = boot.FoldBoot([(y[te], d.patient_id.to_numpy()[te])])
        for w, which in (("test", "reversed"), ("clean", "clean")):
            for f, lab in (("PanDerm", "PanDerm-L probe"), ("DermLIP_ViT-B-16", "DermLIP_ViT-B-16 probe"), ("DermLIP_PanDerm-B", "DermLIP_PanDerm-B probe")):
                q = pd.read_csv(Lc / f"probe_{f}_{v}_{which}.csv").set_index("image").loc[st[te]].p1.to_numpy()
                r = FB.contrast([P[w]], [np.c_[1 - q, q]], alpha=0.05)["auroc"]
                out.append({"benchmark": f"PAD-UFES-20 location test (E5), disc {v} the lesion ({which} test)", "paper": "PanDerm (Nat. Med. 2025)" if f == "PanDerm" else "DermLIP (ICCV 2025)",
                            "split": "P27 split, E5 protocol", "metric": "auroc", "label": "reported", "n_test": len(te), "bootstrap_unit": "patient", "vF_img_PD": r["val_a"],
                            "comparator": f"{lab} (their code, refitted on the disc data)", "comparator_reproduced": r["val_b"], "published": np.nan, "diff_vs_reproduced": r["diff"],
                            "lo95": r["lo95"], "hi95": r["hi95"], "p": r["p"], "diff_vs_published": np.nan, "alpha": ch["alpha"], "C": ch["C"],
                            "selection": "training-environment val auroc", "leace_flags_used": ch["leace_flags_used"]})
        print("loc_pad", v, {a: b for a, b in ch.items() if a != "val_scores"}, flush=True)
    pd.DataFrame(out).to_csv(ROWS / "loc_pad.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- B: location tests (disc 0.12 x width outside / inside the lesion; training-environment validation)
def _stack(parts):
    """parts: [(name, list of block arrays)] -> (stacked blocks, {name: row index})."""
    B = [np.concatenate([p[1][j] for p in parts]) for j in range(len(parts[0][1]))]; idx, o = {}, 0
    for name, bl in parts: idx[name] = o + np.arange(len(bl[0])); o += len(bl[0])
    return B, idx


def loc_bcn():
    """E2 protocol (v7l_p1/e2.py): five lesion-disjoint re-splits, feasible images, presence train_corr / val train_corr / test test_rev
    (wtss presence_vector seed 0), clean test on the same images.  vF-img with LEACE on the disc flag + eligible ISIC flags; alpha / C on the
    training-environment validation by AUROC.  Comparator: R0 (PanDerm-L probe refitted, E2 run), lesion-level FoldBoot."""
    once("loc_bcn"); import common as C, boot
    from wtss.synthetic import presence_vector
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fn = list(tab.image[tab.feasible]); fpos = {n: j for j, n in enumerate(fn)}
    Bc = PDB("bcn", "bcn", list(names))
    Bd = {v: PDB(f"bcnloc_{v}", f"bcnloc_{v}", fn) for v in ("outside", "inside")}
    E2 = pd.read_csv(ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[(E2.arm == "R0") & (E2.validation == "train_env")]; out = []; SC = []
    for v in ("inside", "outside"):
        Pm = {"test": [], "clean": []}; Pr = {"test": [], "clean": []}; folds = []; chs = []
        for k in range(5):
            sp = f"rs{k}"; idx = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}; y = {s_: Yb[i] for s_, i in idx.items()}
            pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                    "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
            def bl(s_):
                rows = idx[s_]; out_ = [b[rows].copy() for b in Bc]; pr = pres[s_]; j = np.array([fpos[n] for n in names[rows][pr]], int)
                for t, b in enumerate(out_): b[pr] = Bd[v][t][j]
                return out_
            B, ix = _stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", [b[idx["test"]] for b in Bc])])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + Aall.shape[1]), int)
            A[ix["train"]] = np.c_[pres["train"].astype(int), Aall[idx["train"]]]
            P, ch = fit_vfimg(B, yy, ix, "auroc", A=A, extra={"test": ix["test"], "clean": ix["clean"]}); chs.append(ch)
            e = E2[(E2.split == sp) & (E2.position == v)].set_index("image").loc[names[idx["test"]]]; assert (e.label.to_numpy() == y["test"]).all() and (e.present.to_numpy() == pres["test"]).all()
            for w, col in (("test", "p_reversed"), ("clean", "p_clean")): Pm[w].append(P[w]); Pr[w].append(np.c_[1 - e[col], e[col]])
            folds.append((y["test"], les[idx["test"]])); print("loc_bcn", v, sp, {a: b for a, b in ch.items() if a != "val_scores"}, flush=True)
        FB = boot.FoldBoot(folds)
        for k in range(5):                                   # saved for the A73 am. 6 interaction (e2inter.py)
            sp = f"rs{k}"; ti = {s_: i[feas[i]] for s_, i in C.split_idx(df, fo, sp).items()}["test"]
            SC.append(pd.DataFrame({"split": sp, "position": v, "image": names[ti], "lesion_id": les[ti], "label": Yb[ti], "p_reversed": Pm["test"][k][:, 1], "p_clean": Pm["clean"][k][:, 1]}))
        for w in ("test", "clean"):
            r = FB.contrast(Pm[w], Pr[w], alpha=0.05)["auroc"]
            out.append({"benchmark": f"BCN20000 location test (E2), disc {v} the lesion ({'reversed' if w == 'test' else 'clean'} test)", "paper": "PanDerm (Nat. Med. 2025)",
                        "split": "5 lesion-disjoint re-splits", "metric": "auroc", "label": "reported", "n_test": int(sum(len(f[0]) for f in folds)), "bootstrap_unit": "lesion (per fold)",
                        "vF_img_PD": r["val_a"], "comparator": "PanDerm-L probe refitted (R0, E2 run)", "comparator_reproduced": r["val_b"], "published": np.nan, "diff_vs_reproduced": r["diff"],
                        "lo95": r["lo95"], "hi95": r["hi95"], "p": r["p"], "diff_vs_published": np.nan, "alpha": ";".join(str(c["alpha"]) for c in chs), "C": ";".join(str(c["C"]) for c in chs),
                        "selection": "training-environment val auroc per fold", "leace_flags_used": ";".join(str(c["leace_flags_used"]) for c in chs)})
    pd.concat(SC).to_csv(A3 / "vfimgpd_locbcn_scores.csv", index=False)
    pd.DataFrame(out).to_csv(ROWS / "loc_bcn.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


def loc_cbdebug():
    """E3 / P16 location protocol (p16_cbdebug/location.py data: presence.pkl, disc renders on P16's 224 images).  vF-img with LEACE on the
    disc flag + eligible trap-set labels (as P16 v7L 'all flags'); alpha / C on the training-environment validation by AUROC.
    Comparator: CBDebug's location runs (15 = 5 splits x 3 seeds), crossed (split x seed) x image bootstrap."""
    once("loc_cbdebug"); sys.path.insert(0, str(REP / "p16_cbdebug")); from data import ARTS, image_id
    from wtss.replication_stats import paired_bootstrap
    from wtss.synthetic import presence_vector
    pres = pd.read_pickle("/workspace/data/p16_cbdebug/location/presence.pkl")
    sp = {k: {s_: pd.read_csv(f"/workspace/data/p16_cbdebug/split{k}_{s_}.csv") for s_ in ("train", "val", "test")} for k in range(1, 6)}
    ids = list(np.load("/workspace/data/p16_cbdebug/images224.npz")["ids"]); cpos = {n: i for i, n in enumerate(ids)}
    Bc = PDB("cbd224", "a3_cbd224", ids); out = []
    Cb = pd.read_csv(ROOT / "results/final/cbdebug_rerun/location/cbdebug_location_scores.csv.gz"); Cb = Cb[Cb.method == "CBDebug"]   # A73 am. 10: rerun on this machine's rebuilt location data (P16's runs kept as a record)
    for v in ("inside", "outside"):
        did = list(np.load("/workspace/data/p16_cbdebug/location/disc_images.npz")["ids"]); dpos = {n: i for i, n in enumerate(did)}
        Bd = PDB(f"cbdloc_{v}", f"a3_cbdloc_{v}", did); mine = {"test": {}, "clean": {}}; chs = []
        for k in range(1, 6):
            ii = {s_: list(pres[(k, s_)][0]) for s_ in ("train", "val", "test")}; y = {s_: np.asarray(pres[(k, s_)][1]).astype(int) for s_ in ii}; pp = {s_: np.asarray(pres[(k, s_)][2]).astype(bool) for s_ in ii}
            pp["val"] = np.asarray(presence_vector(ii["val"], y["val"], 0, "train_corr")).astype(bool)   # A73 am. 3: training-environment validation (P16 used test_rev)
            def bl(s_, disc=True):
                return [np.stack([(Bd[t][dpos[i]] if (disc and p) else Bc[t][cpos[i]]) for i, p in zip(ii[s_], pp[s_])]) for t in range(len(Bc))]
            tr = sp[k]["train"].assign(iid=[image_id(n) for n in sp[k]["train"]["image"]]).set_index("iid").loc[ii["train"]]
            B, ix = _stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", bl("test", False))])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + len(ARTS)), int)
            A[ix["train"]] = np.c_[pp["train"].astype(int), (tr[ARTS].to_numpy() > 0.5).astype(int)]
            P, ch = fit_vfimg(B, yy, ix, "auroc", A=A, extra={"test": ix["test"], "clean": ix["clean"]}); chs.append(ch)
            for w in ("test", "clean"): mine[w][k] = pd.DataFrame({"image": [f"{i}.png" for i in ii["test"]], "iid": ii["test"], "label": y["test"], "score": _dec(P[w])})
            print("loc_cbdebug", v, k, {a: b for a, b in ch.items() if a != "val_scores"}, flush=True)
        for w in ("test", "clean"):
            c = Cb[(Cb.variant == v) & (Cb.test == w)].copy(); c["iid"] = [image_id(n) for n in c.image]
            seeds = {}
            for (k, sd), t in c.groupby(["split", "seed"]):
                o = mine[w][k].set_index("iid").loc[t.iid]; assert (o.label.to_numpy() == t.label.to_numpy()).all()
                seeds[(k, sd)] = (t.iid.to_numpy(), t.label.to_numpy(), o.score.to_numpy(), t.score.to_numpy())
            r = paired_bootstrap(seeds, "auroc", n_boot=10000)
            out.append({"benchmark": f"CBDebug trap sets location test (E3 / P16), disc {v} the lesion ({'reversed' if w == 'test' else 'clean'} test)", "paper": "CBDebug (ICLR 2026)",
                        "split": "5 splits", "metric": "auroc", "label": "reported", "n_test": int(sum(len(x) for x in mine[w].values())), "bootstrap_unit": "crossed (split x seed) x image",
                        "vF_img_PD": r["ours_mean"], "comparator": "CBDebug (P16 location pipeline rerun on the rebuilt location data, A73 am. 10; 15 runs)", "comparator_reproduced": r["theirs_mean"], "published": np.nan, "diff_vs_reproduced": r["delta"],
                        "lo95": r["ci95_lo"], "hi95": r["ci95_hi"], "p": r["p_boot_two_sided"], "diff_vs_published": np.nan, "alpha": ";".join(str(c_["alpha"]) for c_ in chs),
                        "C": ";".join(str(c_["C"]) for c_ in chs), "selection": "training-environment val auroc per split", "leace_flags_used": ";".join(str(c_["leace_flags_used"]) for c_ in chs)})
    pd.DataFrame(out).to_csv(ROWS / "loc_cbdebug.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)



def loc_ham(am16=False):
    """HAM10000 DermLIP split (T2), E5 protocol (hamloc.py).  vF-img with LEACE on the disc flag; alpha / C on the training-environment
    validation by AUROC.  Comparators: both DermLIP probes refitted with Derm1M's linear_eval.py on the same disc data.  Lesion-level bootstrap."""
    once("loc_ham_am16" if am16 else "loc_ham"); import boot
    H = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H / "table.csv"); nm = list(t.image); y = t.mal.to_numpy(); pres = t.pres.to_numpy().astype(bool)
    idx = {s_: np.flatnonzero((t.split == s_).to_numpy()) for s_ in ("train", "val", "test")}
    Bc = ham_clean_blocks(nm) if am16 else PDB("ham", "ham", nm); keep = []   # A73 am. 16: no-disc lesion block through the disc rows' path
    from v13 import e7_meta
    cl = e7_meta("HAM").set_index("image").loc[nm].cluster.astype(str).to_numpy(); out = []
    for v in ("inside", "outside"):
        dn = list(t.image[t.pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = PDB(f"hamloc_{v}", f"a3_hamloc_{v}", dn)
        def bl(rows, disc=True):
            o = [b[rows].copy() for b in Bc]
            if disc:
                pr = pres[rows]; j = np.array([dpos[nm[r]] for r in rows[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = _stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        assert all(np.isfinite(b).all() for b in B), "a row without a disc lacks its am. 16 lesion block"
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
        P, ch = fit_vfimg(B, yy, ix, "auroc", A=A, extra={"test": ix["test"], "clean": ix["clean"]}); te = idx["test"]; FB = boot.FoldBoot([(y[te], cl[te])])
        stems = [Path(nm[r]).stem for r in te]
        for w, which in (("test", "reversed"), ("clean", "clean")):
            keep.append(pd.DataFrame({"image": stems, "position": v, "test": which, "y": y[te], "p1": P[w][:, 1]}))
            for model in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B"):
                q = pd.read_csv(H / f"probe_{model}_{v}_{which}.csv").set_index("image").loc[stems].p1.to_numpy()
                r = FB.contrast([P[w]], [np.c_[1 - q, q]], alpha=0.05)["auroc"]
                out.append({"benchmark": f"HAM10000 (DermLIP split) location test, disc {v} the lesion ({which} test)", "paper": "DermLIP (ICCV 2025)", "split": "their split (T2), E5 protocol",
                            "metric": "auroc", "label": "reported", "n_test": len(te), "bootstrap_unit": "lesion", "vF_img_PD": r["val_a"], "comparator": f"{model} probe (their code, refitted on the disc data)",
                            "comparator_reproduced": r["val_b"], "published": np.nan, "diff_vs_reproduced": r["diff"], "lo95": r["lo95"], "hi95": r["hi95"], "p": r["p"], "diff_vs_published": np.nan,
                            "alpha": ch["alpha"], "C": ch["C"], "selection": "training-environment val auroc", "leace_flags_used": ch["leace_flags_used"]})
        print("loc_ham", v, {a: b for a, b in ch.items() if a != "val_scores"}, flush=True)
    if am16:
        pd.concat(keep).to_csv(ROOT / "results/final/loc_ham_am16_scores.csv.gz", index=False)
        for r in out: r["label"] = "reported (Amendment 16 correction)"
    pd.DataFrame(out).to_csv(ROWS / ("loc_ham_am16.csv" if am16 else "loc_ham.csv"), index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)



# ---------------------------------------------------------------- B: DermLIP never evaluated on HIBA / MSKCC / Dermnet - both probes run there with their own code (reported)
NEWDS = {"HIBA": ("auroc", 2), "MSKCC": ("auroc", 2), "Dermnet": ("wf1", 23)}


def newds_run():
    import e7, s3prep as P
    link = Path("/workspace/third_party/Derm1M/data/final_s3")
    if not link.exists(): link.symlink_to(P.S3)
    for ds in NEWDS:
        t = P.load_table(ds); cv = A3 / f"runs/dl_{ds}.csv"; cv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"image_path": ["data/final_s3/" + str(Path(f).relative_to(P.S3)) for f in t.file], "label": t.y, "split": t.split}).to_csv(cv, index=False)
        te = t[t.split == "test"]
        for model in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B"):
            out = A3 / f"runs/dl_{ds}_{model}_test.csv"
            if out.exists(): continue
            res, pred = e7.their(model, str(cv), f"final_a3_{ds}_{model}"); Pp = s3.probs(pred, list(te.file), NEWDS[ds][1])
            pd.DataFrame({"image": te.image.to_numpy(), **{f"p{c}": Pp[:, c] for c in range(Pp.shape[1])}}).to_csv(out, index=False); print("NEWDS_RUN", ds, model, res, flush=True)


def newds():
    once("newds"); S = pd.read_csv(RES / "step3_pd_scores.csv.gz", low_memory=False); out = []
    for ds, (m, K) in NEWDS.items():
        v = S[(S.dataset == ds) & (S.arm == "vF-img-PD")]; y = v.label.to_numpy(); cl = v.cluster.astype(str).to_numpy(); Pa = v[[f"p{c}" for c in range(K)]].to_numpy()
        comps = {f"{mo} probe (their code)": pd.read_csv(A3 / f"runs/dl_{ds}_{mo}_test.csv").set_index("image").loc[v.image][[f"p{c}" for c in range(K)]].to_numpy() if ds != "Dermnet"
                 else pd.read_csv(A3 / f"runs/dl_{ds}_{mo}_test.csv")[[f"p{c}" for c in range(K)]].to_numpy() for mo in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B")}
        if ds == "Dermnet": assert (pd.read_csv(A3 / "runs/dl_Dermnet_DermLIP_ViT-B-16_test.csv").image.to_numpy() == v.image.to_numpy()).all()
        out += rows_for(f"{ds} (Step 3 split)", "DermLIP (ICCV 2025): never evaluated here", "PanDerm archive split", m, "reported (competitor rows; vF-img's own row is the Step 3 confirmatory row)",
                        y, cl, Pa, comps, {}, {"alpha": "Step 3", "C": "Step 3", "rule": "Step 3 (step3_choices.json); vF-img scored once there"}, "patient" if ds != "Dermnet" else "image")
    pd.DataFrame(out).to_csv(ROWS / "newds.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


def table():
    """complete_table.csv: the Step 3 rows of vF-img-PD (step3_pd.csv; confirmatory = primary) + every Amendment 3 row (reported)."""
    R = pd.read_csv(RES / "step3_pd.csv")
    s3r = pd.DataFrame({"benchmark": R.dataset + " (Step 3; PanDerm archive split)" + np.where(R.subset != "all", " - subset " + R.subset, ""), "paper": "PanDerm (Nat. Med. 2025)",
                        "split": "their split", "metric": R.metric, "label": np.where(R.family == "primary", "confirmatory", "reported"), "n_test": R.n,
                        "bootstrap_unit": np.where(R.dataset == "Dermnet", "image", np.where(R.dataset == "PATCH16", "slide", "patient")), "vF_img_PD": R.method_val,
                        "comparator": R.comparator, "comparator_reproduced": R.comparator_val, "published": R.published, "diff_vs_reproduced": R["diff"], "lo95": R.lo95, "hi95": R.hi95,
                        "p": R.p, "p_text": R.p_text, "p_holm_step3": R.p_holm, "lo_bonferroni_adj": R.lo_bonferroni_adj, "hi_bonferroni_adj": R.hi_bonferroni_adj, "n_draws_usable": R.n_draws_usable, "n_draws_le0": R.n_draws_le0, "n_draws_ge0": R.n_draws_ge0, "verdict_step3": R.verdict,
                        "diff_vs_published": R.method_val - R.published, "alpha": R.alpha, "C": R.C, "selection": "Step 3 (val, headline metric; step3_pd_choices.json)"})
    T = pd.concat([s3r] + [pd.read_csv(f) for f in sorted(ROWS.glob("*.csv"))], ignore_index=True)
    own = T["source_label"].fillna("").astype(str) if "source_label" in T else pd.Series("", index=T.index)   # rows that carry their own label (am. 14) keep it
    T["source_label"] = np.where(own != "", own, source_label(T.benchmark, T.comparator))
    T.to_csv(RES / "complete_table.csv", index=False); print(T.round(4).to_string())


SEEN = ("MSKCC",)   # A73 am. 13 + addendum: datasets named in DermLIP's stated pretraining data (results/final/pretraining_sources.md)


def source_label(bench, comp):
    """Every DermLIP row (both models): 'encoder may have seen these images' if its dataset is listed, else 'no listed overlap'; other rows empty."""
    b = pd.Series(bench).astype(str); c = pd.Series(comp).astype(str)
    lab = np.where(b.str.contains("|".join(SEEN)), "encoder may have seen these images", "no listed overlap")
    return np.where(c.str.contains("DermLIP"), lab, "")

def ham_clean_blocks(nm):
    """A73 am. 16: HAM blocks for the rows WITHOUT a disc: whole-image blocks as before; lesion block from a3_hamloc_clean, which covers every
    row ever used without a disc (no-disc rows + all test rows).  Disc-present training / validation rows always take their disc block, so
    their clean lesion entry is NaN here and is asserted never to reach a fit."""
    import v8conf as V8
    ck = set(pd.read_csv(V8.FE8 / "a3_hamloc_clean_names.csv").name); ii = [i for i, n in enumerate(nm) if n in ck]
    Ls = vfpd.lesion("a3_hamloc_clean", [nm[i] for i in ii]); L = np.full((len(nm), Ls.shape[1]), np.nan); L[ii] = Ls
    return vfpd.whole("ham", nm) + [L]


def loc_ham_am16(): loc_ham(am16=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()

"""A73 Amendment 3: vF-img (frozen, results/final/frozen.json) scored ONCE on every benchmark of tables A and B, vs the published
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
import vf as VFm, s3
RES = ROOT / "results/final"; ROWS = RES / "complete_rows"; ROWS.mkdir(parents=True, exist_ok=True); MARK = RES / "scored"
A3 = Path("/workspace/data/final/a3"); USE = (15, 18, 21, "G"); LAYERS = (6, 9, 12, 15, 18, 21, "G")
FROZEN = json.load(open(RES / "frozen.json"))["settings"]


def once(tag):
    m = MARK / f"a3_{tag}.started"
    if m.exists(): sys.exit(f"{tag} already scored once ({m})")
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + "\n")


def dfz_blocks(npz, keys):
    z = np.load(npz); pos = {k: i for i, k in enumerate(z["keys"])}; ix = np.array([pos[k] for k in keys]); F = z["F"]
    return [np.concatenate([F[ix[i:i + 4096], :, LAYERS.index(b)].astype(np.float32).mean(1) for i in range(0, len(ix), 4096)]).astype(np.float64) for b in USE]


def fit_vfimg(B, y, idx, metric, fixed=None, A=None):
    """B = [15, 18, 21, G, L] over all rows; idx = {train, val, test}; A = the benchmark's artifact flags over all rows (None if it
    ships none); LEACE uses the eligible ones (frozen rule).  Returns (P_test, choice)."""
    tr, va, te = idx["train"], idx["val"], idx["test"]; At = None if A is None else np.asarray(A)[tr]
    if fixed is None:
        a, c, sc = VFm.grid(lambda a, c: VFm.score(metric, y[va], VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr], At).predict_proba([b[va] for b in B])))
        ch = {"alpha": a, "C": c, "rule": f"val {metric}", "val_scores": sc}
    else:
        a, c = fixed["alpha"], fixed["C"]; ch = {"alpha": a, "C": c, "rule": "frozen (results/final/frozen.json)"}
    m = VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr], At); ch["leace_flags_used"] = len(m.used or [])
    return m.predict_proba([b[te] for b in B]), ch


def rows_for(bench, paper, split, metric, label, y, cl, P, comps, published, choice, unit):
    out = []
    for name, Pc in comps.items():
        pa, pb, d = s3.boot_contrast(y, cl, P, Pc, metric)
        out.append({"benchmark": bench, "paper": paper, "split": split, "metric": metric, "label": label, "n_test": len(y), "bootstrap_unit": unit,
                    "vF_img": pa, "comparator": name, "comparator_reproduced": pb, "published": published.get(name, np.nan),
                    "diff_vs_reproduced": pa - pb, "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)),
                    "p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "diff_vs_published": pa - published.get(name, np.nan),
                    "alpha": choice["alpha"], "C": choice["C"], "selection": choice["rule"], "leace_flags_used": choice.get("leace_flags_used", 0)})
    return out


def probs_rows(pred, files, K): return s3.probs(pred, files, K)


# ---------------------------------------------------------------- A: DermLIP / DermFM-Zero splits (T2 / T3), accuracy
def dermlip():
    once("dermlip"); S = pd.read_csv(ROOT / "results/v16/scores.csv.gz", low_memory=False); out = []
    for ds, test in (("HAM", "T2"), ("PAD", "T3")):
        d, _, y, idx = VFm.V.task_data(test); keys = list(d.image); B = VFm.blocks(ds, keys, True); g = d.cluster.astype(str).to_numpy()
        P, ch = fit_vfimg(B, y, idx, "accuracy", fixed=FROZEN[f"{ds}|vF-img"]); te = idx["test"]; names = d.image.to_numpy()[te]; K = P.shape[1]
        comps = {a: S[(S.protocol == ds) & (S.arm == a)].set_index("image").loc[names][[f"p{c}" for c in range(K)]].to_numpy() for a in ("DermLIP_ViT", "DermLIP_PanDerm", "Open")}
        pub = {"DermLIP_ViT": {"HAM": 0.852, "PAD": 0.761}[ds], "DermLIP_PanDerm": {"HAM": 0.881, "PAD": 0.740}[ds], "Open": {"HAM": 0.8955, "PAD": 0.8026}[ds]}
        out += rows_for(f"{ds} (DermLIP / DermFM-Zero split)", "DermLIP (ICCV 2025); DermFM-Zero-Open (preprint, reference)", "their split", "accuracy", "reported",
                        y[te], g[te], P, comps, pub, ch, "lesion" if ds == "HAM" else "patient")
        np.save(A3 / f"vfimg_{ds}_T.npy", P)
    pd.DataFrame(out).to_csv(ROWS / "dermlip.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- A: PanDerm HAM10000_clean (W-F1)
def panderm_ham():
    once("panderm_ham"); import e6
    h = pd.read_csv(e6.CSV); h = h[h.split.isin(["train", "val", "test"])].reset_index(drop=True); keys = list(h.image)
    B = dfz_blocks("/workspace/data/v17/ham.npz", keys) + [VFm.V.V11.L("ham", keys)]; y = h.label.to_numpy()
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
    once("panderm_pad"); d, _, y, idx = VFm.V.task_data("T3"); keys = list(d.image); B = VFm.blocks("PAD", keys, True); te = idx["test"]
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
    B = dfz_blocks(A3 / "dfz_bcn.npz", keys) + [VFm.V.V11.L("bcn", keys)]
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
    B = dfz_blocks(A3 / "dfz_cbdebug.npz", keys) + [VFm.V.V11.L("a3_cbdebug", keys)]; pos = {n: i for i, n in enumerate(keys)}; mine, chs = {}, []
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
            "n_test": int(sum(len(v) for v in mine.values())), "bootstrap_unit": "crossed (split x seed) x image, as P16", "vF_img": r["ours_mean"], "comparator": "CBDebug (P16 run, 15 runs)",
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
    keys = list(np.load(A3 / "dfz_epvt.npz")["keys"]); B = dfz_blocks(A3 / "dfz_epvt.npz", keys) + [VFm.V.V11.L("a3_epvt", keys)]; pos = {n: i for i, n in enumerate(keys)}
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
                    "n_test": len(yt), "bootstrap_unit": "crossed seed x image, as P6", "vF_img": r["ours_mean"], "comparator": "EPVT (P6 runs, 5 seeds)", "comparator_reproduced": r["theirs_mean"],
                    "published": pub, "diff_vs_reproduced": r["delta"], "lo95": r["ci95_lo"], "hi95": r["ci95_hi"], "p": r["p_boot_two_sided"], "diff_vs_published": r["ours_mean"] - pub,
                    "alpha": ch["alpha"], "C": ch["C"], "selection": ch["rule"], "leace_flags_used": ch["leace_flags_used"]})
        pd.DataFrame({"image": nm["test"], "label": yt, "score": dec}).to_csv(A3 / f"vfimg_epvt_{b}_scores.csv", index=False); print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(ROWS / "epvt.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)


def table():
    T = pd.concat([pd.read_csv(f) for f in sorted(ROWS.glob("*.csv"))], ignore_index=True); T.to_csv(RES / "complete_table.csv", index=False); print(T.round(4).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()

"""E3 — matched CBDebug comparison (descriptive; PREREGISTRATION_V7L_P1.md). P16's five trap splits and split rule, PanDerm-Large v7
features (armv7l.features = the P16 v7L encoder) of P16's cached 224-px images, lesion masks from P16's unchanged arms.py masks with
the retrained U-Net (STATUS.md deviation), disc sets from P16's unchanged location.py build.
Arms R4, R5, R7. Original task (no disc): flags = none vs the seven trap-set flags (with no flag R5 and R7 reduce to R4's head, so
'no flags' is reported once as R4); validation = CBDebug's protocol (20 % of the trap-set test CSV). Location variants (disc outside /
inside): R5 and R7 under 'disc only' and 'disc + seven trap flags'; validation in the training environment (train_corr; primary) and
P16's reversed validation (test_rev; beside). Crossed split x image bootstrap (wtss.replication_stats.paired_bootstrap, 10,000).
Reported: R7 - R5 under equal flags, and the change from adding flags within R5 and within R7. No verdict against CBDebug.
    python e3.py feats | run"""
import sys
import numpy as np, pandas as pd
import common as C
sys.path.insert(0, str(C.ROOT / "scripts/replication/p16_cbdebug"))
from data import W as W16, load, image_id, ARTS
from wtss.synthetic import presence_vector
from wtss.replication_stats import paired_bootstrap
SPL = ("train", "val", "test")


def feats():
    import armv7l
    X, pos, sp = load(); M = np.load(W16 / "masks224.npy")
    if not (C.FE / "e3_v7.npy").exists(): np.save(C.FE / "e3_v7.npy", armv7l.features(X, M).astype(np.float32))
    z = np.load(W16 / "location/disc_images.npz"); feas = list(z["ids"]); Mf = M[[pos[i] for i in feas]]
    for v in ("outside", "inside"):
        if not (C.FE / f"e3_v7_disc_{v}.npy").exists(): np.save(C.FE / f"e3_v7_disc_{v}.npy", armv7l.features(z[v], Mf).astype(np.float32))
    print("E3_FEATS_DONE", flush=True)


def fit(arm, X, y, A):
    import armv3, armv7l
    base = arm.split("_")[0]
    if base == "R4": return armv3.fit(X, y, None)
    return (armv3.fit if base == "R5" else armv7l.fit)(X, y, A)


def dec(P): return np.log(P[:, 1] + 1e-12) - np.log(P[:, 0] + 1e-12)


def run():
    X, pos, sp = load(); F = np.load(C.FE / "e3_v7.npy"); z = np.load(W16 / "location/disc_images.npz"); fpos = {i: j for j, i in enumerate(z["ids"])}
    Fd = {v: np.load(C.FE / f"e3_v7_disc_{v}.npy") for v in ("outside", "inside")}; pres = pd.read_pickle(W16 / "location/presence.pkl")
    rows, sc, ch_rows = [], [], []
    # original task
    for k in range(1, 6):
        idx = {s: np.array([pos[image_id(i)] for i in sp[k][s]["image"]]) for s in SPL}; y = {s: sp[k][s]["label"].to_numpy().astype(int) for s in SPL}
        A = (sp[k]["train"][ARTS].to_numpy() > 0.5).astype(int)
        for arm in ("R4", "R5_7flags", "R7_7flags"):
            P, ch = fit(arm, {s: F[idx[s]] for s in SPL}, y, A)
            ch_rows.append({"task": "original", "validation": "cbdebug", "arm": arm, "split": k, "C": ch["C"], "mode": ch.get("cmc", ch.get("eraser")),
                            "flags_used": ",".join(ARTS[j] for j in ch["flags_used"])})
            sc.append(pd.DataFrame({"task": "original", "validation": "cbdebug", "split": k, "arm": arm, "image": [image_id(i) for i in sp[k]["test"]["image"]],
                                    "label": y["test"], "score": dec(P["test"])}))
    # location variants
    for v in ("outside", "inside"):
        for vm in ("train_env", "reversed"):
            for k in range(1, 6):
                ii = {s: pres[(k, s)][0] for s in SPL}; y = {s: pres[(k, s)][1] for s in SPL}; pp = {s: pres[(k, s)][2] for s in SPL}
                if vm == "train_env": pp["val"] = presence_vector(ii["val"], y["val"], 0, "train_corr")
                get = lambda ids, pr: np.stack([Fd[v][fpos[i]] if p else F[pos[i]] for i, p in zip(ids, pr)])
                Xs = {s: get(ii[s], pp[s]) for s in SPL}
                tr = sp[k]["train"].assign(iid=[image_id(n) for n in sp[k]["train"]["image"]]).set_index("iid").loc[ii["train"]]
                Ad = pp["train"].astype(int)[:, None]; Adf = np.c_[Ad, (tr[ARTS].to_numpy() > 0.5).astype(int)]
                for arm, A in (("R4", None), ("R5_d", Ad), ("R5_df", Adf), ("R7_d", Ad), ("R7_df", Adf)):
                    P, ch = fit(arm, Xs, y, A); names = ["disc"] + ARTS
                    ch_rows.append({"task": v, "validation": vm, "arm": arm, "split": k, "C": ch["C"], "mode": ch.get("cmc", ch.get("eraser")),
                                    "flags_used": ",".join(names[j] for j in ch["flags_used"])})
                    sc.append(pd.DataFrame({"task": v, "validation": vm, "split": k, "arm": arm, "image": ii["test"], "label": y["test"], "score": dec(P["test"])}))
            print(v, vm, "done", flush=True)
    S = pd.concat(sc); S.to_csv(C.RES / "e3_scores.csv.gz", index=False); pd.DataFrame(ch_rows).to_csv(C.RES / "e3_chosen.csv", index=False)
    def cmp(task, vm, a, b, label):
        seeds = {}
        for k in range(1, 6):
            sa = S[(S.task == task) & (S.validation == vm) & (S.split == k) & (S.arm == a)]; sb = S[(S.task == task) & (S.validation == vm) & (S.split == k) & (S.arm == b)]
            assert (sa.image.to_numpy() == sb.image.to_numpy()).all(); seeds[k] = (sa.image.to_numpy(), sa.label.to_numpy(), sa.score.to_numpy(), sb.score.to_numpy())
        r = paired_bootstrap(seeds, "auroc", n_boot=10000)
        rows.append({"task": task, "validation": vm, "contrast": label, "a": a, "b": b, "auroc_a": r["ours_mean"], "auroc_b": r["theirs_mean"], "diff": r["delta"],
                     "lo95": r["ci95_lo"], "hi95": r["ci95_hi"], "p": r["p_boot_two_sided"]})
    cmp("original", "cbdebug", "R7_7flags", "R5_7flags", "R7 - R5 (seven flags)"); cmp("original", "cbdebug", "R5_7flags", "R4", "adding flags within R5")
    cmp("original", "cbdebug", "R7_7flags", "R4", "adding flags within R7")
    for v in ("outside", "inside"):
        for vm in ("train_env", "reversed"):
            cmp(v, vm, "R7_d", "R5_d", "R7 - R5 (disc only)"); cmp(v, vm, "R7_df", "R5_df", "R7 - R5 (disc + 7 flags)")
            cmp(v, vm, "R5_df", "R5_d", "adding flags within R5"); cmp(v, vm, "R7_df", "R7_d", "adding flags within R7"); cmp(v, vm, "R7_df", "R4", "R7 (disc + 7 flags) - R4")
    R = pd.DataFrame(rows); R.to_csv(C.RES / "e3_comparison.csv", index=False)
    md = ["# E3 — matched CBDebug comparison (descriptive; P16 stands, no new verdict)", "",
          "AUROC, mean over the five trap splits; difference with 95 % crossed split × image bootstrap interval (10,000). Location variants: "
          "validation in the training environment is primary, P16's reversed validation beside.", "",
          "| task | validation | contrast | AUROC a | AUROC b | diff | 95 % interval |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.task} | {r.validation} | {r.contrast} | {r.auroc_a:.4f} | {r.auroc_b:.4f} | {r['diff']:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] |" for _, r in R.iterrows()]
    md += ["", "Original task: with no flag, R5 and R7 reduce to R4's head (no eraser), so 'disc only' has no analogue there and R4 is the no-flag row. "
           "Chosen C / mode / flags per split: `e3_chosen.csv`."]
    open(C.RES / "e3_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md), flush=True); print("E3_DONE", flush=True)


if __name__ == "__main__":
    {"feats": feats, "run": run}[sys.argv[1]]()

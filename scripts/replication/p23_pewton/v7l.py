"""Arm v7L (scripts/replication/arm_v3/armv7l.py; recipe frozen on PanDerm validation) on Pewton et al.'s OWN test and in the thesis
location test. Own test: same information and comparison as arms.py (training = clean images + their synthetic realistic-DCA
copies, artifact flag = DCA copy; vs their realistic-DCA model, 5 seeds; paired image bootstrap crossed with seeds; AUROC, accuracy,
macro-F1; Holm over b, c, v7L). Location test: location.py data (disc outside / inside, train_corr -> test_rev; flag = disc
present, the only training artifact flag there); features of disc-free images are shared with the own-test features (render()
with no disc returns the original image). Holm over b, c, v7L per variant.
    python scripts/replication/p23_pewton/v7l.py feats | own | location"""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3"), str(HERE)]
W = Path("/workspace/data/p23_pewton"); RES = ROOT / "results/replication/pewton"; L = W / "location"


def _mod(name):
    sp = importlib.util.spec_from_file_location(f"p23_{name}", HERE / f"{name}.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def feats():
    import armv7l
    arms = _mod("arms"); T = pd.read_csv(W / "arms_table.csv"); M = arms.masks(T)
    ims = [np.asarray(Image.open(p).convert("RGB")) for p in T.path]
    np.save(W / "v7l_feats.npy", armv7l.features(ims, [M[n] for n in T.img_name]).astype(np.float16)); del ims
    loc = _mod("location"); z = pd.read_pickle(L / "location.pkl"); TL, place = z["T"], z["place"]
    pr = TL[TL.present].reset_index(drop=True); pr.to_csv(W / "v7l_loc_present.csv", index=False)
    for v in ("outside", "inside"):
        ims = [loc.render(W / "img224" / n, place[n][v], True) for n in pr.img_name]
        np.save(W / f"v7l_loc_{v}.npy", armv7l.features(ims, [M[n] for n in pr.img_name]).astype(np.float16)); print(v, len(ims), flush=True)
    print("V7L_FEATS_DONE", flush=True)


def _compare(te, dec, theirs, old_p):
    from sklearn.metrics import roc_auc_score
    from wtss.replication_stats import paired_bootstrap, holm
    yt = te.y.to_numpy(); r = {}
    for metric in ("auroc", "accuracy", "macro_f1"):
        S = {s: (te.img_name.tolist(), yt, dec, th) for s, th in theirs.items()}
        Sm = S if metric == "auroc" else {s: (a, b, np.c_[-c, c], np.c_[1 - d, d]) for s, (a, b, c, d) in S.items()}
        bt = paired_bootstrap(Sm, metric)
        r.update({f"{metric}_ours": bt["ours_mean"], f"{metric}_theirs": bt["theirs_mean"], f"{metric}_diff": bt["delta"], f"{metric}_lo": bt["ci95_lo"],
                  f"{metric}_hi": bt["ci95_hi"], f"{metric}_p": bt["p_boot_two_sided"], f"{metric}_p_holm_b_c_v7L": holm(old_p(metric) + [bt["p_boot_two_sided"]])[-1]})
    return r


def own():
    import armv7l
    from sklearn.metrics import roc_auc_score
    T = pd.read_csv(W / "arms_table.csv"); F = np.load(W / "v7l_feats.npy").astype(np.float32)
    idx = {s: np.flatnonzero((T.part == s).to_numpy()) for s in ("train", "val", "test")}
    y = {s: T.y.to_numpy()[idx[s]] for s in idx}; A = T.dca.to_numpy()[idx["train"]][:, None]
    P, ch = armv7l.fit({s: F[idx[s]] for s in idx}, y, A); print("choice", {k: v for k, v in ch.items()}, flush=True)
    dec = np.log(P["test"][:, 1] + 1e-12) - np.log(P["test"][:, 0] + 1e-12)
    te = T.iloc[idx["test"]].reset_index(drop=True); large = te.csv.str.contains("large").to_numpy()
    te.assign(method="v7L", score=dec)[["img_name", "csv", "y", "method", "score"]].to_csv(RES / "v7l_scores.csv.gz", index=False)
    theirs = {s: pd.read_csv(RES / f"realistic_seed{s}_test.csv.gz").drop_duplicates(["img_name", "csv"]).set_index(["img_name", "csv"]) for s in range(5)}
    old = pd.read_csv(RES / "arms_comparison.csv"); rows = []
    for subset, msk in (("all", np.ones(len(te), bool)), ("large", large)):
        t = te[msk].reset_index(drop=True); th = {s: d.loc[list(zip(t.img_name, t.csv))].p_mel.to_numpy() for s, d in theirs.items()}
        op = lambda metric: old[(old.subset == subset) & old.arm.isin(["b_dino518_mask_cmc", "c_umte"])][f"{metric}_p"].tolist()
        rows.append({"arm": "v7L", "subset": subset, "C": ch["C"], "eraser": ch["eraser"], **_compare(t, dec[msk], th, op)})
    R = pd.DataFrame(rows); R.to_csv(RES / "v7l_comparison.csv", index=False); pd.set_option("display.width", 250); print(R.round(4).T.to_string(), flush=True)


def location():
    import armv7l
    T0 = pd.read_csv(W / "arms_table.csv"); F0 = np.load(W / "v7l_feats.npy").astype(np.float32)
    clean = {n: F0[i] for i, n in enumerate(T0.img_name) if T0.dca[i] == 0}
    z = pd.read_pickle(L / "location.pkl"); T = z["T"]; pr = pd.read_csv(W / "v7l_loc_present.csv"); ppos = {n: i for i, n in enumerate(pr.img_name)}
    idx = {s: np.flatnonzero((T.part == s).to_numpy()) for s in ("train", "val", "test")}
    y = {s: T.y.to_numpy()[idx[s]] for s in idx}; A = T.present.to_numpy().astype(int)[idx["train"]][:, None]
    te = T.iloc[idx["test"]].reset_index(drop=True); old = pd.read_csv(RES / "location" / "comparison_location.csv"); rows, scores = [], []
    for v in ("outside", "inside"):
        Fd = np.load(W / f"v7l_loc_{v}.npy").astype(np.float32)
        Fv = np.stack([Fd[ppos[n]] if p else clean[n] for n, p in zip(T.img_name, T.present)])
        Xs = {s: Fv[idx[s]] for s in idx}; Xs["clean"] = np.stack([clean[n] for n in te.img_name])
        P, ch = armv7l.fit(Xs, {**y, "clean": y["test"]}, A)
        dec = np.log(P["test"][:, 1] + 1e-12) - np.log(P["test"][:, 0] + 1e-12); dcl = np.log(P["clean"][:, 1] + 1e-12) - np.log(P["clean"][:, 0] + 1e-12)
        scores.append(te[["img_name", "y", "present"]].assign(variant=v, method="v7L", score=dec, score_clean=dcl))
        theirs = {s: pd.read_csv(RES / "location" / f"competitor_{v}_seed{s}.csv.gz").set_index("img_name").loc[te.img_name] for s in range(5)}
        from sklearn.metrics import roc_auc_score
        op = lambda metric: old[(old.variant == v) & old.arm.isin(["b_dino518_mask_cmc", "c_umte"])][f"{metric}_p"].tolist()
        r = {"variant": v, "arm": "v7L", "C": ch["C"], "eraser": ch["eraser"], "clean_auroc_ours": float(roc_auc_score(te.y, dcl)),
             "clean_auroc_theirs": float(np.mean([roc_auc_score(th.y, th.p_mel_clean) for th in theirs.values()])),
             **_compare(te, dec, {s: th.p_mel.to_numpy() for s, th in theirs.items()}, op)}
        rows.append(r); print(v, {k: round(x, 4) if isinstance(x, float) else x for k, x in r.items() if k.startswith(("auroc", "clean", "accuracy_diff"))}, flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "location" / "v7l_comparison_location.csv", index=False); pd.concat(scores).to_csv(RES / "location" / "v7l_location_scores.csv.gz", index=False)


if __name__ == "__main__":
    {"feats": feats, "own": own, "location": location}[sys.argv[1]]()

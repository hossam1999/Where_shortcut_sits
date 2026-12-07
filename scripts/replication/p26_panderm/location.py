"""Thesis location test inside PanDerm's own environment (their released BCN20000 split, their linear probe), mirroring the
CBDebug / Pewton / EPVT location tests. Task: malignant vs benign (binary_label; positive = malignant), the thesis protocol.
Artifact: filled black disc of 0.12 x image width (27 px at 224; 123 px on the 1,024 px images), placed by
wtss.synthetic.find_best_placements_for_mask on the shared-U-Net lesion mask (masks224, coordinates scaled to the image): outside =
overlap <= 0.02, inside >= 0.95; only images feasible for both. Presence (wtss.synthetic.presence_vector, seed 0): train =
train_corr, val and test = test_rev; plus the clean test. Competitor = their linear probe (train_linear_probe, their LP feature =
last-block CLS, their preprocessing) refitted on the location training images. Arm v7L (armv7l; flags = disc + the ISIC 2019
artifact flags). Paired image bootstrap (10,000) of AUROC, BACC, W-F1; Holm over the 2 variants.
    python location.py feats | compare"""
import sys, types, os
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3"), str(HERE)]
W = Path("/workspace/data/p26_panderm"); IMG = W / "bcn/BCN20000/images"; RES = ROOT / "results/replication/panderm/location"; RES.mkdir(parents=True, exist_ok=True)
D224 = 27


def setup():
    from wtss.synthetic import find_best_placements_for_mask, presence_vector
    df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); M = dict(np.load(W / "masks224.npz")); place, ok = {}, []
    for n in df.image:
        p = find_best_placements_for_mask(M[n], n, [0.0, 1.0], D224, D224); place[n] = {"outside": (p["0.00"]["x"], p["0.00"]["y"]), "inside": (p["1.00"]["x"], p["1.00"]["y"])}
        ok.append(p["0.00"]["achieved"] <= 0.02 and p["1.00"]["achieved"] >= 0.95)
    df["gi"] = np.arange(len(df)); d = df[np.array(ok)].reset_index(drop=True); d["present"] = False
    for s, env in (("train", "train_corr"), ("val", "test_rev"), ("test", "test_rev")):
        m = (d.split == s).to_numpy(); d.loc[m, "present"] = presence_vector(d.image[m].tolist(), d.binary_label[m].astype(int).tolist(), 0, env)
    return d, place, M


def render(n, xy):
    im = Image.open(IMG / n).convert("RGB"); Wd, H = im.size; x, y = xy; sx, sy = Wd / 224, H / 224
    ImageDraw.Draw(im).ellipse([x * sx, y * sy, (x + D224) * sx - 1, (y + D224) * sy - 1], fill=(0, 0, 0)); return np.asarray(im)


def feats():
    import armv7l, armv3
    d, place, M = setup(); d.to_csv(W / "loc_table.csv", index=False); pr = d[d.present].reset_index(drop=True)
    m, tf = armv3._encoder(); out = {}
    for v in ("outside", "inside"):
        F, Lp = [], []
        for i in range(0, len(pr), 32):
            b = pr.iloc[i:i + 32]; ims = [render(n, place[n][v]) for n in b.image]
            F.append(armv7l.features(ims, [M[n] for n in b.image]).astype(np.float16))
            with torch.inference_mode():
                Lp.append(m.forward_features(torch.stack([tf(Image.fromarray(a)) for a in ims]).cuda(), is_train=False).float().cpu().numpy())
        np.save(W / f"loc_v7l_{v}.npy", np.concatenate(F)); np.save(W / f"loc_lp_{v}.npy", np.concatenate(Lp)); print(v, len(pr), flush=True)
    print("PANDERM_LOC_FEATS_DONE", flush=True)


def compare():
    import armv7l, r5lib as Lb
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
    from wtss.replication_stats import holm
    sys.path.insert(0, "/workspace/third_party/PanDerm/classification")
    from panderm_model.downstream.eval_features.linear_probe import train_linear_probe
    d = pd.read_csv(W / "loc_table.csv"); pr = d[d.present].reset_index(drop=True); ppos = {n: i for i, n in enumerate(pr.image)}
    F5 = np.load(W / "feats5.npy", mmap_mode="r"); F7 = np.load(W / "feats7.npy", mmap_mode="r")
    clean_v7 = lambda gi: np.concatenate([np.asarray(F5[1, 1][gi][:, 2:4]).reshape(len(gi), -1), np.asarray(F7[gi, 1])], 1).astype(np.float32)
    clean_lp = np.load(W / "feats.npz")["panderm_plain"]
    idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.binary_label.to_numpy()[i].astype(int) for s, i in idx.items()}
    A_art = Lb.A_all[d.gi.to_numpy()]; rows = []; rng = np.random.default_rng(20261206); scores = []
    M = lambda yy, p: {"auroc": roc_auc_score(yy, p), "bacc": balanced_accuracy_score(yy, p > 0.5), "wf1": f1_score(yy, p > 0.5, average="weighted")}
    for v in ("outside", "inside"):
        Fd = np.load(W / f"loc_v7l_{v}.npy").astype(np.float32); Ld = np.load(W / f"loc_lp_{v}.npy")
        def get(sel, disc, clean_fn, dfeat):
            g = d.gi.to_numpy()[sel]; X = clean_fn(g)
            if disc:
                for j, (n, p) in enumerate(zip(d.image.to_numpy()[sel], d.present.to_numpy()[sel])):
                    if p: X[j] = dfeat[ppos[n]]
            return X
        Xv = {s: get(idx[s], True, clean_v7, Fd) for s in idx}; Xv["clean"] = get(idx["test"], False, clean_v7, Fd)
        A = np.c_[d.present.to_numpy()[idx["train"]].astype(int), A_art[idx["train"]]]
        P, ch = armv7l.fit(Xv, {**y, "clean": y["test"]}, A); po, pc = P["test"][:, 1], P["clean"][:, 1]
        lp = lambda g: clean_lp[g].copy()
        Xl = {s: get(idx[s], True, lp, Ld) for s in ("train", "test")}; Xl["clean"] = get(idx["test"], False, lp, Ld)
        clf = train_linear_probe(torch.tensor(Xl["train"]), torch.tensor(y["train"]), None, None, max_iter=1000, verbose=False, seed=0)
        pt = clf.predict_proba(torch.tensor(Xl["test"])).detach().cpu().numpy()[:, 1]; ptc = clf.predict_proba(torch.tensor(Xl["clean"])).detach().cpu().numpy()[:, 1]
        yt = y["test"]; mo, mt = M(yt, po), M(yt, pt); D = []
        for _ in range(10000):
            b = rng.integers(0, len(yt), len(yt)); a, t = M(yt[b], po[b]), M(yt[b], pt[b]); D.append([a[k] - t[k] for k in ("auroc", "bacc", "wf1")])
        D = np.array(D)
        for j, k in enumerate(("auroc", "bacc", "wf1")):
            dd = D[:, j]; rows.append({"variant": v, "metric": k, "v7L": mo[k], "theirs": mt[k], "diff": mo[k] - mt[k], "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5),
                                       "p": min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())), "clean_auroc_v7L": roc_auc_score(yt, pc), "clean_auroc_theirs": roc_auc_score(yt, ptc), "C": ch["C"]})
        scores.append(pd.DataFrame({"variant": v, "image": d.image.to_numpy()[idx["test"]], "label": yt, "present": d.present.to_numpy()[idx["test"]], "v7L": po, "theirs": pt, "v7L_clean": pc, "theirs_clean": ptc}))
    R = pd.DataFrame(rows)
    for k in ("auroc", "bacc", "wf1"):
        m = R.metric == k; R.loc[m, "p_holm"] = holm(R.loc[m, "p"].tolist())
    R["beaten"] = (R["diff"] > 0) & (R.lo > 0) & (R.p_holm < 0.05)
    R.to_csv(RES / "v7l_comparison_location.csv", index=False); pd.concat(scores).to_csv(RES / "v7l_location_scores.csv.gz", index=False)
    print(R.round(4).to_string(), flush=True)


if __name__ == "__main__":
    {"feats": feats, "compare": compare}[sys.argv[1]]()

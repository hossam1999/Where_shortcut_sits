"""P27 (README, registered before download): frozen arm v7L vs PanDerm's linear probe on PAD-UFES-20.
    python evaluate.py prep | own | location"""
import sys, types, os, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3"), "/workspace/third_party/PanDerm/classification"]
W = Path("/workspace/data/p27_padufes"); IM = W / "img512"; RES = ROOT / "results/replication/padufes"; RES.mkdir(parents=True, exist_ok=True)
CLS = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]; MALIG = {"BCC", "MEL", "SCC"}; D224 = 27


def table():
    md = pd.read_csv(W / "metadata.csv"); md = md[md.img_id.map(lambda n: (IM / (Path(n).stem + ".jpg")).exists())].reset_index(drop=True)
    md["y"] = md.diagnostic.map({c: i for i, c in enumerate(CLS)}); md["mal"] = md.diagnostic.isin(MALIG).astype(int)
    from sklearn.model_selection import StratifiedGroupKFold
    f = np.empty(len(md), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=0).split(md, md.y, md.patient_id)): f[te] = k
    md["split"] = np.where(f < 3, "test", np.where(f < 6, "val", "train")); return md


def masks(md):
    import cv2, torch.nn.functional as F, segmentation_models_pytorch as smp
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda(); M = []
    with torch.no_grad():
        for i in range(0, len(md), 32):
            x = np.stack([np.asarray(Image.open(IM / (Path(n).stem + ".jpg")).convert("RGB").resize((224, 224), Image.BILINEAR)) for n in md.img_id[i:i + 32]])
            x = (F.interpolate(torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
            for m in (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8):
                k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
                if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                M.append(m if m.sum() else np.ones_like(m))
    return np.stack(M)


def load(n): return np.asarray(Image.open(IM / (Path(n).stem + ".jpg")).convert("RGB"))


def render(a, xy):
    im = Image.fromarray(a); H, Wd = a.shape[:2]; x, y = xy; sx, sy = Wd / 224, H / 224
    ImageDraw.Draw(im).ellipse([x * sx, y * sy, (x + D224) * sx - 1, (y + D224) * sy - 1], fill=(0, 0, 0)); return np.asarray(im)


def lp_feats(ims):
    import armv3
    m, tf = armv3._encoder(); out = []
    with torch.inference_mode():
        for i in range(0, len(ims), 32): out.append(m.forward_features(torch.stack([tf(Image.fromarray(a)) for a in ims[i:i + 32]]).cuda(), is_train=False).float().cpu().numpy())
    return np.concatenate(out)


def prep():
    import armv7l
    from wtss.synthetic import find_best_placements_for_mask, presence_vector
    md = table(); M = masks(md); md.to_csv(W / "table.csv", index=False); np.save(W / "masks224.npy", M)
    print("split", md.groupby("split").size().to_dict(), "patients", md.groupby("split").patient_id.nunique().to_dict(), "mean mask area", round(float(M.mean()), 3), flush=True)
    ims = [load(n) for n in md.img_id]
    np.save(W / "v7l.npy", armv7l.features(ims, list(M)).astype(np.float16)); np.save(W / "lp.npy", lp_feats(ims)); print("clean feats done", flush=True)
    place, ok = {}, np.zeros(len(md), bool)
    for i, n in enumerate(md.img_id):
        p = find_best_placements_for_mask(M[i], n, [0.0, 1.0], D224, D224); place[n] = {"outside": (p["0.00"]["x"], p["0.00"]["y"]), "inside": (p["1.00"]["x"], p["1.00"]["y"])}
        ok[i] = p["0.00"]["achieved"] <= 0.02 and p["1.00"]["achieved"] >= 0.95
    md["feasible"] = ok; md["present"] = False
    for s, env in (("train", "train_corr"), ("val", "test_rev"), ("test", "test_rev")):
        m = ((md.split == s) & md.feasible).to_numpy(); md.loc[m, "present"] = presence_vector(md.img_id[m].tolist(), md.mal[m].tolist(), 0, env)
    md.to_csv(W / "table.csv", index=False); pd.to_pickle(place, W / "place.pkl"); pi = np.flatnonzero(md.present.to_numpy())
    for v in ("outside", "inside"):
        r = [render(ims[i], place[md.img_id[i]][v]) for i in pi]
        np.save(W / f"loc_v7l_{v}.npy", armv7l.features(r, [M[i] for i in pi]).astype(np.float16)); np.save(W / f"loc_lp_{v}.npy", lp_feats(r)); print(v, len(pi), flush=True)
    np.save(W / "present_idx.npy", pi); print("PAD_PREP_DONE", flush=True)


def _boot(y, Po, Pt, metrics, mets, n=10000, seed=20261206):
    rng = np.random.default_rng(seed); D = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y)); a, t = metrics(y[b], Po[b]), metrics(y[b], Pt[b]); D.append([a[k] - t[k] for k in mets])
    return np.array(D)


def own():
    import armv7l
    from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
    from panderm_model.downstream.eval_features.linear_probe import train_linear_probe
    md = pd.read_csv(W / "table.csv"); F = np.load(W / "v7l.npy").astype(np.float32); Lp = np.load(W / "lp.npy"); K = len(CLS)
    idx = {s: np.flatnonzero((md.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: md.y.to_numpy()[i] for s, i in idx.items()}
    def M(yy, P):
        Y = np.eye(K)[yy]; ps = Y.sum(0) > 0; pr = P.argmax(1)
        return {"wf1": f1_score(yy, pr, average="weighted"), "bacc": balanced_accuracy_score(yy, pr), "auroc": roc_auc_score(Y[:, ps], P[:, ps], average="weighted"),
                "aupr": average_precision_score(Y[:, ps], P[:, ps], average="weighted")}
    P, ch = armv7l.fit({s: F[i] for s, i in idx.items()}, y, None); Po = P["test"]
    clf = train_linear_probe(torch.tensor(Lp[idx["train"]]), torch.tensor(y["train"]), None, None, max_iter=1000, verbose=False, seed=0)
    Pt = clf.predict_proba(torch.tensor(Lp[idx["test"]])).detach().cpu().numpy()
    mets = ("wf1", "bacc", "auroc", "aupr"); D = _boot(y["test"], Po, Pt, M, mets); mo, mt = M(y["test"], Po), M(y["test"], Pt)
    pub = {"wf1": 0.758, "bacc": 0.710, "auroc": 0.931, "aupr": 0.844}; rows = []
    for j, k in enumerate(mets):
        d = D[:, j]; rows.append({"metric": k, "v7L": mo[k], "their_probe": mt[k], "diff": mo[k] - mt[k], "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                                  "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), "panderm_published": pub[k], "C": ch["C"]})
    R = pd.DataFrame(rows); R.to_csv(RES / "own_comparison.csv", index=False)
    pd.DataFrame({"img_id": md.img_id.to_numpy()[idx["test"]], "y": y["test"], **{f"v7L_{c}": Po[:, i] for i, c in enumerate(CLS)}, **{f"probe_{c}": Pt[:, i] for i, c in enumerate(CLS)}}).to_csv(RES / "own_scores.csv.gz", index=False)
    beaten = all(R.set_index("metric").loc[k, "lo"] > 0 for k in ("wf1", "bacc", "auroc")) and not (R.hi < 0).any()
    print(R.round(4).to_string(), "\nBEATEN:", beaten, flush=True); json.dump({"beaten": bool(beaten)}, open(RES / "own_verdict.json", "w"))


def location():
    import armv7l
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
    from panderm_model.downstream.eval_features.linear_probe import train_linear_probe
    from wtss.replication_stats import holm
    md = pd.read_csv(W / "table.csv"); d = md[md.feasible].reset_index(drop=True); pi = np.load(W / "present_idx.npy"); ppos = {md.img_id[i]: j for j, i in enumerate(pi)}
    F0 = np.load(W / "v7l.npy").astype(np.float32); L0 = np.load(W / "lp.npy"); gi = {n: i for i, n in enumerate(md.img_id)}
    idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.mal.to_numpy()[i] for s, i in idx.items()}
    M = lambda yy, p: {"auroc": roc_auc_score(yy, p), "bacc": balanced_accuracy_score(yy, p > 0.5), "wf1": f1_score(yy, p > 0.5, average="weighted")}
    rows, scores = [], []
    for v in ("outside", "inside"):
        Fd = np.load(W / f"loc_v7l_{v}.npy").astype(np.float32); Ld = np.load(W / f"loc_lp_{v}.npy")
        def get(sel, disc, F_, Fd_):
            return np.stack([Fd_[ppos[n]] if disc and p else F_[gi[n]] for n, p in zip(d.img_id.to_numpy()[sel], d.present.to_numpy()[sel])]).astype(np.float32)
        Xv = {s: get(idx[s], True, F0, Fd) for s in idx}; Xv["clean"] = get(idx["test"], False, F0, Fd)
        P, ch = armv7l.fit(Xv, {**y, "clean": y["test"]}, d.present.to_numpy()[idx["train"]].astype(int)[:, None])
        clf = train_linear_probe(torch.tensor(get(idx["train"], True, L0, Ld)), torch.tensor(y["train"]), None, None, max_iter=1000, verbose=False, seed=0)
        pt = clf.predict_proba(torch.tensor(get(idx["test"], True, L0, Ld))).detach().cpu().numpy()[:, 1]; ptc = clf.predict_proba(torch.tensor(get(idx["test"], False, L0, Ld))).detach().cpu().numpy()[:, 1]
        po, pc = P["test"][:, 1], P["clean"][:, 1]; yt = y["test"]; D = _boot(yt, po, pt, M, ("auroc", "bacc", "wf1")); mo, mt = M(yt, po), M(yt, pt)
        for j, k in enumerate(("auroc", "bacc", "wf1")):
            dd = D[:, j]; rows.append({"variant": v, "metric": k, "v7L": mo[k], "their_probe": mt[k], "diff": mo[k] - mt[k], "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5),
                                       "p": min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())), "clean_auroc_v7L": roc_auc_score(yt, pc), "clean_auroc_probe": roc_auc_score(yt, ptc)})
        scores.append(pd.DataFrame({"variant": v, "img_id": d.img_id.to_numpy()[idx["test"]], "mal": yt, "present": d.present.to_numpy()[idx["test"]], "v7L": po, "probe": pt, "v7L_clean": pc, "probe_clean": ptc}))
    R = pd.DataFrame(rows)
    for k in ("auroc", "bacc", "wf1"):
        m = R.metric == k; R.loc[m, "p_holm"] = holm(R.loc[m, "p"].tolist())
    R["beaten"] = (R["diff"] > 0) & (R.lo > 0) & (R.p_holm < 0.05); R.to_csv(RES / "location_comparison.csv", index=False)
    pd.concat(scores).to_csv(RES / "location_scores.csv.gz", index=False); print(R.round(4).to_string(), flush=True)


if __name__ == "__main__":
    {"prep": prep, "own": own, "location": location}[sys.argv[1]]()

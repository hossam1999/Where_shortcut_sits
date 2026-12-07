"""Arm v7L (arm_v3/armv7l.py: v7 features + within-class LEACE instead of mask_cmc) on CBDebug's OWN test (ISIC trap sets 1-5, DISC split rule,
test AUROC) and in the thesis location test (location/ sets of location.py). Same comparison as compare.py / location.py:
crossed (split x seed) x image bootstrap vs CBDebug; Holm over a-d + v7.
    python scripts/replication/p16_cbdebug/v7l.py {feats,own,location} [--encoder biomedclip]"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3")]
from data import W, load, image_id, ARTS
RES = ROOT / "results/replication/cbdebug"; SPL = ("train", "val", "test")
RESULTS = RES
FEATURES = W
ENCODER = "panderm"


def encode(images, masks):
    if ENCODER == "panderm":
        from armv7l import features
    else:
        from biomedclip_v7l import features
    return features(images, masks)


def feats():
    X, _, _ = load()
    M = np.load(W / "masks224.npy", mmap_mode="r")
    np.save(FEATURES / "v7_feats.npy", encode(X, M))
    print("V7L_FEATS_DONE", flush=True)


def own():
    import armv7l as v3
    from sklearn.metrics import roc_auc_score
    from wtss.replication_stats import paired_bootstrap, holm
    X, pos, sp = load(); F = np.load(FEATURES / "v7_feats.npy"); rows, scores = [], []
    for k in range(1, 6):
        idx = {s: np.array([pos[image_id(i)] for i in sp[k][s]["image"]]) for s in SPL}
        y = {s: sp[k][s]["label"].to_numpy().astype(int) for s in SPL}
        A = (sp[k]["train"][ARTS].to_numpy() > 0.5).astype(int)
        P, ch = v3.fit({s: F[idx[s]] for s in SPL}, y, A)
        dec = np.log(P["test"][:, 1] + 1e-12) - np.log(P["test"][:, 0] + 1e-12)
        rows.append({"split": k, "arm": "v7L", "test_auroc": float(roc_auc_score(y["test"], dec)), **{a: b for a, b in ch.items() if a != "flags_used"},
                     "flags_used": ",".join(ARTS[j] for j in ch["flags_used"])})
        scores.append(pd.DataFrame({"split": k, "method": "v7L", "image": sp[k]["test"]["image"].to_numpy(), "label": y["test"], "score": dec}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "v7l_heads.csv", index=False); S = pd.concat(scores); S.to_csv(RESULTS / "v7l_scores.csv.gz", index=False)
    C = pd.read_csv(RES / "cbdebug_scores.csv.gz"); theirs = C[C.method == "CBDebug"]; old = pd.read_csv(RES / "comparison.csv")
    seeds = {}
    for (k, s), t in theirs.groupby(["split", "seed"]):
        o = S[S.split == k].set_index("image").loc[t.image]
        np.testing.assert_array_equal(o.label, t.label)
        seeds[(k, s)] = (t.image.to_numpy(), t.label.to_numpy(), o.score.to_numpy(), t.score.to_numpy())
    r = paired_bootstrap(seeds, "auroc", n_boot=10000)
    fam = old[old.family == "holm"][["arm", "p_boot"]].to_dict("records") + [{"arm": "v7L", "p_boot": r["p_boot_two_sided"]}]
    if ENCODER == "biomedclip":
        prior = json.loads((RES / "v7l_comparison.json").read_text())
        fam.insert(-1, {"arm": "v7L_panDerm", "p_boot": prior["p_boot"]})
    ph = dict(zip([f["arm"] for f in fam], holm([f["p_boot"] for f in fam])))
    out = {"ours_auroc": r["ours_mean"], "cbdebug_auroc": r["theirs_mean"], "delta": r["delta"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"],
           "p_boot": r["p_boot_two_sided"], "p_holm_over_abcd_v7L": ph["v7L"], "minus_published_0.580": r["ours_mean"] - 0.580,
           "beaten": bool(r["delta"] > 0 and r["ci95_lo"] > 0 and ph["v7L"] < 0.05), "holm_family": ph}
    json.dump(out, open(RESULTS / "v7l_comparison.json", "w"), indent=1); print(json.dumps(out, indent=1))


def location():
    """v7 in the thesis location test (location.py data: disc outside / inside the lesion; presence train_corr, test test_rev;
    artifact flag for mask_cmc = disc present, training only). Compared with CBDebug's location runs (crossed (split x seed) x
    image bootstrap, Holm over a-d + v7 per variant, as comparison_location.csv)."""
    import armv7l as v3
    from sklearn.metrics import roc_auc_score
    from wtss.replication_stats import paired_bootstrap, holm
    L = W / "location"; R = RES / "location"
    output = RESULTS / "location"
    output.mkdir(parents=True, exist_ok=True)
    z = np.load(L / "disc_images.npz"); X, pos, sp = load(); M = np.load(W / "masks224.npy")
    feas = list(z["ids"]); fpos = {i: j for j, i in enumerate(feas)}; Mf = M[[pos[i] for i in feas]]
    Fd = {}
    for v in ("outside", "inside"):
        f = FEATURES / f"v7_feats_disc_{v}.npy"
        if not f.exists(): np.save(f, encode(z[v], Mf))
        Fd[v] = np.load(f)
    Fc = np.load(FEATURES / "v7_feats.npy"); pres = pd.read_pickle(L / "presence.pkl"); rows, scores = [], []
    for v in ("outside", "inside"):
        get = lambda ids, pr: np.stack([Fd[v][fpos[i]] if p else Fc[pos[i]] for i, p in zip(ids, pr)])
        for k in range(1, 6):
            ii = {s: pres[(k, s)][0] for s in SPL}; y = {s: pres[(k, s)][1] for s in SPL}; pp = {s: pres[(k, s)][2] for s in SPL}
            tr = sp[k]["train"].assign(iid=[image_id(n) for n in sp[k]["train"]["image"]]).set_index("iid").loc[ii["train"]]
            A = np.c_[pp["train"].astype(int), (tr[ARTS].to_numpy() > 0.5).astype(int)]   # all training artifact flags: disc + trap-set labels
            P, ch = v3.fit({s: get(ii[s], pp[s]) for s in SPL}, y, A)
            dec = np.log(P["test"][:, 1] + 1e-12) - np.log(P["test"][:, 0] + 1e-12)
            rows.append({"variant": v, "split": k, "auroc": float(roc_auc_score(y["test"], dec)), "eraser": ch["eraser"], "C": ch["C"]})
            scores.append(pd.DataFrame({"variant": v, "split": k, "image": ii["test"], "label": y["test"], "score": dec})); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(output / "v7l_allflags_location_heads.csv", index=False); S = pd.concat(scores); S.to_csv(output / "v7l_allflags_location_scores.csv.gz", index=False)
    C = pd.read_csv(R / "cbdebug_location_scores.csv.gz"); C = C[(C.method == "CBDebug") & (C.test == "test")]
    old = pd.read_csv(R / "comparison_location.csv"); out = []
    prior = pd.read_csv(R / "v7l_allflags_comparison_location.csv") if ENCODER == "biomedclip" else None
    for v in ("outside", "inside"):
        seeds = {}
        for (k, sd), t in C[C.variant == v].groupby(["split", "seed"]):
            o = S[(S.variant == v) & (S.split == k)].set_index("image").loc[t.image]
            seeds[(k, sd)] = (t.image.to_numpy(), t.label.to_numpy(), o.score.to_numpy(), t.score.to_numpy())
        r = paired_bootstrap(seeds, "auroc", n_boot=10000)
        fam = old[(old.variant == v) & old.p_holm.notna()].p.tolist()
        if prior is not None:
            fam.extend(prior[prior.variant == v].p.tolist())
        ph = holm(fam + [r["p_boot_two_sided"]])[-1]
        out.append({"variant": v, "arm": "v7L", "ours": r["ours_mean"], "cbdebug": r["theirs_mean"], "delta": r["delta"], "lo": r["ci95_lo"],
                    "hi": r["ci95_hi"], "p": r["p_boot_two_sided"], "p_holm_over_abcd_v7L": ph, "beaten": bool(r["delta"] > 0 and r["ci95_lo"] > 0 and ph < 0.05)})
    O = pd.DataFrame(out); O.to_csv(output / "v7l_allflags_comparison_location.csv", index=False); print(O.round(4).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("feats", "own", "location"))
    parser.add_argument("--encoder", choices=("panderm", "biomedclip"), default="panderm")
    args = parser.parse_args()
    ENCODER = args.encoder
    if ENCODER == "biomedclip":
        RESULTS = RES / "v7l_biomedclip"
        FEATURES = Path(os.environ.get("WTSS_CBD_V7L_CACHE", "/dev/shm/wtss-cbdebug-v7l"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    {"feats": feats, "own": own, "location": location}[args.stage]()

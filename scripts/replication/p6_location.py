"""Thesis location test inside P6 EPVT's own environment (Bissoto ISIC 2019 trap set bias 1, split 1; EPVT code @ 8d46593 + our
paths_port / mixup_eq3 patches; same command as m2_p6_5seeds.sh), mirroring the CBDebug / Pewton location tests.
Artifact: filled black disc, 27 px on the 224 x 224 image (their Resize((224, 224)) input; images from the local 224 cache),
placed by wtss.synthetic.find_best_placements_for_mask on the shared lesion U-Net mask: outside = overlap <= 0.02, inside >= 0.95;
only images feasible for both. Presence (wtss.synthetic.presence_vector, seed 0; positive = melanoma): train = train_corr, val
and test = test_rev; plus the clean test (no disc). Filtered trap CSVs are written as split "91" (train/val/test_bias_1_91.csv);
EPVT's domain grouping = p6_epvt_group.py on them. Images are served from the cache by patching EPVT's ImageFolder loader and
MelanomaDataset (0-byte placeholder files only satisfy their folder scan; no image is written to disk); EPVT's best checkpoint
is kept in RAM (disk is tight) and scored in the same process. Arm v7L: armv7l on the same rendered images.
    python p6_location.py build | competitor <outside|inside> <seed> | v7l_feats | v7l"""
import io, json, os, runpy, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3")]
TS = Path("/workspace/third_party/bissoto_ag/trap_sets"); L = Path("/workspace/data/p6_loc"); RES = ROOT / "results/replication/epvt/location"
E = "/workspace/third_party/epvt"; DIAM = 27; K = "91"


def _cache():
    ix = pd.read_csv("/workspace/data/p15_apdg/isic/index.csv"); return np.load("/workspace/data/p15_apdg/isic/x224.npy", mmap_mode="r"), {n: i for i, n in enumerate(ix.image)}


def _masks(ids, X, pos):
    import cv2, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda(); M = {}
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            b = ids[i:i + 64]; x = torch.from_numpy(np.stack([X[pos[n]] for n in b])).cuda().permute(0, 3, 1, 2).float() / 255
            x = (F.interpolate(x, size=384, mode="bilinear") - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
            for n, m in zip(b, (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8)):
                k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
                if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                M[n] = m if m.sum() else np.ones_like(m)
    return M


def build():
    from wtss.synthetic import find_best_placements_for_mask, presence_vector
    RES.mkdir(parents=True, exist_ok=True); X, pos = _cache()
    sp = {s: pd.read_csv(TS / f"{s}_bias_1_1.csv") for s in ("train", "val", "test")}
    ids = [n for s in sp for n in sp[s].image]; M = _masks(ids, X, pos); place, ok = {}, set()
    for n in ids:
        p = find_best_placements_for_mask(M[n], n, [0.0, 1.0], DIAM, DIAM)
        place[n] = {"outside": (p["0.00"]["x"], p["0.00"]["y"]), "inside": (p["1.00"]["x"], p["1.00"]["y"])}
        if p["0.00"]["achieved"] <= 0.02 and p["1.00"]["achieved"] >= 0.95: ok.add(n)
    present, summ = {}, {"feasible": len(ok), "of": len(ids)}
    for s, env in (("train", "train_corr"), ("val", "test_rev"), ("test", "test_rev")):
        d = sp[s][sp[s].image.isin(ok)].reset_index(drop=True); d.to_csv(TS / f"{s}_bias_1_{K}.csv", index=False)
        pr = presence_vector(d.image.tolist(), d.label.astype(int).tolist(), 0, env); present.update(dict(zip(d.image, pr)))
        summ[s] = {"n": len(d), "disc_on_mel": float(pr[d.label == 1].mean()), "disc_on_ben": float(pr[d.label == 0].mean())}
    pd.to_pickle({"place": place, "present": present, "masks": {n: np.packbits(M[n]) for n in ok}}, L / "location.pkl")
    ph = L / "epvt/isic2019_plain"; ph.mkdir(parents=True, exist_ok=True)
    for n in ok: (ph / f"{n}.jpg").touch()
    subprocess.run([sys.executable, str(ROOT / "scripts/replication/p6_epvt_group.py"), "--bias", "1", "--split", K], check=True, env={**os.environ, "WTSS_DATA": str(L)})
    json.dump(summ, open(RES / "location_data_summary.json", "w"), indent=1); print(json.dumps(summ), flush=True)


def render(X, pos, z, n, v, disc):
    im = Image.fromarray(np.asarray(X[pos[n]]))
    if disc and z["present"].get(n, False):
        x, y = z["place"][n][v]; ImageDraw.Draw(im).ellipse([x, y, x + DIAM - 1, y + DIAM - 1], fill=(0, 0, 0))
    return im


def competitor(v, seed):
    import torch, torchvision
    sys.path.insert(0, E); os.chdir(E)
    os.environ.update({"EPVT_GRAD_CKPT": "1", "EPVT_PATIENCE": "22", "WANDB_MODE": "disabled", "EPVT_EVAL_ROOT": str(TS) + "/",
                       "EPVT_IMFOLDER": str(L / "epvt/isic2019_plain") + "/", "EPVT_ROOT": str(L / "epvt") + "/", "EPVT_SPLIT": f"1_{K}"})
    from domainbed import datasets, algorithms
    from torchvision import transforms
    X, pos = _cache(); z = pd.read_pickle(L / "location.pkl"); state = {"disc": True}
    loader = lambda path: render(X, pos, z, Path(path).stem, v, True)
    class IF(torchvision.datasets.ImageFolder):
        def __init__(self, root, transform=None, **kw): super().__init__(root, transform=transform, loader=loader, is_valid_file=lambda p: p.endswith(".jpg"))
    datasets.ImageFolder = IF
    vt = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    datasets.MelanomaDataset.__getitem__ = lambda self, i: (vt(render(X, pos, z, self.df.iloc[i]["image"], v, state["disc"])), self.df.iloc[i]["label"])
    RAM = {}; _save = torch.save
    def save(obj, f, *a, **k):
        name = os.path.basename(str(f))
        if name == "epvt.pkl": RAM["best"] = {kk: (({k2: t.detach().cpu().clone() for k2, t in vv.items()}) if kk == "model_dict" else vv) for kk, vv in obj.items()}
        elif not name.endswith(".pkl"): _save(obj, f, *a, **k)
    torch.save = save
    O = L / "runs" / f"{v}_seed{seed}"; O.mkdir(parents=True, exist_ok=True)
    cnt = json.load(open(L / f"epvt/bias1_{K}/counts.json"))["per_domain"]; st = int(os.environ.get("P6LOC_STEPS", 100 * int(min(c / 26 for c in cnt.values())) + 1))
    sys.argv = ["train_epvt", f"--data_dir={L}/epvt/bias1_{K}/", "--steps", str(st), "--dataset", "SKIN", "--test_env", "0", "--algorithm",
                "DoPrompt_group_decompose", "--output_dir", str(O), "--hparams", '{"lr": 5e-6, "lr_classifier": 5e-5,"batch_size":26,"wd_classifier": 1e-5, "prompt_dim":10}',
                "--exp", "epvt", "--seed", str(seed)]
    so, se = sys.stdout, sys.stderr
    runpy.run_module("domainbed.scripts.train_epvt", run_name="__main__"); sys.stdout, sys.stderr = so, se
    c = RAM["best"]; alg = algorithms.get_algorithm_class(c["args"]["algorithm"])(c["model_input_shape"], c["model_num_classes"], 5, c["model_hparams"])
    alg.load_state_dict(c["model_dict"]); alg.cuda().eval(); df = pd.read_csv(TS / f"test_bias_1_{K}.csv"); out = {}
    for tag, disc in (("p", True), ("pc", False)):
        state["disc"] = disc; ds = datasets.MelanomaDataset(df=df, imfolder=""); Lg = []
        with torch.no_grad():
            for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=8): Lg.append(alg.predict(x.cuda(), domain=None).float().cpu())
        Lg = torch.cat(Lg).numpy(); out[tag] = Lg[:, 1] - Lg[:, 0]
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image": df.image, "label": df.label, "present": [z["present"][n] for n in df.image], "score": out["p"], "score_clean": out["pc"],
                  "variant": v, "seed": seed}).to_csv(RES / f"competitor_{v}_seed{seed}.csv.gz", index=False)
    from sklearn.metrics import roc_auc_score
    print("LOC_TEST", v, seed, round(roc_auc_score(df.label, out["p"]), 4), "clean", round(roc_auc_score(df.label, out["pc"]), 4), flush=True)


def v7l_feats():
    import armv7l
    X, pos = _cache(); z = pd.read_pickle(L / "location.pkl"); pr = sorted(n for n, p in z["present"].items() if p)
    M = [np.unpackbits(z["masks"][n])[:224 * 224].reshape(224, 224) for n in pr]
    for v in ("outside", "inside"):
        np.save(L / f"v7l_{v}.npy", armv7l.features([np.asarray(render(X, pos, z, n, v, True)) for n in pr], M).astype(np.float16)); print(v, len(pr), flush=True)
    pd.Series(pr).to_csv(L / "v7l_present_ids.csv", index=False, header=["image"]); print("P6LOC_V7L_FEATS_DONE", flush=True)


def v7l():
    """v7L vs EPVT in the location test (flag = disc present, the only training artifact flag added; Bissoto's 8 trap flags as on the
    own test). Clean features = p6_v7l feats (same cache, same U-Net). Crossed seed x image bootstrap vs EPVT's seeds; Holm over 2."""
    import armv7l
    from sklearn.metrics import roc_auc_score
    from wtss.replication_stats import paired_bootstrap, holm, beaten
    F0 = np.load("/workspace/data/p6_v7l/feats.npy"); c_ids = pd.read_csv("/workspace/data/p6_v7l/ids.csv").image.tolist(); cpos = {n: i for i, n in enumerate(c_ids)}
    pr = pd.read_csv(L / "v7l_present_ids.csv").image.tolist(); ppos = {n: i for i, n in enumerate(pr)}; z = pd.read_pickle(L / "location.pkl")
    sp = {s: pd.read_csv(TS / f"{s}_bias_1_{K}.csv") for s in ("train", "val", "test")}; y = {s: d.label.to_numpy().astype(int) for s, d in sp.items()}
    FL = ("dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches", "vasc"); rows, scores = [], []
    for v in ("outside", "inside"):
        Fd = np.load(L / f"v7l_{v}.npy")
        get = lambda names, disc: np.stack([Fd[ppos[n]] if disc and z["present"][n] else F0[cpos[n]] for n in names]).astype(np.float32)
        Xs = {s: get(sp[s].image, True) for s in sp}; Xs["clean"] = get(sp["test"].image, False)
        A = np.c_[[int(z["present"][n]) for n in sp["train"].image], (sp["train"][list(FL)] > 0.6).astype(int).to_numpy()]
        P, ch = armv7l.fit(Xs, {**y, "clean": y["test"]}, A)
        dec = np.log(P["test"][:, 1] + 1e-12) - np.log(P["test"][:, 0] + 1e-12); dcl = np.log(P["clean"][:, 1] + 1e-12) - np.log(P["clean"][:, 0] + 1e-12)
        nm = sp["test"].image.tolist(); scores.append(pd.DataFrame({"variant": v, "image": nm, "label": y["test"], "score": dec, "score_clean": dcl}))
        per = {}
        for f in sorted(RES.glob(f"competitor_{v}_seed*.csv.gz")):
            t = pd.read_csv(f).set_index("image").loc[nm]; per[int(f.stem.split("seed")[1].split(".")[0])] = (nm, y["test"], dec, t.score.to_numpy())
        r = paired_bootstrap(per, "auroc"); r.pop("seed_deltas", None)
        rows.append({"variant": v, "arm": "v7L", "C": ch["C"], "n_epvt_seeds": len(per), "clean_auroc_ours": float(roc_auc_score(y["test"], dcl)),
                     "clean_auroc_epvt": float(np.mean([roc_auc_score(y["test"], pd.read_csv(f).set_index("image").loc[nm].score_clean) for f in RES.glob(f"competitor_{v}_seed*.csv.gz")])), **r})
    R = pd.DataFrame(rows); R["p_holm"] = holm(R.p_boot_two_sided.tolist()); R["beaten"] = [bool(beaten(r, p)) for (_, r), p in zip(R.iterrows(), R.p_holm)]
    R.to_csv(RES / "v7l_comparison_location.csv", index=False); pd.concat(scores).to_csv(RES / "v7l_location_scores.csv.gz", index=False)
    print(R[["variant", "ours_mean", "theirs_mean", "delta", "ci95_lo", "ci95_hi", "p_holm", "beaten", "clean_auroc_ours", "clean_auroc_epvt", "n_epvt_seeds"]].round(4).to_string(), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"build": build, "v7l_feats": v7l_feats, "v7l": v7l}.get(a[0], lambda: competitor(a[1], int(a[2])))()

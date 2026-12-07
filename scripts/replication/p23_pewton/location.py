"""Thesis location test inside Pewton et al.'s own environment (their split, images, InceptionResNetV2 realistic-DCA pipeline),
mirroring scripts/replication/p16_cbdebug/location.py.
Artifact: filled black disc, diameter 27 px (0.12 x 224), placed per image by wtss.synthetic.find_best_placements_for_mask on the
image's lesion mask (shared U-Net): outside = box overlap <= 0.02, inside = >= 0.95; only images where both are feasible.
Presence (wtss.synthetic.presence_vector, seed 0; positive class = melanoma): train = train_corr (disc on 90 % of melanoma,
10 % of other); val and test = test_rev (10 % / 90 %); plus the clean test (no disc). The test images are Pewton's real-DCA
test images. Competitor = their realistic-DCA model (train.py recipe; their synthetic DCA applied on top of the disc to every
train / val image, same mask assignment as build_sets.py), 5 seeds per variant. Arms b, c, ROI masking alone, ERM as arms.py
(artifact flag for mask_cmc = disc present). Primary metric: reversed-test AUROC; accuracy, macro-F1; clean AUROC beside.
Discs are drawn on the fly (no image copies on disk).

    python scripts/replication/p23_pewton/location.py build | competitor <variant> <seed> | feats | heads
"""
import json, os, random, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts/round8")]
W = Path("/workspace/data/p23_pewton"); L = W / "location"; RES = ROOT / "results/replication/pewton/location"
DIAM = 27; VARIANTS = ("outside", "inside")


def build():
    from arms import table, masks
    from wtss.synthetic import find_best_placements_for_mask, presence_vector
    L.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    T = table(); T = T[T.dca == 0].drop_duplicates(["img_name", "part"]).reset_index(drop=True); M = masks(T)
    place, ok = {}, []
    for n in T.img_name.unique():
        p = find_best_placements_for_mask(M[n], n, [0.0, 1.0], DIAM, DIAM)
        place[n] = {"outside": (p["0.00"]["x"], p["0.00"]["y"]), "inside": (p["1.00"]["x"], p["1.00"]["y"])}
        if p["0.00"]["achieved"] <= 0.02 and p["1.00"]["achieved"] >= 0.95: ok.append(n)
    T = T[T.img_name.isin(set(ok))].reset_index(drop=True)
    T["present"] = False
    for s, env in (("train", "train_corr"), ("val", "test_rev"), ("test", "test_rev")):
        m = T.part == s; T.loc[m, "present"] = presence_vector(T.img_name[m].tolist(), T.y[m].tolist(), 0, env)
    # their synthetic-DCA mask per train / val image (same draw as build_sets.py)
    masks_dca = sorted((W / "dca_masks" / "train" / "mel").glob("*.png"))
    D = pd.read_csv(W / "all_splits.csv"); D = D[D.csv.str.startswith(("train", "val"))]
    have = {p.name for p in (W / "img224").iterdir()}; random.seed(72); dmask = {}
    for n in [n for n in D.img_name if n in have]:
        dmask[n] = str(masks_dca[random.randrange(len(masks_dca))])
    T["dca_mask"] = T.img_name.map(dmask)
    pd.to_pickle({"T": T, "place": place}, L / "location.pkl")
    S = {s: {"n": int((T.part == s).sum()), "disc_on_mel": float(T[(T.part == s) & (T.y == 1)].present.mean()),
             "disc_on_oth": float(T[(T.part == s) & (T.y == 0)].present.mean())} for s in ("train", "val", "test")}
    S["feasible_images"] = len(ok); json.dump(S, open(RES / "location_data_summary.json", "w"), indent=1); print(json.dumps(S), flush=True)


def render(path, xy, present, dca_mask=None):
    im = Image.open(path).convert("RGB")
    if present:
        d = ImageDraw.Draw(im); x, y = xy; d.ellipse([x, y, x + DIAM - 1, y + DIAM - 1], fill=(0, 0, 0))
    a = np.asarray(im)
    if dca_mask is not None:
        import dca
        m = np.asarray(Image.open(dca_mask)); a = dca.augment_dca(a, np.repeat(m[..., None], 3, -1), blur_type="erode")
    return a


def competitor(v, seed):
    """Their realistic-DCA model (train.py recipe) on the location data."""
    import time, torch, torch.nn as nn, timm
    from train import keras_init, metrics
    z = pd.read_pickle(L / "location.pkl"); T, place = z["T"], z["place"]

    class DS(torch.utils.data.Dataset):
        def __init__(self, df, dca_on, present=True):
            self.r = df.reset_index(drop=True); self.dca_on, self.pr = dca_on, present
        def __len__(self): return len(self.r)
        def __getitem__(self, k):
            r = self.r.iloc[k]
            a = render(W / "img224" / r.img_name, place[r.img_name][v], bool(r.present) and self.pr, r.dca_mask if self.dca_on else None)
            return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1), int(1 - r.y)    # their classes: mel = 0
    @torch.no_grad()
    def predict(model, ds):
        model.eval(); out = []
        for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, num_workers=6):
            with torch.autocast("cuda", dtype=torch.bfloat16): out.append(torch.softmax(model(x.cuda()).float(), 1)[:, 0].cpu())
        return torch.cat(out).numpy()

    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = (T[T.part == s] for s in ("train", "val", "test"))
    model = timm.create_model("inception_resnet_v2", pretrained=False, num_classes=2); keras_init(model); model = model.cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.0); g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(DS(tr, True), batch_size=64, shuffle=True, num_workers=6, generator=g, persistent_workers=True)
    best, wait, t0 = -1, 0, time.time()
    for ep in range(200):
        model.train()
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16): loss = nn.functional.cross_entropy(model(x.cuda()), y.cuda())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        m = metrics(va.y.to_numpy(), predict(model, DS(va, True)))
        print(f"loc {v} s{seed} ep {ep} val_acc {m['acc']:.4f} val_auc {m['auc']:.4f} {time.time() - t0:.0f}s", flush=True)
        if m["acc"] > best: best, wait, state = m["acc"], 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 10: break
    model.load_state_dict(state)
    result_dir = RES
    if folder := os.environ.get("WTSS_P23_REBUILT"):
        from same_encoder import store_checkpoint
        result_dir = Path(folder)
        store_checkpoint(model, result_dir, f"{v}_seed{seed}")
    result_dir.mkdir(parents=True, exist_ok=True)
    p = predict(model, DS(te, False)); pc = predict(model, DS(te, False, present=False))
    pd.DataFrame({"img_name": te.img_name, "csv": te.csv, "y": te.y, "present": te.present, "p_mel": p, "p_mel_clean": pc,
                  "variant": v, "seed": seed}).to_csv(result_dir / f"competitor_{v}_seed{seed}.csv.gz", index=False)
    print("LOC_TEST", v, seed, json.dumps({k: round(x, 4) for k, x in metrics(te.y.to_numpy(), p).items()}), flush=True)


def feats():
    from arms import masks
    from wtss.umte import UMtE
    z = pd.read_pickle(L / "location.pkl"); T, place = z["T"], z["place"]; M = masks(T)
    um = UMtE("dino518", device="cuda", seed=0, batch_size=32); out = {}
    for v in VARIANTS:
        for view in ("masked", "plain", "insert"):
            sel = T if view != "insert" else T[T.part == "train"]; F = []
            for k in range(0, len(sel), 256):
                b = sel.iloc[k:k + 256]
                ims = [Image.fromarray(render(W / "img224" / n, place[n][v], bool(p))) for n, p in zip(b.img_name, b.present)]
                rr = [M[n] for n in b.img_name] if view != "plain" else None
                F.append(um.masked_features(ims, rr, insert=view == "insert", keys=[f"p23loc|{n}" for n in b.img_name]))
            out[f"{view}_{v}"] = np.concatenate(F); print(v, view, out[f"{view}_{v}"].shape, flush=True)
    te = T[T.part == "test"]
    for view in ("masked", "plain"):
        F = []
        for k in range(0, len(te), 256):
            b = te.iloc[k:k + 256]; ims = [Image.open(W / "img224" / n).convert("RGB") for n in b.img_name]
            F.append(um.masked_features(ims, [M[n] for n in b.img_name] if view == "masked" else None))
        out[f"{view}_clean"] = np.concatenate(F)
    np.savez(L / "dino518_loc.npz", **out); print("LOC_FEATS_DONE", flush=True)


def heads():
    from sklearn.metrics import roc_auc_score
    from arms import select
    from wtss.methods.insertion import fit_difference_subspace
    from wtss.replication_stats import paired_bootstrap, holm
    z = pd.read_pickle(L / "location.pkl"); T = z["T"]; Fz = np.load(L / "dino518_loc.npz")
    idx = {s: np.flatnonzero((T.part == s).to_numpy()) for s in ("train", "val", "test")}
    y = {s: T.y.to_numpy()[idx[s]] for s in idx}; A = T.present.to_numpy().astype(int)[idx["train"]]
    te = T.iloc[idx["test"]].reset_index(drop=True); rows, scores = [], []
    for v in VARIANTS:
        sub = lambda F: {s: F[idx[s]] for s in idx}
        Xm, Xp = sub(Fz[f"masked_{v}"]), sub(Fz[f"plain_{v}"])
        er = fit_difference_subspace(Xm["train"], Fz[f"insert_{v}"], energy=0.90, max_k=64, seed=0)
        arms = {"b_dino518_mask_cmc": (Xm, ("pooled", "per_class"), Fz["masked_clean"]),
                "mask_alone_dino518": (Xm, (None,), Fz["masked_clean"]),
                "erm_dino518": (Xp, (None,), Fz["plain_clean"]),
                "c_umte": ({s: er(x) for s, x in Xm.items()}, (None,), er(Fz["masked_clean"]))}
        theirs = {s: pd.read_csv(RES / f"competitor_{v}_seed{s}.csv.gz").set_index("img_name").loc[te.img_name] for s in range(5)}
        for name, (Xs, modes, Xclean) in arms.items():
            Xs = {**Xs, "test_clean": Xclean}
            vv, mode, C, dec = select({k: Xs[k] for k in ("train", "val", "test")}, y, A, modes)
            # refit the selected head to score the clean test once
            import candidates as CA
            from sklearn.linear_model import LogisticRegression
            if mode != "none":
                Q = CA.cmc_directions(Xs["train"], y["train"], A, mode); q, rr = np.linalg.qr(Q)
                P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())])
            else:
                P = lambda X: X
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=0).fit(P(Xs["train"]), y["train"])
            dclean = clf.decision_function(P(Xclean))
            scores.append(te[["img_name", "y", "present"]].assign(variant=v, method=name, score=dec, score_clean=dclean))
            S = {s: (te.img_name.tolist(), te.y.to_numpy(), dec, th.p_mel.to_numpy()) for s, th in theirs.items()}
            r = {"variant": v, "arm": name, "mode": mode, "C": C, "val_auroc": vv,
                 "clean_auroc_ours": float(roc_auc_score(te.y, dclean)),
                 "clean_auroc_theirs": float(np.mean([roc_auc_score(th.y, th.p_mel_clean) for th in theirs.values()]))}
            for metric in ("auroc", "accuracy", "macro_f1"):
                Sm = S if metric == "auroc" else {s: (a, b, np.c_[-c, c], np.c_[1 - d, d]) for s, (a, b, c, d) in S.items()}
                bt = paired_bootstrap(Sm, metric)
                r.update({f"{metric}_ours": bt["ours_mean"], f"{metric}_theirs": bt["theirs_mean"], f"{metric}_diff": bt["delta"],
                          f"{metric}_lo": bt["ci95_lo"], f"{metric}_hi": bt["ci95_hi"], f"{metric}_p": bt["p_boot_two_sided"]})
            rows.append(r)
    R = pd.DataFrame(rows)
    for v in VARIANTS:
        for metric in ("auroc", "accuracy", "macro_f1"):
            m = (R.variant == v) & R.arm.isin(["b_dino518_mask_cmc", "c_umte"]); R.loc[m, f"{metric}_p_holm"] = holm(R.loc[m, f"{metric}_p"].tolist())
    R.to_csv(RES / "comparison_location.csv", index=False); pd.concat(scores).to_csv(RES / "arms_location_scores.csv.gz", index=False)
    pd.set_option("display.width", 250)
    print(R[["variant", "arm", "auroc_ours", "auroc_theirs", "auroc_diff", "auroc_lo", "auroc_p_holm", "accuracy_diff", "accuracy_lo",
             "accuracy_p_holm", "clean_auroc_ours", "clean_auroc_theirs"]].round(3).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    {"build": build, "feats": feats, "heads": heads}.get(a[0], lambda: competitor(a[1], int(a[2])))()

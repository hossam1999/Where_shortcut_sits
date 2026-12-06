"""Arm v7L (scripts/replication/arm_v3/armv7l.py; recipe frozen on PanDerm validation) on P6 EPVT's own test: Bissoto's ISIC 2019
trap sets, split 1, bias 1 and 0.9 (`/workspace/third_party/bissoto_ag/trap_sets`, artifact-generalization-skin @ 54b20fb);
fit on train_bias_<b>_1, choices on val_bias_<b>_1, test_bias_<b>_1 scored once; binary melanoma AUROC. Images: the local ISIC
2019 224 x 224 cache (p15_apdg/isic/x224.npy, their Resize((224, 224))); lesion ROI = shared lesion U-Net; artifact flags =
Bissoto's flags binarised > 0.6 (as p6_arms.py, A41). Comparison as p6_arms.compare: crossed seed x image bootstrap vs our EPVT
run (5 seeds; results/replication/epvt/arms/scores_test_bias1_0.9.csv.gz); Holm over the 8 A39 comparisons + v7L's 2.
    python scripts/replication/p6_v7l.py feats | own"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3")]
TS = Path("/workspace/third_party/bissoto_ag/trap_sets"); W = Path("/workspace/data/p6_v7l"); W.mkdir(exist_ok=True)
RES = ROOT / "results/replication/epvt/arms"; FLAGS = ("dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches", "vasc")
BIASES = ("1", "0.9")


def splits(b):
    return {s: pd.read_csv(TS / f"{s}_bias_{b}_1.csv") for s in ("train", "val", "test")}


def feats():
    import cv2, torch, torch.nn.functional as F, segmentation_models_pytorch as smp, armv7l
    ix = pd.read_csv("/workspace/data/p15_apdg/isic/index.csv"); pos = {n: i for i, n in enumerate(ix.image)}
    X = np.load("/workspace/data/p15_apdg/isic/x224.npy", mmap_mode="r")
    ids = sorted({n for b in BIASES for d in splits(b).values() for n in d.image.astype(str).str.extract(r"(ISIC_\d+)")[0]})
    A = np.stack([X[pos[n]] for n in ids])
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda(); M = []
    with torch.no_grad():
        for i in range(0, len(A), 64):
            x = (F.interpolate(torch.from_numpy(A[i:i + 64]).cuda().permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
            for m in (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8):
                k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
                if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                M.append(m if m.sum() else np.ones_like(m))
    del net; torch.cuda.empty_cache(); print("masks", len(M), flush=True)
    np.save(W / "feats.npy", armv7l.features(A, M).astype(np.float16)); pd.Series(ids).to_csv(W / "ids.csv", index=False, header=["image"])
    print("P6_FEATS_DONE", len(ids), flush=True)


def own():
    import armv7l
    from sklearn.metrics import roc_auc_score
    from wtss.replication_stats import paired_bootstrap, holm, beaten
    F = np.load(W / "feats.npy").astype(np.float32); ids = pd.read_csv(W / "ids.csv").image.tolist(); pos = {n: i for i, n in enumerate(ids)}
    S = pd.read_csv(RES / "scores_test_bias1_0.9.csv.gz")
    old = pd.read_csv(RES / "comparison_bias1_0.9.csv"); rows, scores = [], []
    for b in BIASES:
        sp = splits(b); nm = {s: d.image.astype(str).str.extract(r"(ISIC_\d+)")[0].tolist() for s, d in sp.items()}
        y = {s: sp[s].label.to_numpy().astype(int) for s in sp}; A = (sp["train"][list(FLAGS)] > 0.6).astype(int).to_numpy()
        P, ch = armv7l.fit({s: F[[pos[n] for n in nm[s]]] for s in sp}, y, A)
        dec = np.log(P["test"][:, 1] + 1e-12) - np.log(P["test"][:, 0] + 1e-12)
        scores.append(pd.DataFrame({"bias": float(b), "method": "v7L", "image": nm["test"], "label": y["test"], "score": dec}))
        x = S[(S.bias == float(b)) & (S.method == "EPVT")]; per = {}
        for sd in range(5):
            e = x[x.seed == sd].set_index("image").loc[nm["test"]]; assert (e.label.to_numpy() == y["test"]).all()
            per[sd] = (nm["test"], y["test"], dec, e.score.to_numpy())
        r = paired_bootstrap(per, "auroc"); r.pop("seed_deltas", None)
        rows.append({"bias": float(b), "arm": "v7L", "C": ch["C"], "eraser": ch["eraser"], "flags_used": ",".join(FLAGS[j] for j in ch["flags_used"]),
                     "test_auroc": float(roc_auc_score(y["test"], dec)), **r}); print(rows[-1], flush=True)
    R = pd.DataFrame(rows); ph = holm(old.p_boot_two_sided.tolist() + R.p_boot_two_sided.tolist())[-len(R):]
    R["p_holm_over_A39_8_plus_v7L"] = ph; R["beaten"] = [bool(beaten(r, p)) for (_, r), p in zip(R.iterrows(), ph)]
    R.to_csv(RES / "v7l_comparison.csv", index=False); pd.concat(scores).to_csv(RES / "v7l_scores_test.csv.gz", index=False)
    print(R[["bias", "test_auroc", "ours_mean", "theirs_mean", "delta", "ci95_lo", "ci95_hi", "p_boot_two_sided", "p_holm_over_A39_8_plus_v7L", "beaten"]].round(4).to_string(), flush=True)


if __name__ == "__main__":
    {"feats": feats, "own": own}[sys.argv[1]]()

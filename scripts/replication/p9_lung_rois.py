"""P9 (SilverLining, A47/A49) lung ROIs: TorchXRayVision PSPNet (chestx_det) on PneumoniaMNIST's 224-px images (the largest
release; upsampled to 512 px as in P1, `p1_location_prep.py`), p > 0.5, back to 224 px (nearest). Left and right lung kept
separately (the location variant draws each letter at one lung's centroid). Also writes the 40-image visual check (contact
sheet with the mask outline) under $WTSS_DATA (X-ray pixels are never committed) and a small summary under results/.

    python scripts/replication/p9_lung_rois.py
Output: $WTSS_DATA/replication/silverlining/lung_roi224.npz  (keys <split>_left, <split>_right: uint8 [n, 224, 224])
        $WTSS_DATA/replication/silverlining/lung_roi_contact_sheet.png
        results/replication/silverlining/lung_roi_summary.json
"""
import json, os
from pathlib import Path
import cv2, numpy as np, torch

D = Path(os.environ.get("WTSS_DATA", "/workspace/data"))
NPZ = D / "medmnist" / "pneumoniamnist_224.npz"
OUT = D / "replication" / "silverlining"; OUT.mkdir(parents=True, exist_ok=True)
RES = Path(__file__).resolve().parents[2] / "results" / "replication" / "silverlining"; RES.mkdir(parents=True, exist_ok=True)


def main():
    import torchxrayvision as xrv
    d = np.load(NPZ)
    m = xrv.baseline_models.chestx_det.PSPNet().eval().cuda()
    li, ri = m.targets.index("Left Lung"), m.targets.index("Right Lung")
    out, summ = {}, {}
    with torch.inference_mode():
        for s in ("train", "val", "test"):
            imgs = d[f"{s}_images"]; n = len(imgs)
            L = np.zeros((n, 224, 224), np.uint8); R = np.zeros_like(L)
            for k in range(0, n, 32):
                g = np.stack([cv2.resize(a, (512, 512), interpolation=cv2.INTER_LINEAR) for a in imgs[k:k + 32]])
                x = torch.from_numpy(g.astype(np.float32) / 255 * 2048 - 1024)[:, None].cuda()
                p = torch.sigmoid(m(x))
                for j, (pl, pr) in enumerate(zip((p[:, li] > 0.5).cpu().numpy(), (p[:, ri] > 0.5).cpu().numpy())):
                    L[k + j] = cv2.resize(pl.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)
                    R[k + j] = cv2.resize(pr.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)
            out[f"{s}_left"], out[f"{s}_right"] = L, R
            u = np.maximum(L, R)
            # PSPNet "Left Lung" is the patient's left = image right in a PA film; record where each lung's centroid lies
            cxL = [np.nonzero(a)[1].mean() if a.any() else np.nan for a in L]
            cxR = [np.nonzero(a)[1].mean() if a.any() else np.nan for a in R]
            summ[s] = {"n": n, "roi_fraction_mean": float(u.mean()), "empty_union": int((u.reshape(n, -1).sum(1) == 0).sum()),
                       "empty_left": int((L.reshape(n, -1).sum(1) == 0).sum()), "empty_right": int((R.reshape(n, -1).sum(1) == 0).sum()),
                       "left_lung_centroid_x_mean": float(np.nanmean(cxL)), "right_lung_centroid_x_mean": float(np.nanmean(cxR))}
            print(s, summ[s], flush=True)
    np.savez_compressed(OUT / "lung_roi224.npz", **out)
    # visual check: 40 images (10 per split x class where available; fixed seed), mask outline in red
    rng = np.random.RandomState(20261129); tiles, picked = [], []
    for s, k in (("train", 12), ("val", 8), ("test", 20)):
        y = d[f"{s}_labels"].ravel()
        for c in (0, 1):
            idx = rng.choice(np.nonzero(y == c)[0], k // 2, replace=False)
            for i in idx:
                g = cv2.cvtColor(d[f"{s}_images"][i], cv2.COLOR_GRAY2BGR)
                u = np.maximum(out[f"{s}_left"][i], out[f"{s}_right"][i])
                cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(g, cs, -1, (0, 0, 255), 1)
                cv2.putText(g, f"{s} {i} y={c}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
                tiles.append(g); picked.append(f"{s}/{int(i)}")
    rows = [np.hstack(tiles[r * 8:(r + 1) * 8]) for r in range(5)]
    cv2.imwrite(str(OUT / "lung_roi_contact_sheet.png"), np.vstack(rows))
    summ["contact_sheet_images"] = picked
    (RES / "lung_roi_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

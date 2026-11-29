"""P9 primary lung ROI (A51): a fixed population TEMPLATE = pixel-wise mean of the PSPNet lung masks (left ∪ right, from
p9_lung_rois.py) over the NORMAL (class 0) training images of PneumoniaMNIST, thresholded at 0.5, dilated by 3 % of the image
side (round(0.03 x 224) = 7 px, elliptical structuring element of diameter 15). The same region for every image.
Location-variant letter centroids (A51): the centroids of the template's two lungs = the two connected components of the
thresholded mean before dilation, image-left ("R", class 0) and image-right ("L", class 1); the same two points for every image.

    python scripts/replication/p9_lung_template.py
Output: $WTSS_DATA/replication/silverlining/lung_template224.npz (template, mean, centroids), lung_template.png (not committed),
        $WTSS_DATA/replication/silverlining/loc_centroids.npz (template centroids for every image, the format location_variant.patch
        reads), results/replication/silverlining/lung_template_summary.json and lung_template.png (a mask, no X-ray pixels)
"""
import json, os
from pathlib import Path
import cv2, numpy as np

D = Path(os.environ.get("WTSS_DATA", "/workspace/data")); SL = D / "replication" / "silverlining"
RES = Path(__file__).resolve().parents[2] / "results" / "replication" / "silverlining"
S = 224


def main():
    z = np.load(SL / "lung_roi224.npz"); y = np.load(D / "medmnist" / "pneumoniamnist_224.npz")["train_labels"].ravel()
    u = np.maximum(z["train_left"], z["train_right"]).astype(np.float64)[y == 0]
    mean = u.mean(0); core = (mean >= 0.5).astype(np.uint8)
    r = int(round(0.03 * S)); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    tmpl = cv2.dilate(core, k)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, connectivity=8)
    comps = sorted([(stats[i, cv2.CC_STAT_AREA], tuple(cent[i])) for i in range(1, n)], reverse=True)
    assert len(comps) >= 2, comps
    (a1, c1), (a2, c2) = comps[:2]
    left, right = sorted([c1, c2])                     # image-left (patient's right) first
    summ = {"n_normal_train_images": int(len(u)), "n_normal_train_empty_masks": int((u.reshape(len(u), -1).sum(1) == 0).sum()),
            "threshold": 0.5, "dilation_px": r, "core_area_fraction": float(core.mean()), "template_area_fraction": float(tmpl.mean()),
            "core_components": int(n - 1), "core_component_areas_px": [int(c[0]) for c in comps],
            "template_components": int(cv2.connectedComponents(tmpl, connectivity=8)[0] - 1),
            "centroid_R_image_left_xy": [float(v) for v in left], "centroid_L_image_right_xy": [float(v) for v in right]}
    np.savez(SL / "lung_template224.npz", template=tmpl, core=core, mean=mean.astype(np.float32),
             centroid_R=np.array(left), centroid_L=np.array(right))
    cen = {}
    for s in ("train", "val", "test"):
        m = len(z[f"{s}_left"])
        cen[f"{s}_R"], cen[f"{s}_L"] = np.tile(np.array(left), (m, 1)), np.tile(np.array(right), (m, 1))
    np.savez(SL / "loc_centroids.npz", **cen)
    # figure: mean map (grey), template outline (red), core outline (yellow), centroids (cyan)
    img = cv2.cvtColor((mean * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for m, col in ((tmpl, (0, 0, 255)), (core, (0, 255, 255))):
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, col, 1)
    for c, t in ((left, "R"), (right, "L")):
        cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 3, (255, 255, 0), -1)
        cv2.putText(img, t, (int(c[0]) + 5, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    img = cv2.resize(img, (448, 448), interpolation=cv2.INTER_NEAREST)
    RES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RES / "lung_template.png"), img); cv2.imwrite(str(SL / "lung_template.png"), img)
    (RES / "lung_template_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

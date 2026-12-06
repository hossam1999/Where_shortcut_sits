"""Arm v7L: armv7 features ([lesion-masked || ring_zoom], PanDerm last-4 CLS+mean, D4) with the artifact eraser changed from
mask_cmc to within-class LEACE (armv4.leace; Belrose et al., NeurIPS 2023) — chosen 2026-12-06 AFTER v7 failed CBDebug's
location test (disclosed). Head: class-balanced logistic regression, C on validation by mean(W-F1, BACC, AUROC)."""
import armv4
from armv7 import features  # noqa: F401


def fit(X, y, A=None):
    return armv4.fit(X, y, A, view="plain_masked", eraser="leace")   # 'plain_masked' = all 4096 columns here

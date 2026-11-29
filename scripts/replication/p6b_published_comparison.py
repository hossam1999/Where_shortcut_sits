"""P6b / A50: descriptive comparison of our arms with PLDG's PUBLISHED trap-set values (PLDG is not reproduced; no verdict).

Inputs (committed, unchanged): results/replication/epvt/arms/scores_test_bias1_0.9.csv.gz (per-image test scores of arms a-d and
of our ERM / EPVT runs, Bissoto ISIC 2019 trap sets, split 1, bias 1 and 0.9).
Published values (A44 / A50, derived from PLDG Fig. 8 + the digitised ERM curve): bias 1 0.714, bias 0.9 0.786 (+-~0.005).
Per arm and bias: test AUROC (mean over the arm's runs: arm a = one head per EPVT seed 0-4; arms b, c, d = one run each, their
copies under seeds 0-4 are identical and counted once), 95 % image-bootstrap CI (10,000 replicates, one Poisson(1) weight per
test image shared by the runs; runs fixed, not resampled), the difference from the published value and whether the CI lies
above it. Our ERM and EPVT (5 seeds) are listed beside as context (benchmark check: ERM vs PLDG's reprinted ERM curve).

    python scripts/replication/p6b_published_comparison.py
Output: results/replication/pldg/published_comparison.{csv,md}
"""
from pathlib import Path
import numpy as np, pandas as pd
from wtss.stats import _WeightedAUC, _ci, binary_auc

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/replication/epvt/arms/scores_test_bias1_0.9.csv.gz"
OUT = ROOT / "results/replication/pldg"; OUT.mkdir(parents=True, exist_ok=True)
PUBLISHED = {1.0: 0.714, 0.9: 0.786}
ERM_CURVE = {1.0: 0.653, 0.9: 0.762}          # digitised ERM curve PLDG reprints (third_party/epvt/SOURCE.md)
ROWS = [("a_epvt_mask_cmc", "a: mask_cmc on EPVT's features (labelled)"), ("b_dino518_mask_cmc", "b: DINOv2 + mask_cmc (labelled)"),
        ("c_umte", "c: U-MtE (label-free; information-matched, A45)"), ("d_effb0_mask_cmc", "d: EfficientNet-B0 + mask_cmc (labelled)"),
        ("EPVT", "our EPVT (context)"), ("ERM", "our ERM (context)")]
N_BOOT, SEED, CHUNK = 10000, 20261129, 250


def main():
    d = pd.read_csv(SRC)
    rows = []
    for bias in (1.0, 0.9):
        db = d[d.bias == bias]
        ids = sorted(db.image.unique()); pos = {k: j for j, k in enumerate(ids)}
        rng = np.random.default_rng(SEED)
        Ws = [rng.poisson(1.0, size=(min(CHUNK, N_BOOT - b0), len(ids))).astype(np.float64) for b0 in range(0, N_BOOT, CHUNK)]
        for m, label in ROWS:
            g = db[db.method == m]
            runs = []
            for s, gs in g.groupby("seed"):
                gs = gs.sort_values("image")
                if any(np.array_equal(gs.score.values, r[2]) for r in runs):
                    continue                                    # arms b, c, d: identical copies under every seed
                runs.append((np.array([pos[i] for i in gs.image]), gs.label.values.astype(int), gs.score.values.astype(float)))
            point = float(np.mean([binary_auc(y, s) for _, y, s in runs]))
            fs = [(idx, _WeightedAUC(y, s)) for idx, y, s in runs]
            arr = np.concatenate([np.mean([f(W[:, idx]) for idx, f in fs], 0) for W in Ws])
            arr = arr[np.isfinite(arr)]
            lo, hi = _ci(arr)
            pub = PUBLISHED[bias]
            rows.append({"bias": bias, "method": m, "label": label, "n_runs": len(runs), "n_test_images": len(ids),
                         "auroc": point, "ci95_lo": lo, "ci95_hi": hi, "published_pldg": pub, "diff_vs_published": point - pub,
                         "diff_ci95_lo": lo - pub, "diff_ci95_hi": hi - pub, "ci_above_published": bool(lo > pub),
                         "n_boot_valid": int(len(arr))})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "published_comparison.csv", index=False, float_format="%.6f")
    L = ["# P6b — our arms vs PLDG's **published** trap-set values (A50; descriptive)", "",
         "**PLDG: published value, not reproduced** (P6b runs deferred, A50). Published values derived from PLDG Fig. 8 (bias 1 "
         "0.714, bias 0.9 0.786; ±≈0.005 digitisation). **No verdict (\"beaten\") is claimed.** Arm c (U-MtE) is the "
         "information-matched comparison (label-free like PLDG, A45); arms a, b, d use artifact labels at training time, which "
         "PLDG does not use.", "",
         f"Per-image scores: `{SRC.relative_to(ROOT)}` (unchanged). AUROC = mean over the arm's runs (arm a: 5 heads, one per EPVT "
         "seed; b, c, d: one run). 95 % CI: image bootstrap, 10,000 replicates, one Poisson(1) weight per test image shared by the "
         "runs, runs fixed. `scripts/replication/p6b_published_comparison.py`.", "",
         f"Benchmark check (A50): our ERM vs the ERM curve PLDG reprints — bias 1 "
         f"{r[(r.bias == 1.0) & (r.method == 'ERM')].auroc.iloc[0]:.3f} vs {ERM_CURVE[1.0]}, bias 0.9 "
         f"{r[(r.bias == 0.9) & (r.method == 'ERM')].auroc.iloc[0]:.3f} vs {ERM_CURVE[0.9]}.", ""]
    for bias in (1.0, 0.9):
        L += [f"## Bias {bias:g} (test_bias_{bias:g}_1, {int(r[r.bias == bias].n_test_images.iloc[0]):,} images; PLDG published "
              f"{PUBLISHED[bias]})", "", "| method | runs | test AUROC [95 % CI] | − published [95 % CI] | CI above published? |",
              "|---|---|---|---|---|"]
        for _, x in r[r.bias == bias].iterrows():
            L.append(f"| {x.label} | {x.n_runs} | {x.auroc:.3f} [{x.ci95_lo:.3f}, {x.ci95_hi:.3f}] | {x.diff_vs_published:+.3f} "
                     f"[{x.diff_ci95_lo:+.3f}, {x.diff_ci95_hi:+.3f}] | {'yes' if x.ci_above_published else 'no'} |")
        L.append("")
    L.append("The CI covers test-image sampling only; it does not include the ±≈0.005 digitisation uncertainty of the published "
             "value, PLDG's own seed spread, or (for arms b, c, d) training-seed variance.")
    (OUT / "published_comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

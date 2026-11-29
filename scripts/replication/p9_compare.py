"""P9 (SilverLining; A47, A49, A51) comparison: each arm vs the best SilverLining variant of that setting (highest 3-seed mean
clean-validation AUROC, A51 (1); from gate_<setting>.json), on the counter-shortcut-half AUROC of test_counter (A49).
Crossed seed x image bootstrap (wtss.replication_stats.paired_bootstrap; 10,000 replicates; one Poisson(1) weight per test
image shared by seeds and both methods): arm a (one head per seed) paired seed by seed with the variant; arms b, c, d (one run)
paired with every seed. Holm over all arm x setting comparisons of the settings that passed their gate (verdict family);
"beaten" = section 2 (higher mean, 95 % CI above 0, Holm-adjusted p < 0.05). Holm-adjusted CIs as p6_holm_ci.py (step-down
levels). A setting that failed its gate is reported as second-tier (descriptive), outside the family. Primary ROI = template
(arms files without suffix); the per-image secondary (`--roi perimage`) is reported, no verdict.

    python scripts/replication/p9_compare.py [--roi template|perimage]
Output: results/replication/silverlining/comparison[_pi].{csv,md}
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "replication")]
from wtss.replication_stats import paired_bootstrap, holm, beaten, _metric


# = p6_holm_ci.replicates (that script runs its P6 analysis at import, so the function is copied unchanged)
def replicates(seeds, n_boot=10000, seed=20260918, chunk=250):   # = paired_bootstrap's loop, returning the replicates
    rng = np.random.default_rng(seed)
    ids = sorted({str(i) for v in seeds.values() for i in v[0]}); pos = {k: j for j, k in enumerate(ids)}
    clusters = sorted(seeds); prep = {}
    for c in clusters:
        im, y, a, b = seeds[c]; fa, _ = _metric("auroc", y, a); fb, _ = _metric("auroc", y, b)
        prep[c] = (np.array([pos[str(i)] for i in im]), fa, fb)
    out = []
    for b0 in range(0, n_boot, chunk):
        B = min(chunk, n_boot - b0); W = rng.poisson(1.0, size=(B, len(ids))).astype(np.float64)
        cw = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=B).astype(float)
        vals = np.zeros((B, len(clusters)))
        for k, c in enumerate(clusters):
            idx, fa, fb = prep[c]; vals[:, k] = fa(W[:, idx]) - fb(W[:, idx])
        ok = ~np.isnan(vals)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(ok, vals, 0).__mul__(cw).sum(1) / np.where(ok, cw, 0).sum(1))
    arr = np.concatenate(out); return arr[np.isfinite(arr)]

RES = ROOT / "results/replication/silverlining"
SETTINGS = ("pnu_spatial", "pnu_spectral", "pnu_both")
ARMS = [("a_slvr_mask_cmc", "a: mask_cmc on the best variant's classifier"), ("b_dino518_mask_cmc", "b: DINOv2 + mask_cmc"),
        ("c_umte", "c: U-MtE (label-free; information-matched)"), ("d_effb0_mask_cmc", "d: EfficientNet-B0 + mask_cmc")]


def main(roi):
    sfx = "" if roi == "template" else "_pi"
    rows, reps = [], {}
    for st in SETTINGS:
        gf = RES / f"gate_{st}.json"
        if not gf.exists():
            continue
        g = json.loads(gf.read_text()); best = g["best_variant_by_validation"]
        th = pd.read_csv(RES / "runs" / f"scores_{st}.csv.gz")
        th = th[(th.method == best) & (th.split == "test_counter") & (th.bias_label != 0)]
        ar = pd.read_csv(RES / "arms" / f"scores_{st}{sfx}.csv.gz"); ar = ar[ar.bias_label != 0]
        for arm, label in ARMS:
            a = ar[ar.method == arm]
            if a.empty:
                continue
            per = {}
            for s in (10, 11, 12):
                t = th[th.seed == s].set_index("img_idx").sort_index()
                aa = (a[a.seed.astype(str) == str(s)] if arm == "a_slvr_mask_cmc" else a).set_index("img_idx").loc[t.index]
                assert (aa.label.values == t.label.values).all()
                per[s] = (t.index.astype(str).tolist(), t.label.values, aa.score.values, t.score.values)
            r = paired_bootstrap(per, "auroc")
            key = (st, arm); reps[key] = per
            rows.append({"setting": st, "gate_passed": bool(g["passes_0.05"]), "best_variant": best, "arm": arm, "label": label,
                         "n_images": len(per[10][0]), **{k: r[k] for k in ("ours_mean", "theirs_mean", "delta", "ci95_lo", "ci95_hi", "p_boot_two_sided")},
                         "seed_deltas": json.dumps([round(x, 4) for x in r["seed_deltas"]])})
    df = pd.DataFrame(rows)
    fam = df.gate_passed & (roi == "template")
    df["in_holm_family"] = fam; df["p_holm"] = np.nan; df["holm_ci_lo"] = np.nan; df["holm_ci_hi"] = np.nan; df["verdict"] = ""
    if fam.any():
        ph = holm(df.loc[fam, "p_boot_two_sided"].tolist()); df.loc[fam, "p_holm"] = ph
        sub = df[fam].copy(); sub["rank"] = sub.p_boot_two_sided.rank(method="first").astype(int); m = len(sub)
        for i, r in sub.iterrows():
            arr = replicates(reps[(r.setting, r.arm)]); al = 0.05 / (m - r["rank"] + 1)
            df.loc[i, ["holm_ci_lo", "holm_ci_hi"]] = [float(np.quantile(arr, al / 2)), float(np.quantile(arr, 1 - al / 2))]
            df.loc[i, "verdict"] = "beaten" if beaten(r.to_dict(), df.loc[i, "p_holm"]) else "not beaten"
    df.loc[~fam, "verdict"] = "descriptive (second-tier)" if roi == "template" else "secondary, per-image PSPNet masks, no verdict"
    df.to_csv(RES / f"comparison{sfx}.csv", index=False, float_format="%.6f")
    L = [f"# P9 — our arms vs the best SilverLining variant ({'primary: template ROI' if roi == 'template' else 'SECONDARY, per-image PSPNet masks, no verdict'})", "",
         "Counter-shortcut-half AUROC of test_counter (312 images per setting; A49). Best variant per setting = highest 3-seed mean "
         "clean-validation AUROC (A51). Crossed seed × image bootstrap, 10,000 replicates; arm a paired seed by seed, arms b–d (one run) "
         f"with every seed. Holm family = the arm × setting comparisons of settings that passed their gate ({int(fam.sum())} comparisons). "
         "Arms a, b, d use the shortcut flags at training time; SilverLining needs none, so arm c is the information-matched comparison.", "",
         "| setting (gate) | arm | ours | best variant (theirs) | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |", "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        hc = f"[{r.holm_ci_lo:+.3f}, {r.holm_ci_hi:+.3f}]" if np.isfinite(r.holm_ci_lo) else "—"
        hp = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "—"
        L.append(f"| {r.setting} ({'pass' if r.gate_passed else 'fail'}) | {r.label} | {r.ours_mean:.3f} | {r.best_variant} {r.theirs_mean:.3f} | "
                 f"{r.delta:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}] | {hp} | {hc} | {r.verdict} |")
    (RES / f"comparison{sfx}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--roi", default="template", choices=("template", "perimage")); main(ap.parse_args().roi)

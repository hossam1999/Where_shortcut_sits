"""P9c comparison (A63-P9c, A69): the COMMITTED per-image test scores of arms a-d (results/replication/silverlining/arms/,
template ROI, A51; never re-run) vs the frozen P9c configuration's seeds on the identical counter-shortcut-half images. Crossed
seed x image bootstrap (wtss.replication_stats.paired_bootstrap, AUROC, 10,000); arm a paired seed by seed, b-d with every seed.
Formal (Holm over all formal arm x setting comparisons, A47; "beaten" = section 2) only for settings whose calibration reached
within 0.05; otherwise descriptive. Per-image PSPNet-mask arms (A51 secondary) reported descriptively.

    /workspace/envs/slvr/bin/python scripts/replication/p9c_silverlining/compare.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "replication"), str(HERE)]
from wtss.replication_stats import paired_bootstrap, holm, beaten
from p9_compare import replicates
from calibrate import RES

ARMS_DIR = ROOT / "results/replication/silverlining/arms"
ARMS = [("a_slvr_mask_cmc", "a: mask_cmc on the (earlier) target's classifier"), ("b_dino518_mask_cmc", "b: DINOv2 + mask_cmc"),
        ("c_umte", "c: U-MtE (label-free; information-matched)"), ("d_effb0_mask_cmc", "d: EfficientNet-B0 + mask_cmc")]
DISC = ("Disclosure (A69): calibrated paper-version re-implementation, decided after SilverLining failed to reproduce from its "
        "released code and after our arms' test scores were known; our arms are not re-run or re-tuned (committed scores); calibration "
        "(including the A63-P9c addenda: released attention block, debiaser checkpoint and length) can only favour SilverLining, so a win "
        "is conservative.")


def main(sx=""):
    G = {r["setting"]: r for r in json.loads((RES / "gate.json").read_text())}
    S = pd.read_csv(RES / "scores_test_counter.csv.gz"); S = S[S.bias_label != 0]
    rows, reps, notes = [], {}, []
    for st, g in G.items():
        if g["mean"] is None:
            notes.append(f"{st}: no P9c final run (stopped by the author) -> no comparison"); continue
        T = {int(k): v.set_index("img_idx").sort_index() for k, v in S[S.setting == st].groupby("seed")}
        ar = pd.read_csv(ARMS_DIR / f"scores_{st}{sx}.csv.gz"); ar = ar[ar.bias_label != 0]
        for arm, label in ARMS:
            a = ar[ar.method == arm]; per = {}
            for s, t in T.items():
                aa = a[a.seed.astype(str) == str(s)] if arm == "a_slvr_mask_cmc" else a
                if aa.empty:
                    continue
                aa = aa.set_index("img_idx").loc[t.index]; assert (aa.label.values == t.label.values).all()
                per[s] = (t.index.astype(str).tolist(), t.label.values, aa.score.values, t.score.values)
            if not per:
                notes.append(f"{st}: arm {arm[0]} has no seed in common"); continue
            r = paired_bootstrap(per, "auroc"); reps[(st, arm)] = per
            rows.append({"setting": st, "formal": bool(g["calibration_reached"]) and sx == "", "arm": arm, "label": label,
                         "p9c_seeds": ",".join(map(str, sorted(per))), "n_images": len(next(iter(per.values()))[0]),
                         **{k: r[k] for k in ("ours_mean", "theirs_mean", "delta", "ci95_lo", "ci95_hi", "p_boot_two_sided")}})
    df = pd.DataFrame(rows); fam = df.formal
    df["p_holm"] = np.nan; df["holm_ci_lo"] = np.nan; df["holm_ci_hi"] = np.nan
    df["verdict"] = "descriptive (calibration not reached)" if sx == "" else "secondary, per-image PSPNet masks, no verdict"
    if fam.any():
        df.loc[fam, "p_holm"] = holm(df.loc[fam, "p_boot_two_sided"].tolist())
        sub = df[fam].copy(); sub["rank"] = sub.p_boot_two_sided.rank(method="first").astype(int); m = len(sub)
        for i, r in sub.iterrows():
            arr = replicates(reps[(r.setting, r.arm)]); al = 0.05 / (m - r["rank"] + 1)
            df.loc[i, ["holm_ci_lo", "holm_ci_hi"]] = [float(np.quantile(arr, al / 2)), float(np.quantile(arr, 1 - al / 2))]
            df.loc[i, "verdict"] = "beaten" if beaten(r.to_dict(), df.loc[i, "p_holm"]) else "not beaten"
    df.to_csv(RES / f"comparison{sx}.csv", index=False, float_format="%.6f")
    L = [f"# P9c — our arms (committed scores) vs SilverLining P9c {'(PRIMARY, template ROI)' if sx == '' else '(SECONDARY, per-image masks)'}",
         "", DISC, "", f"Holm family = {int(fam.sum())} formal comparisons.", "",
         "| setting | arm | ours | P9c | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |", "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        hc = f"[{r.holm_ci_lo:+.3f}, {r.holm_ci_hi:+.3f}]" if np.isfinite(r.holm_ci_lo) else "—"
        hp = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "—"
        L.append(f"| {r.setting} | {r.label} | {r.ours_mean:.3f} | {r.theirs_mean:.3f} | {r.delta:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}] | "
                 f"{hp} | {hc} | {r.verdict} |")
    L += ["", "Notes:"] + [f"- {n}" for n in notes]
    (RES / f"comparison{sx}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main(""); main("_pi")

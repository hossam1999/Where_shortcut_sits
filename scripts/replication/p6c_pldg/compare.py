"""P6c comparison (A63-P6c, A69): committed P6b arm scores (results/replication/pldg/scores_test.csv.gz, bias 1; never re-run) vs P6c's
seeds on identical test_bias_1_1 images; crossed seed x image bootstrap (10,000), arm a seed by seed, b-d with every seed; Holm over
4 (A53); "beaten" = section 2 — formal only if calibration reached within 0.05, else descriptive. Arm c = information-matched (A45)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication")]
from wtss.replication_stats import paired_bootstrap, holm, beaten
from p9_compare import replicates
RES = ROOT / "results/replication/pldg_p6c"
ARMS = [("a_pldg_mask_cmc", "a: mask_cmc on P6b's PLDG features (labelled)"), ("b_dino518_mask_cmc", "b: DINOv2 + mask_cmc (labelled)"),
        ("c_umte", "c: U-MtE (label-free; information-matched, A45)"), ("d_effb0_mask_cmc", "d: EfficientNet-B0 + mask_cmc (labelled)")]
g = json.loads((RES / "gate.json").read_text()); formal = bool(g["calibration"]["reached"])
P = pd.read_csv(RES / "scores_test.csv.gz"); P = P[P.set == "test_bias_1_1"]
A = pd.read_csv(ROOT / "results/replication/pldg/scores_test.csv.gz"); A = A[A.bias == 1.0]
T = {int(s): d.set_index("image").sort_index() for s, d in P.groupby("seed")}
rows, reps = [], {}
for arm, label in ARMS:
    a = A[A.method == arm]; per = {}
    for s, t in T.items():
        aa = a[a.seed.astype(str) == str(s)] if arm.startswith("a_") else a.drop_duplicates("image")
        if aa.empty:
            continue
        aa = aa.set_index("image").loc[t.index]; assert (aa.label.values == t.label.values).all()
        per[s] = (t.index.tolist(), t.label.values, aa.score.values, t.score.values)
    r = paired_bootstrap(per, "auroc"); reps[arm] = per
    rows.append({"arm": arm, "label": label, "seeds": ",".join(map(str, sorted(per))), "n_images": len(next(iter(per.values()))[0]),
                 **{k: r[k] for k in ("ours_mean", "theirs_mean", "delta", "ci95_lo", "ci95_hi", "p_boot_two_sided")}})
df = pd.DataFrame(rows); df["p_holm"] = holm(df.p_boot_two_sided.tolist())
df["rank"] = df.p_boot_two_sided.rank(method="first").astype(int)
for i, r in df.iterrows():
    arr = replicates(reps[r.arm]); al = 0.05 / (len(df) - r["rank"] + 1)
    df.loc[i, "holm_ci_lo"], df.loc[i, "holm_ci_hi"] = float(np.quantile(arr, al / 2)), float(np.quantile(arr, 1 - al / 2))
    df.loc[i, "verdict"] = ("beaten" if beaten(r.to_dict(), r.p_holm) else "not beaten") if formal else "descriptive (calibration not reached)"
df.to_csv(RES / "comparison.csv", index=False, float_format="%.6f")
L = ["# P6c — our arms (committed scores) vs PLDG P6c (calibrated paper-version re-implementation)", "",
     "Disclosure (A69): decided after PLDG failed to reproduce from its released code and after our arms' scores were known; arms not "
     "re-run or re-tuned; calibration can only favour PLDG. Arms a, b, d use artifact labels at training time, PLDG does not (A45).", "",
     f"Formal: {formal}. Holm over 4.", "", "| arm | ours | P6c | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |", "|---|---|---|---|---|---|---|"]
for _, r in df.iterrows():
    L.append(f"| {r.label} | {r.ours_mean:.3f} | {r.theirs_mean:.3f} | {r.delta:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}] | {r.p_holm:.4f} | "
             f"[{r.holm_ci_lo:+.3f}, {r.holm_ci_hi:+.3f}] | {r.verdict} |")
(RES / "comparison.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

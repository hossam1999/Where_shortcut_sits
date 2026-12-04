"""CBDebug vs our arms on CBDebug's own test (ISIC trap sets; AUROC). Crossed (split x seed) x image bootstrap
(wtss.replication_stats.paired_bootstrap; clusters = the 15 CBDebug runs; each arm's single per-split score is paired with every
CBDebug seed of the same split; one Poisson(1) weight per image id shared by all clusters and both methods); Holm over arms a-d.
"beaten" = higher mean, Holm-adjusted 95 % CI above 0, Holm p < 0.05. Also reported against the published 0.580 (descriptive)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from wtss.replication_stats import paired_bootstrap, holm
RES = ROOT / "results/replication/cbdebug"
C = pd.read_csv(RES / "cbdebug_scores.csv.gz"); A = pd.read_csv(RES / "arms_scores.csv.gz")
theirs = C[C.method == "CBDebug"]
rows = []
for arm in ["a_biomedclip_mask_cmc", "b_dino518_mask_cmc", "c_umte", "d_effb0_mask_cmc", "mask_alone_dino518", "erm_dino518"]:
    seeds = {}
    for (k, s), t in theirs.groupby(["split", "seed"]):
        o = A[(A.method == arm) & (A.split == k)].set_index("image").loc[t.image]
        seeds[(k, s)] = (t.image.to_numpy(), t.label.to_numpy(), o.score.to_numpy(), t.score.to_numpy())
    r = paired_bootstrap(seeds, "auroc", n_boot=10000)
    rows.append({"arm": arm, "information": "label-free" if arm in ("c_umte", "mask_alone_dino518", "erm_dino518") else "artifact labels (training)",
                 "family": "holm" if arm[0] in "abcd" and arm[1] == "_" else "descriptive",
                 "ours_auroc": r["ours_mean"], "cbdebug_auroc": r["theirs_mean"], "delta": r["delta"],
                 "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "p_boot": r["p_boot_two_sided"],
                 "minus_published_0.580": r["ours_mean"] - 0.580})
R = pd.DataFrame(rows); h = R.family == "holm"
R.loc[h, "p_holm"] = holm(R.loc[h, "p_boot"].tolist())
R["beaten"] = h & (R.delta > 0) & (R.ci95_lo > 0) & (R.p_holm < 0.05)
R.to_csv(RES / "comparison.csv", index=False, float_format="%.4f"); json.dump(R.to_dict(orient="records"), open(RES / "comparison.json", "w"), indent=1)
print(R[["arm", "ours_auroc", "cbdebug_auroc", "delta", "ci95_lo", "ci95_hi", "p_holm", "beaten", "minus_published_0.580"]].round(4).to_string())

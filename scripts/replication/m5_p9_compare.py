"""Machine 5, P9 comparison (A47, A51, A52, A57): each of our arms vs the setting's SilverLining target from gates.json
(A57: the passing configuration's best variant; if none passes, second-tier against the best configuration run), on the
counter-shortcut-half AUROC of test_counter (A49). Crossed seed x image bootstrap (wtss.replication_stats.paired_bootstrap; 10,000
replicates): arm a (one head per seed) paired seed by seed with the target; one-run arms (b, c, d) paired with every seed of the target.
Holm (A47) over all arm x setting comparisons of the settings that are reproduced; "beaten" = section 2. Settings not reproduced:
descriptive (second-tier). Holm-adjusted CIs at the step-down levels (as p9_compare.py / p6_holm_ci.py).

    .venv/bin/python scripts/replication/m5_p9_compare.py
Output: results/replication/silverlining/comparison.{json,csv,md}
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "replication")]
from wtss.replication_stats import paired_bootstrap, holm, beaten
from p9_compare import replicates
RES = ROOT / "results/replication/silverlining"
ARMS = [("a_slvr_mask_cmc", "a: mask_cmc on the target's classifier"), ("b_dino518_mask_cmc", "b: DINOv2 + mask_cmc"),
        ("c_umte", "c: U-MtE (label-free; information-matched)"), ("d_effb0_mask_cmc", "d: EfficientNet-B0 + mask_cmc")]


def target_scores(st, cfg, method):
    f = RES / "runs" / (f"scores_{st}.csv.gz" if (cfg == "a49" and st in ("pnu_spatial", "pnu_spectral")) else f"scores_{st}_{cfg}_m5.csv.gz")
    s = pd.read_csv(f); s = s[(s.method == method) & (s.split == "test_counter") & (s.bias_label != 0)]
    return {int(k): g.set_index("img_idx").sort_index() for k, g in s.groupby("seed")}


SEC = "secondary, per-image PSPNet masks, no verdict"


def main(roi="template"):
    sx = "" if roi == "template" else "_pi"
    G = json.loads((RES / "gates.json").read_text())
    rows, reps, notes = [], {}, []
    for st, v in G["setting_verdict"].items():
        if not v.get("target_cfg"):
            notes.append(f"{st}: no SilverLining run, no comparison"); continue
        T = target_scores(st, v["target_cfg"], v["target_variant"])
        af = RES / "arms" / f"scores_{st}{sx}.csv.gz"
        if not af.exists():
            notes.append(f"{st}: arms not computed"); continue
        ar = pd.read_csv(af); ar = ar[ar.bias_label != 0]
        for arm, label in ARMS:
            a = ar[ar.method == arm]
            if a.empty:
                notes.append(f"{st}: arm {arm[0]} not available"); continue
            per = {}
            for s, t in T.items():
                aa = a[a.seed.astype(str) == str(s)] if arm == "a_slvr_mask_cmc" else a
                if aa.empty:
                    continue
                aa = aa.set_index("img_idx").loc[t.index]; assert (aa.label.values == t.label.values).all()
                per[s] = (t.index.astype(str).tolist(), t.label.values, aa.score.values, t.score.values)
            if not per:
                notes.append(f"{st}: arm {arm[0]} has no seed in common with the target"); continue
            r = paired_bootstrap(per, "auroc"); reps[(st, arm)] = per
            rows.append({"setting": st, "reproduced": bool(v["reproduced"]), "target": f"{v['target_cfg']} {v['target_variant']}",
                         "target_seeds": ",".join(map(str, sorted(per))), "arm": arm, "label": label, "n_images": len(next(iter(per.values()))[0]),
                         **{k: r[k] for k in ("ours_mean", "theirs_mean", "delta", "ci95_lo", "ci95_hi", "p_boot_two_sided")},
                         "seed_deltas": json.dumps([round(x, 4) for x in r["seed_deltas"]])})
    df = pd.DataFrame(rows)
    if df.empty:
        print("no comparisons", notes); return
    fam = df.reproduced & (roi == "template")
    df["in_holm_family"] = fam; df["p_holm"] = np.nan; df["holm_ci_lo"] = np.nan; df["holm_ci_hi"] = np.nan
    df["verdict"] = "descriptive (second-tier)" if roi == "template" else SEC
    if fam.any():
        df.loc[fam, "p_holm"] = holm(df.loc[fam, "p_boot_two_sided"].tolist())
        sub = df[fam].copy(); sub["rank"] = sub.p_boot_two_sided.rank(method="first").astype(int); m = len(sub)
        for i, r in sub.iterrows():
            arr = replicates(reps[(r.setting, r.arm)]); al = 0.05 / (m - r["rank"] + 1)
            df.loc[i, ["holm_ci_lo", "holm_ci_hi"]] = [float(np.quantile(arr, al / 2)), float(np.quantile(arr, 1 - al / 2))]
            df.loc[i, "verdict"] = "beaten" if beaten(r.to_dict(), df.loc[i, "p_holm"]) else "not beaten"
    df.to_csv(RES / f"comparison{sx}.csv", index=False, float_format="%.6f")
    (RES / f"comparison{sx}.json").write_text(json.dumps({"disclosure": G["disclosure"], "setting_verdict": G["setting_verdict"],
                                                     "rows": df.to_dict("records"), "notes": notes}, indent=1, default=float))
    if roi != "template":
        L = ["", f"## SECONDARY — {SEC} (A51)", "",
             "The same comparison with each image's own PSPNet lung mask (left ∪ right, p > 0.5; an empty mask falls back to the whole image) "
             "instead of the fixed template. A51: the per-image masks depend on the diagnosis (opacified lung left out, empty masks), so this "
             "analysis carries no verdict.", ""]
    else:
        L = ["# P9 — our arms vs SilverLining (machine 5; A47, A51, A57)", "", G["disclosure"], "", "## PRIMARY — A51 template ROI", ""]
    L += [
         "Counter-shortcut-half AUROC of test_counter (312 images; A49). Target per setting (A57): the passing configuration's best variant, "
         "else (second-tier, descriptive) the best configuration run (gates.md). Crossed seed × image bootstrap, 10,000 replicates; arm a "
         f"paired seed by seed, arms b–d (one run) with every target seed. Holm family = comparisons in reproduced settings ({int(fam.sum())}). "
         "Arms a, b, d use the shortcut flags at training time; SilverLining needs none, so arm c is the information-matched comparison.", "",
         "| setting | target (theirs) | arm | ours | theirs | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        hc = f"[{r.holm_ci_lo:+.3f}, {r.holm_ci_hi:+.3f}]" if np.isfinite(r.holm_ci_lo) else "—"
        hp = f"{r.p_holm:.4f}" if np.isfinite(r.p_holm) else "—"
        L.append(f"| {r.setting} ({'reproduced' if r.reproduced else 'not reproduced'}) | {r.target} (seeds {r.target_seeds}) | {r.label} | "
                 f"{r.ours_mean:.3f} | {r.theirs_mean:.3f} | {r.delta:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}] | {hp} | {hc} | {r.verdict} |")
    L += ["", "Notes:"] + [f"- {n}" for n in notes]
    if roi == "template":
        (RES / "comparison.md").write_text("\n".join(L) + "\n")
    else:
        (RES / "comparison_pi.md").write_text("\n".join(L) + "\n")
        with open(RES / "comparison.md", "a") as f:
            f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--roi", default="template", choices=("template", "perimage"))
    main(ap.parse_args().roi)

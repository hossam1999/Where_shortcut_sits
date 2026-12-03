"""P13 gate, comparison and artifact-stratified analysis (A63-P13 / A68). Label: "calibrated re-implementation".

Outputs results/replication/biigma/{gate,comparison,arms}.{json,csv,md} and artifact_stratified.csv.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src")]
from data import W, CLASSES  # noqa: E402
from wtss.replication_stats import paired_bootstrap, holm  # noqa: E402

RES = ROOT / "results/replication/biigma"
RUNS = W / "runs"
PUB = {"biigma": {"macro_f1": 0.8220, "accuracy": 0.8833}, "baseline": {"macro_f1": 0.7256, "accuracy": 0.8431}}
ARTS = ["dark_corner", "hair", "gel_bubble", "ruler"]
SC = [f"s_{c}" for c in CLASSES]


def runs(arch):
    out = {}
    for s in range(5):
        f = RUNS / f"final_{arch}_seed{s}" / "test_logits.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True); out[s] = (z["ids"].astype(str), z["y"], z["logits"])
    return out


def metrics(y, s):
    p = s.argmax(1)
    return float(f1_score(y, p, average="macro")), float((p == y).mean())


def main():
    fr = json.load(open(RES / "calibration_frozen.json"))
    reached = bool(fr["reached_0.05"])
    B, BL = runs("biigma"), runs("baseline")
    gate = {"label": "calibrated re-implementation", "calibration_configurations": fr["n_configurations"],
            "calibration_reached_0.05": reached, "frozen_method": fr["frozen_method"], "frozen_pipeline": fr["frozen_pipeline"]}
    for name, R in (("biigma", B), ("baseline", BL)):
        m = np.array([metrics(y, s) for _, y, s in R.values()])
        if len(m) == 0:
            continue
        g = {"n_seeds": len(m), "macro_f1_mean": float(m[:, 0].mean()), "macro_f1_sd": float(m[:, 0].std(ddof=1)) if len(m) > 1 else None,
             "accuracy_mean": float(m[:, 1].mean()), "per_seed_macro_f1": m[:, 0].round(4).tolist(),
             "published_macro_f1": PUB[name]["macro_f1"], "published_accuracy": PUB[name]["accuracy"]}
        g["gap_macro_f1"] = g["macro_f1_mean"] - g["published_macro_f1"]
        g["within_0.05"] = abs(g["gap_macro_f1"]) <= 0.05; g["within_0.03"] = abs(g["gap_macro_f1"]) <= 0.03
        gate[name] = g
    json.dump(gate, open(RES / "gate.json", "w"), indent=1)

    A = pd.read_csv(RES / "arms_scores.csv.gz")
    seeds_b = sorted(B)
    def arm_scores(name, seed):
        d = A[(A.method == name) & (A.seed == seed)].set_index("image_id")
        return d
    rows, arms_rows = [], []
    cands = [("a_biigma_mask_cmc", "paired"), ("b_dino518_mask_cmc", 0), ("c_umte", 0), ("d_effb0_mask_cmc", 1234)]
    extra = [("erm_dino518", 0), ("mask_alone_dino518", 0)]
    for name, key in cands + extra:
        seeds = {}
        for s in seeds_b:
            ids, y, theirs = B[s]
            k = s if key == "paired" else key
            d = arm_scores(name, k)
            if d.empty:
                continue
            ours = d.loc[ids, SC].to_numpy()
            seeds[s] = (ids, y, ours, theirs)
        if not seeds:
            continue
        r = paired_bootstrap(seeds, "macro_f1", n_boot=10000)
        acc_ours = float(np.mean([metrics(v[1], v[2])[1] for v in seeds.values()]))
        acc_theirs = float(np.mean([metrics(v[1], v[3])[1] for v in seeds.values()]))
        rows.append({"arm": name, "family": "holm" if (name, key) in cands else "descriptive",
                     "information": "label-free (information-matched)" if name.startswith("c_") or name in ("erm_dino518", "mask_alone_dino518")
                     else "uses artifact labels BIIGMA-Net does not use",
                     "ours_macro_f1": r["ours_mean"], "biigma_macro_f1": r["theirs_mean"], "delta": r["delta"],
                     "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "p_boot": r["p_boot_two_sided"],
                     "ours_accuracy": acc_ours, "biigma_accuracy": acc_theirs})
    C = pd.DataFrame(rows)
    hm = C.family == "holm"
    C.loc[hm, "p_holm"] = holm(C.loc[hm, "p_boot"].tolist())
    if reached:
        C["beaten"] = hm & (C.ours_macro_f1 > C.biigma_macro_f1) & (C.ci95_lo > 0) & (C.p_holm < 0.05) & (C.ours_accuracy >= C.biigma_accuracy)
        C["status"] = np.where(hm, "formal", "descriptive")
    else:
        C["beaten"] = False; C["status"] = "descriptive (calibration did not reach 0.05)"
    C.to_csv(RES / "comparison.csv", index=False, float_format="%.6f")
    json.dump(C.to_dict(orient="records"), open(RES / "comparison.json", "w"), indent=1)

    # arms table (all arms, test metrics) + Baseline
    H = pd.read_csv(RES / "arms_heads.csv")
    H.to_csv(RES / "arms.csv", index=False, float_format="%.6f"); json.dump(H.to_dict(orient="records"), open(RES / "arms.json", "w"), indent=1)

    # artifact-stratified (secondary, descriptive)
    fl = np.load(W / "flags.npz"); idx = pd.read_csv(W / "index.csv"); pos = {i: k for k, i in enumerate(idx.image_id)}
    from arms import ARTS as ALL
    ids0 = B[seeds_b[0]][0] if seeds_b else np.array([])
    have = np.array([fl["have"][pos[i]] for i in ids0])
    Fm = np.array([fl["A"][pos[i]] for i in ids0])
    methods = {"biigma": [(B[s][1], B[s][2]) for s in seeds_b], "baseline": [(BL[s][1], BL[s][2]) for s in sorted(BL)]}
    for name in H.arm.unique():
        methods[name] = []
        for s in sorted(H[H.arm == name].seed.unique()):
            d = arm_scores(name, s)
            methods[name].append((d.loc[ids0, "label"].to_numpy(), d.loc[ids0, SC].to_numpy()))
    srows = []
    for a in ARTS:
        j = ALL.index(a)
        for grp, mask in (("with", have & (Fm[:, j] == 1)), ("without", have & (Fm[:, j] == 0))):
            for name, lst in methods.items():
                if not lst:
                    continue
                vals = np.array([metrics(y[mask], s[mask]) for y, s in lst])
                srows.append({"artifact": a, "group": grp, "n": int(mask.sum()), "method": name,
                              "macro_f1": float(vals[:, 0].mean()), "accuracy": float(vals[:, 1].mean())})
    S = pd.DataFrame(srows); S.to_csv(RES / "artifact_stratified.csv", index=False, float_format="%.4f")

    # markdown
    L = ["# P13 — BIIGMA-Net (MICCAI 2025), calibrated re-implementation", "",
         f"Calibration: {fr['n_configurations']} configurations; closest to the published 0.8220 on the calibration set: "
         f"{fr['frozen_method']['macro_f1']} ({'within' if reached else 'NOT within'} 0.05).", ""]
    for name in ("biigma", "baseline"):
        if name in gate:
            g = gate[name]
            L.append(f"- **{name}** test macro-F1 {g['macro_f1_mean']:.4f} ± {g['macro_f1_sd'] or 0:.4f} ({g['n_seeds']} seeds), accuracy "
                     f"{g['accuracy_mean']:.4f}; published {g['published_macro_f1']} / {g['published_accuracy']}; gap {g['gap_macro_f1']:+.4f} "
                     f"(within 0.05: {g['within_0.05']}; within 0.03: {g['within_0.03']})")
    open(RES / "gate.md", "w").write("\n".join(L) + "\n")
    M = ["# P13 comparison (test macro-F1; crossed seed x image bootstrap, 10,000)", "",
         "| arm | information | ours | BIIGMA-Net | Δ | 95 % CI | Holm p | accuracy ours / theirs | status | beaten |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in C.itertuples():
        M.append(f"| {r.arm} | {r.information} | {r.ours_macro_f1:.4f} | {r.biigma_macro_f1:.4f} | {r.delta:+.4f} | [{r.ci95_lo:+.4f}, {r.ci95_hi:+.4f}] | "
                 f"{'' if pd.isna(r.p_holm) else f'{r.p_holm:.4f}'} | {r.ours_accuracy:.4f} / {r.biigma_accuracy:.4f} | {r.status} | {r.beaten} |")
    M += ["", "The competitor's calibration can only favour the competitor (a win is conservative); its published numbers are best-on-test."]
    open(RES / "comparison.md", "w").write("\n".join(M) + "\n")
    open(RES / "arms.md", "w").write(H.to_markdown(index=False) + "\n\n## Artifact-stratified (secondary, descriptive)\n\n" +
                                     S.pivot_table(index=["artifact", "group", "n"], columns="method", values="macro_f1").round(4).to_markdown() + "\n")
    print(open(RES / "gate.md").read()); print("\n".join(M))


if __name__ == "__main__":
    main()

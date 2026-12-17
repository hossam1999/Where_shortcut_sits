"""A73 amendment 6, item 3 (EXPLORATORY: computed after the E2 results were seen).  Location interaction on BCN20000's five
lesion-disjoint folds, from saved scores only (no new fits):
    interaction(arm) = [arm - R0] (disc outside the lesion) - [arm - R0] (disc inside), reversed-test AUROC (fold mean),
for arm = R2 (lesion masking alone), R7_df (v7L) and, once its BCN location rows exist, vF-img-PD (a3.loc_bcn saves its scores).
One paired lesion-level bootstrap within folds over both positions (boot.FoldBoot: 10,000, seed 20261215; the same draws for every
arm and position, since the test images of a fold are the same in both positions).  Each component with its 95 % interval.
Validation = training environment (E2 primary).  Output results/final/e2_interaction.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE.parent / "v7l_p1"), str(ROOT / "src")]
import boot
RES = ROOT / "results/final"; SPL = [f"rs{k}" for k in range(5)]


def main():
    E = pd.read_csv(ROOT / "results/v7l_p1/e2_scores.csv.gz"); E = E[E.validation == "train_env"]
    vp = Path("/workspace/data/final/a3/vfimgpd_locbcn_scores.csv")
    if vp.exists(): E = pd.concat([E, pd.read_csv(vp).assign(validation="train_env", arm="vF-img-PD")], ignore_index=True)
    arms = [a for a in ("R2", "R7_df", "vF-img-PD") if a in set(E.arm)]
    ref = E[(E.arm == "R0") & (E.position == "inside")]
    folds = [(ref[ref.split == s].label.to_numpy(), ref[ref.split == s].lesion_id.to_numpy()) for s in SPL]; FB = boot.FoldBoot(folds)
    def probs(arm, pos):
        out = []
        for s, (y, _) in zip(SPL, folds):
            r = ref[ref.split == s]; e = E[(E.arm == arm) & (E.position == pos) & (E.split == s)].set_index("image").loc[r.image]
            assert (e.label.to_numpy() == y).all(); out.append(np.c_[1 - e.p_reversed, e.p_reversed])
        return out
    pt = lambda P: float(np.mean([boot.point(y, p)["auroc"] for (y, _), p in zip(folds, P)]))
    D = {(a, v): FB.dist(probs(a, v))["auroc"] for a in ["R0"] + arms for v in ("outside", "inside")}
    V = {(a, v): pt(probs(a, v)) for a in ["R0"] + arms for v in ("outside", "inside")}
    rows = []
    def add(arm, name, val, d):
        d = d[np.isfinite(d)]
        rows.append({"arm": arm, "quantity": name, "value": val, "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)),
                     "p_two_sided": np.nan if name.startswith("AUROC") else float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "n_draws_usable": len(d), "label": "exploratory"})
    for a in arms:
        go, gi = V[(a, "outside")] - V[("R0", "outside")], V[(a, "inside")] - V[("R0", "inside")]
        do, di = D[(a, "outside")] - D[("R0", "outside")], D[(a, "inside")] - D[("R0", "inside")]
        add(a, "AUROC outside", V[(a, "outside")], D[(a, "outside")]); add(a, "AUROC inside", V[(a, "inside")], D[(a, "inside")])
        add(a, f"{a} - R0, disc outside", go, do); add(a, f"{a} - R0, disc inside", gi, di); add(a, "interaction (outside gain - inside gain)", go - gi, do - di)
    add("R0", "AUROC outside", V[("R0", "outside")], D[("R0", "outside")]); add("R0", "AUROC inside", V[("R0", "inside")], D[("R0", "inside")])
    O = pd.DataFrame(rows); O.to_csv(RES / "e2_interaction.csv", index=False); print(O.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()

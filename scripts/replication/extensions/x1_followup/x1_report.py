"""X1 deliverables from committed aggregates only (no fit, no prediction): plots and REPORT_TABLES.md.

    python x1_report.py            # writes results/extensions/x1_followup/plots/*.png and docs/extensions/x1_followup/REPORT_TABLES.md
Every number is read from results/extensions/x1_followup/*.csv (themselves regenerated from saved predictions by `x1.py regen`).
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]; RES = ROOT / "results/extensions/x1_followup"; PLOTS = RES / "plots"; DOC = ROOT / "docs/extensions/x1_followup"
ARM_C = {"A1": "#7f7f7f", "A3": "#d62728", "A4": "#1f77b4", "A7": "#2ca02c", "T1": "#ff7f0e", "T2": "#9467bd", "T3": "#8c564b", "T4": "#e377c2"}


def f4(x): return "" if pd.isna(x) else f"{x:+.3f}"


def ci(r, lo="lo_adj", hi="hi_adj"): return f"[{r[lo]:+.3f}, {r[hi]:+.3f}]"


def table(df, cols, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows(): out.append("| " + " | ".join(str(c(r)) if callable(c) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def fam(df):
    return df[df.family.astype(str).str.contains("primary|frozen|exploratory \\(k|joint|secondary")]


def plot_a10():
    d = pd.read_csv(RES / "a10_masks.csv"); a = d[(d.kind == "arm") & (d.position == "worst") & (d.test == "reversed")].copy()
    a["base"] = a.arm.str.split("|").str[0]; a["pert"] = a.arm.str.split("|").str[1]; order = ["ero10", "ero5", "orig", "dil5", "dil10", "tr10"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ds in zip(axs, ("pad", "bcn")):
        for arm in ("A1", "A3", "A4", "A7", "T1", "T4"):
            s = a[(a.dataset == ds) & (a.base == arm)].set_index("pert").reindex(order)
            ax.plot(range(len(order)), s.auroc, "o-", color=ARM_C[arm], label=arm)
            ax.fill_between(range(len(order)), s.auroc_lo95, s.auroc_hi95, color=ARM_C[arm], alpha=0.12)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(["erode 10%", "erode 5%", "original", "dilate 5%", "dilate 10%", "shift 10%\n(descr.)"], fontsize=8)
        ax.axhline(0.5, color="k", lw=0.5, ls=":"); ax.set_title(f"{ds.upper()}: worst-position reversed AUROC"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("AUROC (95% CI)"); axs[1].legend(fontsize=8, ncol=2); fig.suptitle("X1-A10 imperfect inference masks (exploratory)", fontsize=10)
    fig.tight_layout(); fig.savefig(PLOTS / "a10_mask_robustness.png", dpi=130); plt.close(fig)


def plot_a11():
    d = pd.read_csv(RES / "a11_overlap.csv"); a = d[(d.kind == "arm") & (d.get("head") == "inside")]; lv = [0, 25, 50, 75, 100]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ds in zip(axs, ("pad", "bcn")):
        for arm in ("A1", "A3", "A4", "A7", "T1", "T4"):
            s = a[(a.dataset == ds) & (a.arm == arm)].set_index("test")
            for pre, ls in (("L", "-"), ("N", ":")):
                y = [s.loc[f"{pre}{l}", "auroc"] for l in lv]; ax.plot(lv, y, ls, marker="o" if pre == "L" else None, color=ARM_C[arm], label=arm if pre == "L" else None)
                if pre == "L": ax.fill_between(lv, [s.loc[f"L{l}", "auroc_lo95"] for l in lv], [s.loc[f"L{l}", "auroc_hi95"] for l in lv], color=ARM_C[arm], alpha=0.12)
        ax.axhline(0.5, color="k", lw=0.5, ls=":"); ax.set_xticks(lv); ax.set_xlabel("disc-lesion overlap (%)"); ax.grid(alpha=0.3)
        ax.set_title(f"{ds.upper()}: inside-trained heads (solid disc, dotted neutral paste)", fontsize=9)
    axs[0].set_ylabel("AUROC (95% CI)"); axs[1].legend(fontsize=8, ncol=2); fig.suptitle("X1-A11 intermediate overlap (exploratory)", fontsize=10)
    fig.tight_layout(); fig.savefig(PLOTS / "a11_overlap.png", dpi=130); plt.close(fig)


def sections():
    S = []
    p = fam(pd.read_csv(RES / "p1a_attribution.csv"))
    S.append("## P1A — A3 / A4 attribution (worst-position reversed square AUROC)\n\n" + table(p, ["dataset", "contrast", "family", lambda r: f4(r.value), ci], ["dataset", "contrast", "family", "Δ", "adjusted CI"]))
    p = fam(pd.read_csv(RES / "p1b_mechanism.csv"))
    S.append("## P1B — triplet mechanism (C1 = T0, C3 = T1, C4 = T2, C5 = T3, C6 = T4)\n\n" + table(p, ["dataset", "contrast", "family", lambda r: f4(r.value), ci], ["dataset", "contrast", "family", "Δ", "adjusted CI"]))
    p = fam(pd.read_csv(RES / "a10_masks.csv"))
    S.append("## A10 — imperfect inference masks (worst-position reversed AUROC, perturbed − original mask)\n\n" + table(p, ["dataset", "contrast", lambda r: f4(r.value), ci], ["dataset", "contrast", "Δ", "adjusted CI"]))
    p = fam(pd.read_csv(RES / "a9_real_artifact.csv"))
    S.append("## A9 — real dermoscopic hair, BCN (worst-position AUROC with transferred hair; k = 8 as frozen)\n\n" + table(p, ["contrast", lambda r: f"{r.a_value:.3f}", lambda r: f"{r.b_value:.3f}", lambda r: f4(r.value), ci], ["contrast", "a", "b", "Δ", "adjusted CI"]))
    p = fam(pd.read_csv(RES / "a11_overlap.csv"))
    S.append("## A11 — intermediate overlap (AUROC(0 %) − AUROC(100 %), inside-trained heads)\n\n" + table(p, ["dataset", "contrast", lambda r: f4(r.value), ci], ["dataset", "contrast", "Δ", "adjusted CI"]))
    if (RES / "p6_cross_encoder_full.csv").exists():
        p = fam(pd.read_csv(RES / "p6_cross_encoder_full.csv"))
        S.append("## P6 — cross-encoder (worst-position reversed AUROC)\n\n" + table(p, ["dataset", "encoder", "contrast", lambda r: f4(r.value), ci], ["dataset", "encoder", "contrast", "Δ", "adjusted CI"]))
    if (RES / "b4_results.csv").exists():
        b = pd.read_csv(RES / "b4_results.csv"); p = b[b.get("family").astype(str).str.contains("primary")] if "family" in b else b.iloc[:0]
        if len(p): S.append("## B4 — primary (B4(τ) − CE(τ) BACC, pp)\n\n" + table(p, ["cohort", lambda r: f"{r.value_pp:+.2f}", lambda r: f"[{r.lo_adj_pp:+.2f}, {r.hi_adj_pp:+.2f}]", lambda r: f"[{r.lo95_pp:+.2f}, {r.hi95_pp:+.2f}]"], ["cohort", "Δ pp", "97.5 % CI", "95 % CI"]))
    if (RES / "regen_check.csv").exists():
        r = pd.read_csv(RES / "regen_check.csv")
        S.append("## Regeneration from saved predictions\n\n" + table(r, ["study", "table", "same_shape", "max_abs_diff", "text_mismatches", "checked_utc"], ["study", "table", "same shape", "max |Δ|", "text mismatches", "checked (UTC)"]))
    return S


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True); plot_a10(); plot_a11()
    head = f"# X1 — generated tables (from committed aggregates; {time.strftime('%F %H:%M UTC', time.gmtime())})\n\nAll rows exploratory (x). Adjusted CI = the family's Bonferroni interval.\n"
    (DOC / "REPORT_TABLES.md").write_text(head + "\n\n".join(sections()) + "\n")
    print("wrote", PLOTS, DOC / "REPORT_TABLES.md")

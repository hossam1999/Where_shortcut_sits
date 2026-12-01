"""P11 (A62): gate (DCSM vs Table 1), benchmark check (ERM*), and arms a, b, d vs DCSM (Holm over 3).

Inputs: per-image test scores of every final run of their code (`p11_train_logged.py`: /workspace/p11/scores/{erm,dcsm}/final_run_k.csv.gz,
the 100 test images, prob = sigmoid of their logit; the logged metrics in final_run_k.json must be reproduced exactly) and our
arms' per-image scores (`p11_arms.py heads` -> results/replication/kina/arms_scores<sfx>.csv.gz).
Metrics per run: aligned AUROC, misaligned AUROC, fairness score (their compute_group_fairness_score, power -1, on the merged
test set = harmonic mean of the two). Uncertainty: crossed run x image bootstrap (10,000; one Poisson(1) weight per test image
shared by every run and method, runs resampled multinomially; seed 20260918), as wtss.stats_crossed.
Comparison (A62): misaligned AUROC primary; arms a, b, d vs DCSM, paired per run (d seed-matched: seed 42+i with DCSM final run i;
deterministic arms paired with every DCSM run); Holm over 3, Holm-adjusted percentile CIs; "beaten" = Holm-adjusted CI of the
difference excludes 0 (above 0) AND the arm's fairness-score mean is not below DCSM's; gate failed -> second-tier (descriptive).
    .venv/bin/python scripts/replication/p11_gate_compare.py gate|compare [--roi template|perimage]
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from wtss.stats import _WeightedAUC, binary_auc, boot_p  # noqa: E402
from wtss.replication_stats import holm  # noqa: E402

P = Path("/workspace/p11"); RES = ROOT / "results/replication/kina"; RES.mkdir(parents=True, exist_ok=True)
TARGET = {"DCSM": {"aligned": 0.773, "misaligned": 0.890, "fairness": 0.828}, "ERM*": {"aligned": 0.898, "misaligned": 0.642, "fairness": 0.749}}
N_BOOT, SEED = 10000, 20260918
LOGGED_FAIR = {}


def hm(a, b):
    return 2 / (1 / a + 1 / b)


def competitor(name):
    d = P / "scores" / {"DCSM": "dcsm", "ERM*": "erm"}[name]; runs = {}
    for f in sorted(glob.glob(str(d / "final_run_*.csv.gz")), key=lambda x: int(x.split("_")[-1].split(".")[0])):
        k = int(f.split("_")[-1].split(".")[0]); x = pd.read_csv(f); m = json.load(open(f[:-7] + ".json"))
        # score = their fp16 logit (p11_rescore_logits.py); their logged AUROCs are computed on it and are reproduced here. Their
        # logged fairness uses fp16-quantised sigmoid probabilities (ties); the harmonic mean of the two AUROCs is used and reported.
        al, mi = (binary_auc(q.label.to_numpy(), q.logit.to_numpy()) for _, q in (("a", x[x.test_set == "aligned"]), ("m", x[x.test_set == "misaligned"])))
        for key, v in (("test/auroc_aligned", al), ("test/auroc_misaligned", mi)):
            assert abs(m[key] - v) < 1e-5, (name, k, key, m[key], v)   # their logged metric reproduced from the per-image file
        runs[k] = x.drop(columns=["prob"]).rename(columns={"logit": "score"}); LOGGED_FAIR.setdefault(name, {})[k] = m["test/fairness_score"]
    return runs


def units(runs):
    """{cluster: {"aligned": (ids, y, s), "misaligned": (ids, y, s)}}"""
    return {c: {ts: (q.Path.tolist(), q.label.to_numpy(), q.score.to_numpy(float)) for ts, q in x.groupby("test_set")} for c, x in runs.items()}


def crossed(us, stat, n_boot=N_BOOT, seed=SEED, chunk=250):
    """us: {cluster: {key: (ids, y, s)}}; stat(dict key -> AUROC array) -> array. Returns (point, replicates)."""
    rng = np.random.default_rng(seed)
    ids = sorted({str(i) for u in us.values() for (im, _, _) in u.values() for i in im}); pos = {k: j for j, k in enumerate(ids)}
    cl = sorted(us); prep = {c: {k: (np.array([pos[str(i)] for i in im]), _WeightedAUC(y, s)) for k, (im, y, s) in us[c].items()} for c in cl}
    point = float(np.mean([stat({k: np.array([binary_auc(y, s)]) for k, (im, y, s) in us[c].items()})[0] for c in cl]))
    out = []
    for b0 in range(0, n_boot, chunk):
        B = min(chunk, n_boot - b0); W = rng.poisson(1.0, size=(B, len(ids))).astype(np.float64)
        cw = rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=B).astype(float)
        vals = np.stack([stat({k: f(W[:, idx]) for k, (idx, f) in prep[c].items()}) for c in cl], 1)
        ok = np.isfinite(vals)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(ok, vals, 0).__mul__(cw).sum(1) / np.where(ok, cw, 0).sum(1))
    arr = np.concatenate(out); return point, arr[np.isfinite(arr)]


STATS = {"aligned": lambda a: a["aligned"], "misaligned": lambda a: a["misaligned"], "fairness": lambda a: hm(a["aligned"], a["misaligned"])}


def summarize(runs):
    us = units(runs); out = {}
    for m, f in STATS.items():
        pt, arr = crossed(us, f); out[m] = {"mean": pt, "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]}
    per = {c: {"aligned": binary_auc(*us[c]["aligned"][1:]), "misaligned": binary_auc(*us[c]["misaligned"][1:])} for c in us}
    for c in per:
        per[c]["fairness"] = hm(per[c]["aligned"], per[c]["misaligned"])
    out["per_run"] = per; out["n_runs"] = len(us); return out


def gate():
    res = {}
    for name in ("DCSM", "ERM*"):
        runs = competitor(name); s = summarize(runs) if runs else {"n_runs": 0}
        fut = (P / "scores/dcsm/FUTILITY").exists() if name == "DCSM" else False
        s["target"] = TARGET[name]; s["futility_stop"] = fut
        if runs:
            s["gap_misaligned"] = s["misaligned"]["mean"] - TARGET[name]["misaligned"]
            if name == "DCSM":
                s["pass_0.05"] = (not fut) and len(runs) == 10 and abs(s["gap_misaligned"]) <= 0.05
                s["within_0.03"] = (not fut) and len(runs) == 10 and abs(s["gap_misaligned"]) <= 0.03
        s["their_logged_fairness_per_run"] = LOGGED_FAIR.get(name, {}); res[name] = s
    (RES / "gate.json").write_text(json.dumps(res, indent=1, default=str))
    g = res["DCSM"]
    md = ["# P11 — gate (A62; P11 machine)", "",
          "Their code (`f88bddb`, unchanged), frozen MedImageInsight features, 75 epochs, batch 64, 10 final runs (seeds 42–51); DCSM = "
          "`dataset_score_matching`, fairness selection, 50 GPSampler trials on validation; ERM* = `standard`, BCE selection. Each test "
          "set = 50 images. Means over runs with crossed run × image bootstrap 95 % CIs (10,000). Gate: |DCSM misaligned mean − 0.890| ≤ 0.05.", "",
          "| method | runs | aligned AUROC [CI] (paper) | **misaligned AUROC** [CI] (paper) | fairness score [CI] (paper) |", "|---|---|---|---|---|"]
    for name in ("DCSM", "ERM*"):
        s = res[name]
        if not s.get("n_runs"):
            md.append(f"| {name} | 0 | — | — | — |"); continue
        c = lambda m: f"{s[m]['mean']:.3f} [{s[m]['ci95'][0]:.3f}, {s[m]['ci95'][1]:.3f}] ({TARGET[name][m]:.3f})"
        md.append(f"| {name} | {s['n_runs']}{' (futility stop)' if s['futility_stop'] else ''} | {c('aligned')} | **{c('misaligned')}** | {c('fairness')} |")
    if g.get("n_runs"):
        md += ["", (f"**DCSM failed by futility after 1 run** (misaligned {g['per_run'][0]['misaligned']:.3f} < 0.640; A59/A62)." if g["futility_stop"] else
                    f"**Gate: DCSM misaligned mean {g['misaligned']['mean']:.3f} vs 0.890 → gap {g['gap_misaligned']:+.3f} → "
                    f"{'PASS' if g['pass_0.05'] else 'FAIL'}** (within 0.03: {'yes' if g['within_0.03'] else 'no'})."),
               f"Benchmark check (no gate): ERM* misaligned {res['ERM*']['misaligned']['mean']:.3f} vs 0.642, aligned "
               f"{res['ERM*']['aligned']['mean']:.3f} vs 0.898." if res["ERM*"].get("n_runs") else ""]
    md += ["", "Scores = their fp16 logits (their Trainer runs `precision=\"16-mixed\"`, matmul precision \"high\" — their settings); "
           "their logged AUROCs are reproduced exactly from the per-image files. Fairness here = harmonic mean of the two AUROCs; their logged "
           "fairness (computed on fp16-quantised probabilities, with ties) is shown beside.", "", "Per run (aligned / misaligned / fairness):", ""]
    for name in ("DCSM", "ERM*"):
        for c, v in res[name].get("per_run", {}).items():
            md.append(f"- {name} run {int(c) + 1} (seed {42 + int(c)}): {v['aligned']:.3f} / {v['misaligned']:.3f} / {v['fairness']:.3f}"
                      f" (their logged fairness {LOGGED_FAIR[name][int(c)]:.3f})")
    (RES / "gate.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def compare(roi):
    sfx = "" if roi == "template" else "_pi"
    g = json.loads((RES / "gate.json").read_text()); formal = bool(g["DCSM"].get("pass_0.05")) and roi == "template"
    dc = competitor("DCSM"); er = competitor("ERM*")
    A = pd.read_csv(RES / f"arms_scores{sfx}.csv.gz")
    methods = {"DCSM": dc, "ERM*": er}
    for name, q in A.groupby("method"):
        runs = {}
        for sd, x in q.groupby("seed"):
            sd = int(sd) if str(sd).isdigit() else str(sd)   # "all" = deterministic arm; 42-51 = arm d's seeds
            runs[sd] = x.rename(columns={})[["test_set", "Path", "label", "drain", "score"]]
        methods[name] = runs
    # per-method summaries (deterministic arms: one run)
    summ = {m: summarize({(k if not isinstance(k, str) else 0): v for k, v in r.items()}) for m, r in methods.items()}
    # paired differences vs DCSM, misaligned primary (+ aligned, fairness beside)
    cmp_rows = []
    for arm in ("a_mii_mask_cmc", "b_dino518_mask_cmc", "d_effb0_mask_cmc", "c_umte", "mask_alone_dino518", "erm_dino518", "ERM*"):
        if arm not in methods:
            continue
        r = methods[arm]; us = {}
        for i, d in dc.items():
            x = r.get(42 + i) if arm == "d_effb0_mask_cmc" else (r.get(i) if arm == "ERM*" else r.get("all", next(iter(r.values()))))
            if x is None:
                continue
            ua, ud = units({0: x})[0], units({0: d})[0]
            us[i] = {f"arm_{k}": v for k, v in ua.items()} | {f"dc_{k}": v for k, v in ud.items()}
        row = {"roi": roi, "arm": arm, "n_pairs": len(us), "in_holm_family": arm in ("a_mii_mask_cmc", "b_dino518_mask_cmc", "d_effb0_mask_cmc") and roi == "template"}
        for m in ("misaligned", "aligned", "fairness"):
            f = (lambda a, m=m: a[f"arm_{m}"] - a[f"dc_{m}"]) if m != "fairness" else \
                (lambda a: hm(a["arm_aligned"], a["arm_misaligned"]) - hm(a["dc_aligned"], a["dc_misaligned"]))
            pt, arr = crossed(us, f)
            row[f"delta_{m}"] = pt; row[f"ci95_{m}"] = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
            if m == "misaligned":
                row["p_boot"] = boot_p(arr); row["_arr"] = arr
        row["arm_mean_misaligned"] = summ[arm]["misaligned"]["mean"]; row["dcsm_mean_misaligned"] = summ["DCSM"]["misaligned"]["mean"]
        row["arm_mean_fairness"] = summ[arm]["fairness"]["mean"]; row["dcsm_mean_fairness"] = summ["DCSM"]["fairness"]["mean"]
        cmp_rows.append(row)
    o = pd.DataFrame(cmp_rows); fam = o[o.in_holm_family]
    o["p_holm"] = np.nan; o["holm_ci_lo"] = np.nan; o["holm_ci_hi"] = np.nan; o["beaten"] = None
    if len(fam):
        o.loc[fam.index, "p_holm"] = holm(fam.p_boot.tolist()); rank = fam.p_boot.rank(method="first").astype(int); m = len(fam)
        for i in fam.index:
            al = 0.05 / (m - rank[i] + 1)
            o.loc[i, "holm_ci_lo"] = float(np.quantile(o.at[i, "_arr"], al / 2)); o.loc[i, "holm_ci_hi"] = float(np.quantile(o.at[i, "_arr"], 1 - al / 2))
        o["beaten"] = [bool(r.holm_ci_lo > 0 and r.arm_mean_fairness >= r.dcsm_mean_fairness) if r.in_holm_family and formal else None
                       for _, r in o.iterrows()]
    o["tier"] = ["formal (gate passed)" if formal and r.in_holm_family else ("second-tier (descriptive; gate failed)" if r.in_holm_family else
                 ("secondary ROI, no verdict" if roi != "template" else "reported (not in the Holm family)")) for _, r in o.iterrows()]
    o.drop(columns=["_arr"]).to_json(RES / f"comparison{sfx}.json", orient="records", indent=1)
    o.drop(columns=["_arr"]).to_csv(RES / f"comparison{sfx}.csv", index=False, float_format="%.6f")
    arms_tab = [{"method": k, "n_runs": v["n_runs"], **{f"{m}_mean": v[m]["mean"] for m in STATS}, **{f"{m}_ci95": v[m]["ci95"] for m in STATS}} for k, v in summ.items()]
    pd.DataFrame(arms_tab).to_csv(RES / f"arms{sfx}.csv", index=False, float_format="%.6f")
    (RES / f"arms{sfx}.json").write_text(json.dumps(arms_tab, indent=1))
    lab = {"a_mii_mask_cmc": "a mask_cmc on MedImageInsight (Drain labels)", "b_dino518_mask_cmc": "b DINOv2 + mask_cmc (Drain labels)",
           "d_effb0_mask_cmc": "d EfficientNet-B0 + mask_cmc (Drain labels)", "c_umte": "c U-MtE (label-free; reported)",
           "mask_alone_dino518": "ROI masking alone (DINOv2 + logistic)", "erm_dino518": "ERM (DINOv2 unmasked + logistic)", "ERM*": "ERM* (their code)", "DCSM": "DCSM (their code)"}
    md = [f"# P11 — our arms vs DCSM (A62){' — SECONDARY ROI (per-image masks), no verdict' if roi != 'template' else ''}", "",
          f"Lung ROI: {'fixed population template (primary, A51/A62)' if roi == 'template' else 'per-image PSPNet masks (secondary)'}. "
          "Test sets: 50 aligned + 50 misaligned images. Means with crossed run × image bootstrap 95 % CIs (10,000). Heads selected on the "
          "validation fairness score (their criterion). DCSM and the arms a, b, d use the Drain labels for training/selection (information-matched, A62).", "",
          "| method | runs | aligned AUROC [CI] | **misaligned AUROC** [CI] | fairness score [CI] |", "|---|---|---|---|---|"]
    for k, v in summ.items():
        c = lambda m: f"{v[m]['mean']:.3f} [{v[m]['ci95'][0]:.3f}, {v[m]['ci95'][1]:.3f}]"
        md.append(f"| {lab.get(k, k)} | {v['n_runs']} | {c('aligned')} | **{c('misaligned')}** | {c('fairness')} |")
    md += ["", f"Differences vs DCSM (paired per DCSM run; Holm over the 3 arms a, b, d{'' if roi == 'template' else ' — not applied: secondary ROI'}):", "",
           "| arm | Δ misaligned [95 % CI] | Holm-adj. CI | p Holm | Δ aligned [CI] | Δ fairness [CI] | fairness ≥ DCSM | tier | beaten |",
           "|---|---|---|---|---|---|---|---|---|"]
    for _, r in o.iterrows():
        f = lambda m: f"{r[f'delta_{m}']:+.3f} [{r[f'ci95_{m}'][0]:+.3f}, {r[f'ci95_{m}'][1]:+.3f}]"
        hc = "—" if np.isnan(r.holm_ci_lo) else f"[{r.holm_ci_lo:+.3f}, {r.holm_ci_hi:+.3f}]"
        md.append(f"| {lab.get(r.arm, r.arm)} | {f('misaligned')} | {hc} | {'—' if np.isnan(r.p_holm) else f'{r.p_holm:.4f}'} | {f('aligned')} | "
                  f"{f('fairness')} | {'yes' if r.arm_mean_fairness >= r.dcsm_mean_fairness else 'no'} | {r.tier} | "
                  f"{'—' if r.beaten is None else ('**yes**' if r.beaten else 'no')} |")
    (RES / f"comparison{sfx}.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["gate", "compare"]); ap.add_argument("--roi", default="template")
    a = ap.parse_args()
    gate() if a.stage == "gate" else compare(a.roi)

"""P6b (PLDG, Yan et al. TMI 2025; A44, A45, A53, A54; machine 4): the gate, arm a on our PLDG runs, and arms a-d vs our PLDG.
Arm a mirrors P6's arm a (scripts/replication/p6_arms.py, imported unchanged): mask_cmc on the 768-d input of PLDG's classifier in
its own predict() (the prompted pass, forward_second) on lesion-masked images through their eval transform (Resize (224, 224),
ImageNet normalisation); one head per PLDG seed; class-balanced logistic regression, mask_cmc mode and C in {0.01, 0.1, 1, 10}
by validation AUROC (first maximum); artifact flags as A41. Arms b, c, d: their committed per-image test scores
(results/replication/epvt/arms/scores_test_bias1_0.9.csv.gz) and clean-check values, reused unchanged (A44).
Comparison: crossed seed x image bootstrap (wtss.replication_stats.paired_bootstrap, 10,000) vs PLDG's 5 seeds (arm a seed by
seed; b, c, d paired with every PLDG seed); Holm over the comparisons actually run (A53: 4 per bias level with 5 PLDG seeds);
Holm-adjusted CIs as p6_holm_ci.py. A bias level that fails the gate is second-tier (descriptive). Arm c (label-free) is the
information-matched comparison (A45).

Stages: gate (CPU) -> features_a (PLDG env, GPU) -> heads (ours, CPU) -> compare (ours, CPU)
    /workspace/envs/pldg/bin/python scripts/replication/p6b_pldg_arms.py --stage features_a --bias 1
    .venv/bin/python scripts/replication/p6b_pldg_arms.py --stage gate|heads|compare --bias 1 0.9
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "round8"), str(ROOT / "scripts" / "replication")]
import p6_arms as P   # noqa: E402  (unchanged P6 helpers: split, flags, ROI cache, masking, _Orig)

D = P.D
W = Path(os.environ.get("PLDG_W", str(P.W)))
RUNS = os.environ.get("PLDG_RUNS", "/workspace/runs")
OUT = Path(os.environ.get("PLDG_OUT", str(ROOT / "results" / "replication" / "pldg")))
EA = ROOT / "results" / "replication" / "epvt" / "arms"
TARGET = {1.0: 0.714, 0.9: 0.786}
ERM_FIG = {1.0: 0.653, 0.9: 0.762}
REUSED = ("b_dino518_mask_cmc", "c_umte", "d_effb0_mask_cmc")
ARM_A = "a_pldg_mask_cmc"


def run_dir(b, s):
    return f"{RUNS}/pldg_bias{P.bstr(b)}_1_seed{s}"


def seeds_done(b):
    return [s for s in range(5) if os.path.exists(f"{run_dir(b, s)}/pldg__test_bias_0_1.json")]


# ---------------------------------------------------------------------------------------------------------------- gate
def gate(biases):
    out = {}
    for b in biases:
        B = P.bstr(b); ss = seeds_done(b)
        t = [json.load(open(f"{run_dir(b, s)}/pldg__test_bias_{B}_1.json"))["roc_auc"] for s in ss]
        c = [json.load(open(f"{run_dir(b, s)}/pldg__test_bias_0_1.json"))["roc_auc"] for s in ss]
        best = []
        for s in ss:
            r = [json.loads(l) for l in open(f"{run_dir(b, s)}/results.jsonl")]
            v = [float(x) for x in [l.split("Val roc_auc: ")[1].split(" ")[0] for l in open(f"{run_dir(b, s)}/out.txt") if l.startswith("Epoch")]]
            best.append({"seed": s, "validations": len(v), "best_val_roc_auc": max(v),
                         "best_epoch": int(len(v) - 1 - v[::-1].index(max(v))), "last_step": r[-1]["step"] if r else None})
        m = float(np.mean(t)) if t else None
        out[B] = {"bias": b, "seeds": ss, "n_seeds": len(ss), "test_auroc_per_seed": t, "mean": m,
                  "sd": float(np.std(t, ddof=1)) if len(t) > 1 else None, "target": TARGET[b],
                  "gap": None if m is None else m - TARGET[b],
                  "pass_0.05": None if m is None or len(ss) < 5 else bool(abs(m - TARGET[b]) <= 0.05),
                  "within_0.03": None if m is None or len(ss) < 5 else bool(abs(m - TARGET[b]) <= 0.03),
                  "clean_test_bias_0_1_per_seed": c, "clean_mean": float(np.mean(c)) if c else None, "runs": best}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate.json").write_text(json.dumps(out, indent=1))
    s = pd.read_csv(EA / "scores_test_bias1_0.9.csv.gz")
    from sklearn.metrics import roc_auc_score
    erm = {b: float(np.mean([roc_auc_score(g.label, g.score) for _, g in s[(s.bias == b) & (s.method == "ERM")].groupby("seed")])) for b in (1.0, 0.9)}
    md = ["# P6b — PLDG reproduction gate (A44; machine 4)", "",
          "Our runs of the released PLDG skin trainer (`train_latent_epvt.py` @ 1dd9999, `Latent_EPVT`, 4 pseudo-domains, clustering "
          "at epochs 0 and 10, prompt length 4, batch 130 fp32, 100 epochs = 9,501 steps, patience 22 on `val_bias_<b>_1` ROC-AUC), "
          "best-validation checkpoint scored once on `test_bias_<b>_1`. Target = PLDG Fig. 8 (ERM digitised + PLDG−ERM label). "
          "Pass if |5-seed mean − target| ≤ 0.05 (A38/A44); also reported against 0.03.", "",
          "| bias | seeds | test AUROC per seed | mean (SD) | target | gap | pass (0.05) | within 0.03 | our ERM (5 seeds) | ERM in Fig. 8 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for B, g in out.items():
        if g["mean"] is None:
            md.append(f"| {B} | 0 | — | — | {g['target']:.3f} | — | not run | — | {erm[g['bias']]:.3f} | {ERM_FIG[g['bias']]:.3f} |"); continue
        md.append(f"| {B} | {g['n_seeds']} | {', '.join(f'{x:.3f}' for x in g['test_auroc_per_seed'])} | {g['mean']:.3f}"
                  f"{'' if g['sd'] is None else ' (%.3f)' % g['sd']} | {g['target']:.3f} | {g['gap']:+.3f} | "
                  f"{'—' if g['pass_0.05'] is None else ('**yes**' if g['pass_0.05'] else '**no**')} | "
                  f"{'—' if g['within_0.03'] is None else ('yes' if g['within_0.03'] else 'no')} | {erm[g['bias']]:.3f} | {ERM_FIG[g['bias']]:.3f} |")
    md += ["", "Per run: validations run, best validation ROC-AUC (epoch), clean AUROC on `test_bias_0_1` (reported, not part of the gate).", "",
           "| bias | seed | validations | best val ROC-AUC (epoch) | clean AUROC |", "|---|---|---|---|---|"]
    for B, g in out.items():
        for r, c in zip(g["runs"], g["clean_test_bias_0_1_per_seed"]):
            md.append(f"| {B} | {r['seed']} | {r['validations']} | {r['best_val_roc_auc']:.4f} ({r['best_epoch']}) | {c:.3f} |")
    md += ["", "A bias level with fewer than 5 seeds has no gate (A53: reported as partial, no verdict)."]
    (OUT / "gate.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


# ---------------------------------------------------------------------------------------------------- arm a (PLDG env)
def features_a(biases):
    import torch
    sys.path.insert(0, "/workspace/third_party/pldg")
    from domainbed import algorithms
    I, M, pos = P.cached(224)
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    ids0 = P.test0().image.tolist()
    for b in biases:
        sp = P.split(b)
        for s in seeds_done(b):
            out = W / f"pldg_a_bias{P.bstr(b)}_seed{s}.npz"
            if out.exists():
                continue
            c = torch.load(f"{run_dir(b, s)}/pldg.pkl", map_location="cpu", weights_only=False)
            # PLDG's trainer builds the model with dataset.num_domain = 5 (DG_Dataset); the checkpoint's model_num_domains is unused
            alg = algorithms.get_algorithm_class(c["args"]["algorithm"])(c["model_input_shape"], c["model_num_classes"], 5, c["model_hparams"])
            alg.load_state_dict(c["model_dict"]); alg.cuda().eval()
            F = []; h = alg.classifier.register_forward_hook(lambda m, i, o: F.append(i[0].float().cpu()))
            res = {}
            with torch.no_grad():
                for name, df in sp.items():
                    X = []
                    for s0 in range(0, len(df), 128):
                        js = [pos[i] for i in df.image.iloc[s0:s0 + 128]]
                        x = torch.from_numpy(np.stack([P.masked(I[j], M[j]) for j in js])).permute(0, 3, 1, 2).float() / 255
                        F.clear(); alg.predict(((x - mean) / std).cuda()); assert len(F) == 1; X.append(F[-1].numpy())   # classifier runs once: the prompted pass
                    res[f"X_{name}"] = np.concatenate(X)
                X = []
                for x, _ in torch.utils.data.DataLoader(P._Orig(ids0, 224), batch_size=128, shuffle=False, num_workers=12):
                    F.clear(); alg.predict(x.cuda()); X.append(F[-1].numpy())
                res["X_test0"] = np.concatenate(X); res["ids_test0"] = np.array(ids0, dtype="U")
            h.remove(); np.savez(out, **res); print("arm a", b, s, {k: v.shape for k, v in res.items()}, flush=True)
            del alg; torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------- heads (ours)
def _select_all(Xs, ys, A, modes, grid):
    """P6's _select (same fit, same selection rule), returning decision values for every non-fit/val set as well"""
    import candidates as CA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    best, sel = None, []
    for mode in modes:
        if mode is None:
            Z = Xs
        else:
            Q = np.concatenate([CA.cmc_directions(Xs["fit"], ys["fit"], A[:, j], mode) for j in range(A.shape[1])], 1)
            q, rr = np.linalg.qr(Q); Q = q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]
            Pj = CA.Projector(Q); Z = {s: Pj(v) for s, v in Xs.items()}
        for C in grid:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=0).fit(Z["fit"], ys["fit"])
            v = float(roc_auc_score(ys["val"], clf.decision_function(Z["val"])))
            sel.append({"mode": mode or "none", "C": C, "val_auroc": v})
            if best is None or v > best[1]:
                best = (clf, v, mode or "none", C, Z)
    clf, v, mode, C, Z = best
    return ({k: clf.decision_function(z) for k, z in Z.items() if k not in ("fit", "val")},
            {"mode": mode, "C": C, "val_auroc": v, "C_edge": "lowest" if C == grid[0] else "highest" if C == grid[-1] else ""}, sel)


def heads(biases):
    import candidates as CA
    from sklearn.metrics import roc_auc_score
    prev = pd.read_csv(EA / "scores_test_bias1_0.9.csv.gz")
    t0 = P.test0(); y0 = t0.label.to_numpy()
    rows, scores, sels, clean = [], [], [], []
    for b in biases:
        sp = P.split(b); used = P.used_flags(sp["fit"]); Afl = P.flags01(sp["fit"])[used].to_numpy().astype(int); B = P.bstr(b)
        ys = {s: sp[s].label.to_numpy() for s in sp}
        for s in seeds_done(b):
            f = W / f"pldg_a_bias{B}_seed{s}.npz"
            if not f.exists():
                continue
            z = np.load(f); assert list(z["ids_test0"]) == t0.image.tolist()
            sc, info, sel = _select_all({**{k: z[f"X_{k}"] for k in sp}, "test0": z["X_test0"]}, ys, Afl, CA.CMC_MODES, P.CS)
            rows.append({"bias": b, "arm": ARM_A, "pldg_seed": s, "flags": ",".join(used),
                         "test_auroc": float(roc_auc_score(ys["test"], sc["test"])), "clean_auroc": float(roc_auc_score(y0, sc["test0"])), **info})
            sels.append(pd.DataFrame(sel).assign(bias=b, arm=ARM_A, pldg_seed=s))
            scores.append(pd.DataFrame({"bias": b, "method": ARM_A, "seed": s, "image": sp["test"].image, "label": ys["test"], "score": sc["test"]}))
            clean.append(pd.DataFrame({"bias": b, "method": ARM_A, "seed": s, "image": t0.image, "label": y0, "score": sc["test0"]}))
        for s in seeds_done(b):
            for t, lst, df in ((f"test_bias_{B}_1", scores, sp["test"]), ("test_bias_0_1", clean, t0)):
                e = pd.read_csv(f"{run_dir(b, s)}/pldg__{t}.csv.gz").set_index("image").loc[df.image]
                lst.append(pd.DataFrame({"bias": b, "method": "PLDG", "seed": s, "image": df.image, "label": df.label.to_numpy(),
                                         "score": (e.logit1 - e.logit0).to_numpy()}))
        q = prev[(prev.bias == b) & prev.method.isin(REUSED + ("EPVT", "ERM"))]
        assert all(q[q.method == m].image.tolist() == sp["test"].image.tolist() * 5 for m in REUSED)
        scores.append(q[["bias", "method", "seed", "image", "label", "score"]])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "arm_a_heads.csv", index=False)
    pd.concat(scores).to_csv(OUT / "scores_test.csv.gz", index=False)
    pd.concat(clean).to_csv(OUT / "scores_test_bias_0_1.csv.gz", index=False)
    if sels:
        pd.concat(sels).to_csv(OUT / "arm_a_selection.csv", index=False)
    print(pd.DataFrame(rows).to_string() if rows else "no arm a features yet")


def replicates(seeds, n_boot=10000, seed=20260918, chunk=250):
    """= scripts/replication/p6_holm_ci.py replicates() (paired_bootstrap's loop, returning the replicates), copied because that
    file runs its P6 analysis on import"""
    from wtss.replication_stats import _metric
    rng = np.random.default_rng(seed)
    ids = sorted({str(i) for v in seeds.values() for i in v[0]}); pos = {k: j for j, k in enumerate(ids)}
    clusters = sorted(seeds); prep = {}
    for c in clusters:
        im, y, a, b = seeds[c]; fa, _ = _metric("auroc", y, a); fb, _ = _metric("auroc", y, b)
        prep[c] = (np.array([pos[str(i)] for i in im]), fa, fb)
    out = []
    for b0 in range(0, n_boot, chunk):
        B = min(chunk, n_boot - b0); Wt = rng.poisson(1.0, size=(B, len(ids))).astype(np.float64)
        cw = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=B).astype(float)
        vals = np.zeros((B, len(clusters)))
        for k, c in enumerate(clusters):
            idx, fa, fb = prep[c]; vals[:, k] = fa(Wt[:, idx]) - fb(Wt[:, idx])
        ok = ~np.isnan(vals)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(ok, vals, 0).__mul__(cw).sum(1) / np.where(ok, cw, 0).sum(1))
    arr = np.concatenate(out); return arr[np.isfinite(arr)]


# ------------------------------------------------------------------------------------------------------ compare (ours)
def compare(biases, interim=False):
    from sklearn.metrics import roc_auc_score
    from wtss.replication_stats import paired_bootstrap, holm, beaten
    g = json.loads((OUT / "gate.json").read_text())
    s = pd.read_csv(OUT / "scores_test.csv.gz")
    out = []
    for b in biases:
        B = P.bstr(b); x = s[s.bias == b]; pl = x[x.method == "PLDG"]; ss = sorted(pl.seed.unique())
        if not ss:
            continue
        formal_family = len(ss) == 5
        for arm in (ARM_A,) + REUSED:
            if arm == ARM_A and set(x[x.method == arm].seed.unique()) != set(ss):
                continue
            per = {}
            for sd in ss:
                a = x[(x.method == arm) & (x.seed == sd)]; e = pl[pl.seed == sd].set_index("image").loc[a.image]
                per[sd] = (a.image.tolist(), a.label.to_numpy(), a.score.to_numpy(), e.score.to_numpy())
            r = paired_bootstrap(per, "auroc"); arr = replicates(per)
            out.append({"bias": b, "arm": arm, "n_pldg_seeds": len(ss), "in_family": formal_family,
                        "tier": ("formal" if g[B]["pass_0.05"] else "second-tier (descriptive)") if formal_family else "partial (no verdict)",
                        "uses_artifact_labels": arm != "c_umte", "_arr": arr, **{k: v for k, v in r.items() if k != "seed_deltas"}})
    o = pd.DataFrame(out); fam = o[o.in_family]; m = len(fam)
    o["family_size"] = m; o["p_holm"] = np.nan; o["holm_level"] = np.nan; o["holm_ci_lo"] = np.nan; o["holm_ci_hi"] = np.nan
    if m:
        o.loc[fam.index, "p_holm"] = holm(fam.p_boot_two_sided.tolist())
        rank = fam.p_boot_two_sided.rank(method="first").astype(int)
        for i in fam.index:
            al = 0.05 / (m - rank[i] + 1); o.loc[i, "holm_level"] = 1 - al
            o.loc[i, "holm_ci_lo"] = float(np.quantile(o.at[i, "_arr"], al / 2)); o.loc[i, "holm_ci_hi"] = float(np.quantile(o.at[i, "_arr"], 1 - al / 2))
    o["beaten"] = [bool(beaten(r, r.p_holm)) if r.in_family and r.tier == "formal" else None for _, r in o.iterrows()]
    o["higher_mean_and_holm_ci_above_0_descriptive"] = [bool(r.ours_mean > r.theirs_mean and r.holm_ci_lo > 0 and r.p_holm < 0.05)
                                                         if r.in_family else None for _, r in o.iterrows()]
    o.drop(columns=["_arr"]).to_csv(OUT / "comparison.csv", index=False)
    md = ["# P6b — our arms vs our PLDG (A44, A45, A53, A55; machine 4)" + (" — INTERIM (bias 1 only)" if interim else ""), "",
          *(["**Interim (A55 order: bias 1 analysed before the bias-0.9 runs). Holm over the bias-1 comparisons only; the final "
             "table replaces this one: Holm over 8 if bias 0.9 completes 5 seeds, otherwise this family of 4 stands (A53).**", ""] if interim else []),
          "Test AUROC on `test_bias_<b>_1`, each arm scored once; crossed seed × image bootstrap (10,000) vs our PLDG's seeds "
          "(arm a seed by seed; arms b, c, d — committed P6 scores, unchanged — paired with every PLDG seed). "
          f"Holm over the {m} comparisons actually run (A53). 'beaten' = section 2 (higher mean, 95 % CI above 0, Holm p < 0.05), "
          "only where the bias level passed the gate; otherwise second-tier (descriptive).",
          "**Arm c (U-MtE, label-free) is the information-matched comparison (A45); arms a, b, d use artifact labels at training "
          "time, which PLDG does not use.**", "",
          "| bias | arm | labels | arm mean | PLDG mean | Δ [95 % CI] | Holm-adjusted CI | p (unadj.) | p Holm | tier | beaten |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in o.iterrows():
        hc = "—" if np.isnan(r.holm_ci_lo) else f"[{r.holm_ci_lo:+.3f}, {r.holm_ci_hi:+.3f}]"
        md.append(f"| {P.bstr(r.bias)} | {r.arm} | {'artifact labels' if r.uses_artifact_labels else '**label-free**'} | {r.ours_mean:.3f} | "
                  f"{r.theirs_mean:.3f} | {r.delta:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}] | {hc} | {r.p_boot_two_sided:.4f} | "
                  f"{'—' if np.isnan(r.p_holm) else f'{r.p_holm:.4f}'} | {r.tier} | "
                  f"{'—' if r.beaten is None else ('**yes**' if r.beaten else 'no')} |")
    erm = s[s.method == "ERM"]; ep = s[s.method == "EPVT"]
    md += ["", "Reference (committed P6 runs, 5 seeds): " + "; ".join(
        f"bias {P.bstr(b)}: ERM {np.mean([roc_auc_score(q.label, q.score) for _, q in erm[erm.bias == b].groupby('seed')]):.3f}, "
        f"EPVT {np.mean([roc_auc_score(q.label, q.score) for _, q in ep[ep.bias == b].groupby('seed')]):.3f}" for b in biases if len(erm[erm.bias == b]))]
    (OUT / "comparison.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    # reported clean check (A42 / A44: not part of the verdict)
    c = pd.read_csv(OUT / "scores_test_bias_0_1.csv.gz"); prevc = pd.read_csv(EA / "clean_check_bias1_0.9.csv"); rows = []
    for b in biases:
        x = c[c.bias == b]; pl = [roc_auc_score(q.label, q.score) for _, q in x[x.method == "PLDG"].groupby("seed")]
        if not pl:
            continue
        a = [roc_auc_score(q.label, q.score) for _, q in x[x.method == ARM_A].groupby("seed")]
        vals = {ARM_A: float(np.mean(a)) if a else None, **{m_: float(prevc[(prevc.bias == b) & (prevc.arm == m_)].clean_auroc_arm.iloc[0]) for m_ in REUSED}}
        for arm, v in vals.items():
            if v is None:
                continue
            rows.append({"bias": b, "arm": arm, "clean_auroc_arm": v, "clean_auroc_pldg": float(np.mean(pl)), "diff": v - float(np.mean(pl)),
                         "within_pldg_minus_0.01": bool(v >= np.mean(pl) - 0.01), "pldg_per_seed": pl, "arm_per_seed": a if arm == ARM_A else None})
    q = pd.DataFrame(rows); q.to_csv(OUT / "clean_check.csv", index=False)
    md = ["# P6b reported clean check (A42/A44; NOT part of the verdict) — AUROC on test_bias_0_1", "",
          "Models trained at the given bias; arms b, c, d values from `results/replication/epvt/arms/clean_check_bias1_0.9.csv` (unchanged).", "",
          "| bias (training) | arm | arm clean AUROC | PLDG clean AUROC | Δ | within PLDG − 0.01 |", "|---|---|---|---|---|---|"]
    md += [f"| {P.bstr(r.bias)} | {r.arm} | {r.clean_auroc_arm:.3f} | {r.clean_auroc_pldg:.3f} | {r['diff']:+.3f} | {'yes' if r['within_pldg_minus_0.01'] else 'no'} |" for _, r in q.iterrows()]
    (OUT / "clean_check.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gate", "features_a", "heads", "compare"], required=True)
    ap.add_argument("--bias", nargs="+", type=float, default=[1.0]); ap.add_argument("--interim", action="store_true")
    a = ap.parse_args()
    {"gate": lambda: gate(a.bias), "features_a": lambda: features_a(a.bias), "heads": lambda: heads(a.bias),
     "compare": lambda: compare(a.bias, a.interim)}[a.stage]()

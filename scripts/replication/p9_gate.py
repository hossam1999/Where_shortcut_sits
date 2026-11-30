"""P9 (SilverLining, A47 / A49) gate per setting: collect the released code's saved test outputs (test.npz, test_counter.npz) of
ERM and the three SilverLining variants (seeds 10, 11, 12), write per-image scores, and compare the 3-seed means with Table 1.

Metric (A49): counter-shortcut AUC = AUROC on the counter-shortcut half of test_counter (bias label != 0), as their
`auc_metrics.py` computes it (`auc_b<k>`; macro one-vs-rest AUROC of 2 logits = binary AUROC of logit1 - logit0). The clean half
(bias label 0) is reported beside. Selection value (their criterion): best clean-validation AUROC stored in best.pth.
Gate (A47, A38 tolerance): the setting's own variant (Spatial on pnu_spatial 0.93, Spectral on pnu_spectral 0.97, Both on
pnu_both 0.94) within 0.05 of Table 1 (also reported against 0.03); ERM beside as the benchmark check.

    /workspace/envs/silverlining/bin/python scripts/replication/p9_gate.py [--version released|paper] pnu_spatial [...]
Output: results/replication/silverlining/runs/scores_<setting>[_a52].csv.gz, gate_<setting>[_a52].{json,md}
--version paper (A52): the paper-version cleaning runs (/workspace/runs/slvr_a52[_loc]); ERM is not rerun (no cleaning), its row is
the released run's. Every output carries the A52 disclosure.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("/workspace/runs/slvr"); VERSION = "released"
DISCLOSURE = ("A52 disclosure: the paper-version cleaning was decided after two released-code seeds of pnu_spatial were seen; the "
              "change can only favour SilverLining (it removes the released code's destructive masking); the released code uses "
              "test-time bias labels (engine/slvr_utils.py:8-42, 115-122). A57 disclosure: the extension to three configurations "
              "(released defaults, released algorithm with the paper's settings, paper version) was decided after seeing released-"
              "algorithm results with the paper's settings; every added configuration can only favour SilverLining. This gate is "
              "one configuration (released algorithm, paper settings, A49); per A57 a setting counts as reproduced if any "
              "configuration passes.")
OUT = ROOT / "results/replication/silverlining"; (OUT / "runs").mkdir(parents=True, exist_ok=True)
SEEDS = (10, 11, 12)
METHODS = {"ERM": "erm", "SLVR (Spatial)": "slvr_spatial_erm", "SLVR (Spectral)": "slvr_spectral_erm",
           "SLVR (Both)": "slvr_spectral_then_spatial_erm"}
TABLE1 = {"pnu_spatial": {"ERM": 0.02, "SLVR (Spatial)": 0.93, "SLVR (Spectral)": 0.93, "SLVR (Both)": 0.95},
          "pnu_spectral": {"ERM": 0.70, "SLVR (Spatial)": 0.92, "SLVR (Spectral)": 0.97, "SLVR (Both)": 0.91},
          "pnu_both": {"ERM": 0.02, "SLVR (Spatial)": 0.91, "SLVR (Spectral)": 0.92, "SLVR (Both)": 0.94}}
GATE = {"pnu_spatial": "SLVR (Spatial)", "pnu_spectral": "SLVR (Spectral)", "pnu_both": "SLVR (Both)"}


def run_dir(setting, method, seed):
    root = RUNS
    if VERSION == "paper":
        root = Path("/workspace/runs/slvr" + ("_loc" if setting.endswith("_loc") else "")) if method == "ERM" else \
            Path("/workspace/runs/slvr_a52" + ("_loc" if setting.endswith("_loc") else ""))
    elif setting.endswith("_loc"):
        root = Path("/workspace/runs/slvr_loc")
    pat = f"{root}/s{seed}/{setting}_{METHODS[method]}_{seed}" + ("" if method == "ERM" else "_k*")
    d = sorted(glob.glob(pat)); assert len(d) == 1, (pat, d)
    return Path(d[0])


def main(settings):
    for st in settings:
        rows, per, missing = [], [], []
        for m in METHODS:
            for s in SEEDS:
                try:
                    d = run_dir(st, m, s)
                    assert (d / "test_counter.npz").exists()
                except AssertionError:
                    missing.append(f"{m} seed {s}"); continue   # not run on this machine (A57): listed, not imputed
                sel = float(torch.load(d / "best.pth", map_location="cpu", weights_only=False)["best_score"])
                r = {"setting": st, "method": m, "seed": s, "run": d.name, "val_clean_auroc_selected": sel}
                for split in ("test", "test_counter"):
                    z = np.load(d / f"{split}.npz", allow_pickle=True)
                    sc = z["op"][:, 1].astype(float) - z["op"][:, 0].astype(float)
                    y, b = z["y_r"].astype(int), z["y_b"].astype(int)
                    per.append(pd.DataFrame({"setting": st, "method": m, "seed": s, "split": split, "img_idx": z["img_idx"],
                                             "label": y, "bias_label": b, "score": sc}))
                    r[f"{split}_shortcut_half_auroc"] = roc_auc_score(y[b != 0], sc[b != 0])
                    r[f"{split}_clean_half_auroc"] = roc_auc_score(y[b == 0], sc[b == 0])
                    r[f"{split}_all_auroc"] = roc_auc_score(y, sc)
                    r[f"{split}_n"] = len(y)
                rows.append(r)
        r = pd.DataFrame(rows)
        sx = "_a52" if VERSION == "paper" else ""
        pd.concat(per).assign(version=VERSION).to_csv(OUT / "runs" / f"scores_{st}{sx}.csv.gz", index=False, float_format="%.6f")
        g = r.groupby("method", sort=False).agg(n_seeds=("seed", "size"), counter=("test_counter_shortcut_half_auroc", "mean"),
                                                counter_sd=("test_counter_shortcut_half_auroc", "std"),
                                                clean=("test_counter_clean_half_auroc", "mean"),
                                                val_sel=("val_clean_auroc_selected", "mean")).reset_index()
        g["table1"] = g.method.map(TABLE1.get(st, {})); g["gap"] = g.counter - g.table1
        gm = GATE.get(st, "SLVR (Spatial)"); gap = float(g.loc[g.method == gm, "gap"].iloc[0])
        res = {"setting": st, "version": VERSION, "disclosure": DISCLOSURE, "gate_method": gm, "ours_3seed_mean": float(g.loc[g.method == gm, "counter"].iloc[0]),
               "published": TABLE1.get(st, {}).get(gm, float("nan")), "gap": gap, "passes_0.05": abs(gap) <= 0.05, "passes_0.03": abs(gap) <= 0.03,
               "erm_check": {"ours": float(g.loc[g.method == "ERM", "counter"].iloc[0]), "published": TABLE1.get(st, {}).get("ERM", float("nan"))},
               "best_variant_by_validation": g[g.method != "ERM"].sort_values("val_sel", ascending=False).method.iloc[0],
               "per_method": g.to_dict("records"), "per_run": r.to_dict("records"), "missing_runs": missing,
               "n_seeds_per_method": r.groupby("method").size().to_dict()}
        (OUT / f"gate_{st}{sx}.json").write_text(json.dumps(res, indent=1, default=float))
        lab = "released code (A47/A49)" if VERSION == "released" else "PAPER-VERSION cleaning (A52)"
        L = [f"# P9 gate — {st} — {lab}", "", DISCLOSURE, "",
             f"Counter-shortcut AUROC = AUROC on the {int(r.test_counter_n.iloc[0]) // 2}-image counter-shortcut half of the 624-image "
             "counter test (A49); clean half beside. Seeds 10, 11, 12. Selection: best clean-validation AUROC (their code).", "",
             "| method | counter-shortcut AUROC (mean ± SD) | Table 1 | gap | clean half | selected clean-val AUROC |", "|---|---|---|---|---|---|"]
        for _, x in g.iterrows():
            L.append(f"| {x.method}{'' if x.n_seeds == 3 else f' ({x.n_seeds} seeds)'} | {x.counter:.3f} ± {x.counter_sd:.3f} | {x.table1:.2f} | {x.gap:+.3f} | {x.clean:.3f} | {x.val_sel:.3f} |")
        L += ["", f"**Gate ({gm} vs {res['published']:.2f}): gap {gap:+.4f} → {'PASS' if abs(gap) <= 0.05 else 'FAIL'} at 0.05; "
              f"{'pass' if abs(gap) <= 0.03 else 'fail'} at 0.03.** ERM check: {res['erm_check']['ours']:.3f} vs {res['erm_check']['published']:.2f}."
              + (" **Label: released code: not reproduced** (paper-code difference and test-time bias labels: see disclosure)." if VERSION == "released" and abs(gap) > 0.05 else ""),
              f"Best variant by validation (A51 (1)): {res['best_variant_by_validation']}"
              + (f" — provisional: runs missing on this machine (A57): {', '.join(missing)}." if missing else "."), "",
              "| run | seed | counter-shortcut | clean half | all 624 | test (aligned) shortcut half |", "|---|---|---|---|---|---|"]
        for _, x in r.iterrows():
            L.append(f"| {x.method} | {x.seed} | {x.test_counter_shortcut_half_auroc:.3f} | {x.test_counter_clean_half_auroc:.3f} | "
                     f"{x.test_counter_all_auroc:.3f} | {x.test_shortcut_half_auroc:.3f} |")
        (OUT / f"gate_{st}{sx}.md").write_text("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--version", default="released", choices=("released", "paper"))
    ap.add_argument("settings", nargs="+"); a = ap.parse_args(); VERSION = a.version; main(a.settings)

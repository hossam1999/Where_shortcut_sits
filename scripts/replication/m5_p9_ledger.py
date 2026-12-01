"""Machine 5: P9 run ledger (one row per finished SilverLining / ERM run on this machine: configuration, setting, seed, variant, steps
and minutes, the selected clean-validation AUROC and the test scores their code wrote once) + spend. Regenerated after every finished
run and committed. Any Python with numpy + scikit-learn + torch:
    .venv/bin/python scripts/replication/m5_p9_ledger.py
Output: results/replication/silverlining/m5_run_ledger.md
"""
import glob, json, time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; L = Path("/workspace/logs/p9m5")
START, RATE = 1796085445.88, 0.5781513
ROOTS = {"rd": "/workspace/runs/rd", "a49": "/workspace/runs/slvr", "a52": "/workspace/runs/slvr_a52", "loc": "/workspace/runs/slvr_loc",
         "rdloc": "/workspace/runs/rd_loc"}
V = {"slvr_spatial_erm": "SLVR (Spatial)", "slvr_spectral_erm": "SLVR (Spectral)", "slvr_spectral_then_spatial_erm": "SLVR (Both)", "erm": "ERM"}


def main():
    steps = [json.loads(x) for x in open(L / "steps.jsonl")] if (L / "steps.jsonl").exists() else []
    rows = []
    for cfg, root in ROOTS.items():
        for d in sorted(glob.glob(f"{root}/s*/*/test_counter.npz")):
            d = Path(d).parent; name = d.name
            if "_db_" in name:   # debiaser directories (their code also scores each debiaser; see diagnostics.md)
                continue
            algo = next(a for a in sorted(V, key=len, reverse=True) if f"_{a}_" in name + "_")
            st = name.split(f"_{algo}_")[0]; seed = int(name.split(f"_{algo}_")[1].split("_")[0])
            sel = float(torch.load(d / "best.pth", map_location="cpu", weights_only=False)["best_score"])
            z = np.load(d / "test_counter.npz", allow_pickle=True); s = z["op"][:, 1].astype(float) - z["op"][:, 0].astype(float)
            y, b = z["y_r"].astype(int), z["y_b"].astype(int)
            mins = sum(x["seconds"] for x in steps if x["cfg"] == cfg and x["setting"] == st and x["seed"] == seed and x["status"] == "done"
                       and x["tag"].endswith(f"{algo}_train")) / 60
            end = max([x["end_utc"] for x in steps if x["cfg"] == cfg and x["setting"] == st and x["seed"] == seed and x["tag"].endswith(f"{algo}_train")] or ["?"])
            rows.append((end, cfg, st, seed, V[algo], sel, roc_auc_score(y[b != 0], s[b != 0]), roc_auc_score(y[b == 0], s[b == 0]), mins))
    rows.sort()
    sp = (time.time() - START) / 3600 * RATE
    M = ["# P9 machine-5 run ledger (regenerated after every finished run)", "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}; spend US${sp:.2f} (rate US$0.578/h since 00:37:25 UTC; bandwidth added at the end).",
         "Counter = AUROC on the counter-shortcut half of test_counter (A49), written once by their code; clean = clean half. Final-stage "
         "minutes = the ERM-on-cleaned-data step (debiaser and cleaning steps are in /workspace/logs/p9m5/steps.jsonl). Configurations: "
         "rd = released defaults, a49 = paper settings, a52 = paper cleaning, loc / rdloc = location variant.", "",
         "| finished (UTC) | cfg | setting | seed | method | selected clean-val AUROC | counter | clean | final-stage min |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lab = r[4] + (" — added by machine 5, not registered" if (r[1] == "rd" and r[4] == "ERM") else "")
        M.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {lab} | {r[5]:.4f} | {r[6]:.4f} | {r[7]:.4f} | {r[8]:.1f} |")
    dec = [json.loads(x) for x in open(L / "decisions.jsonl")] if (L / "decisions.jsonl").exists() else []
    M += ["", "## Queue decisions (A59 futility, A60 budget / crash / memory)", ""] + [f"- {json.dumps(d)}" for d in dec]
    (ROOT / "results/replication/silverlining/m5_run_ledger.md").write_text("\n".join(M) + "\n"); print("\n".join(M[-len(dec) - 4 - len(rows):-len(dec) - 3]))


if __name__ == "__main__":
    main()

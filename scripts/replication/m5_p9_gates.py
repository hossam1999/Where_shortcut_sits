"""Machine 5, P9 gates for every SilverLining configuration (A57 verdict rule; A59 futility; A60 skips).

Configurations: rd = released defaults (A57 item 1; this machine), a49 = released algorithm with the paper's settings (A49; machine 3's
committed scores for pnu_spatial / pnu_spectral + this machine's pnu_both), a52 = paper-version cleaning (A52; this machine; ERM row =
the A49 ERM, which has no cleaning). Metric (A49): AUROC on the counter-shortcut half of test_counter; clean half beside; selection value
= their best.pth `best_score` (clean-validation AUROC). Gate per setting (A47): the setting's own variant (Spatial on pnu_spatial 0.93,
Spectral on pnu_spectral 0.97, Both on pnu_both 0.94), 3-seed mean within 0.05 (also reported vs 0.03). A configuration whose first seed
was > 0.25 below the published value is "failed by futility after 1 seed" (A59). A57: a setting counts as reproduced if any
configuration passes; the comparison target is the passing configuration (highest 3-seed mean clean-validation AUROC if several), else
second-tier against the best configuration run.

    /workspace/envs/silverlining/bin/python scripts/replication/m5_p9_gates.py
Output: results/replication/silverlining/gates.{json,csv,md}, runs/scores_<setting>_<cfg>.csv.gz (this machine's runs)
"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "results/replication/silverlining"
L = Path("/workspace/logs/p9m5")
ROOTS = {"rd": "/workspace/runs/rd", "a49": "/workspace/runs/slvr", "a52": "/workspace/runs/slvr_a52"}
CFG_LABEL = {"rd": "released defaults (A57: port.patch only; patch 7, K 1/128 / 1/128, alpha 0.5, 15 epochs)",
             "a49": "released algorithm, paper settings (A49: patch 14, K 1/128 / 1/256, beta 0.95, 20 epochs)",
             "a52": "paper-version cleaning (A52: class-mean top-k union masked identically on every image; A49 settings)"}
METHODS = {"ERM": "erm", "SLVR (Spatial)": "spatial", "SLVR (Spectral)": "spectral", "SLVR (Both)": "spectral_then_spatial"}
TABLE1 = {"pnu_spatial": {"ERM": 0.02, "SLVR (Spatial)": 0.93, "SLVR (Spectral)": 0.93, "SLVR (Both)": 0.95},
          "pnu_spectral": {"ERM": 0.70, "SLVR (Spatial)": 0.92, "SLVR (Spectral)": 0.97, "SLVR (Both)": 0.91},
          "pnu_both": {"ERM": 0.02, "SLVR (Spatial)": 0.91, "SLVR (Spectral)": 0.92, "SLVR (Both)": 0.94}}
GATE = {"pnu_spatial": "SLVR (Spatial)", "pnu_spectral": "SLVR (Spectral)", "pnu_both": "SLVR (Both)"}
SETTINGS = ("pnu_spatial", "pnu_spectral", "pnu_both")
NOT_RUN = {("a52", "pnu_spatial"): "not run (A59 item 3: its class-mean patch union covers 52 / 52 / 0 % of the \"R\" and 11 / 0 / 0 % of "
                                   "the \"L\" across seeds, so it cannot remove the shortcut)"}
DISCLOSURE = ("A52 disclosure: the paper-version cleaning was decided after two released-code seeds of pnu_spatial were seen; the change "
              "can only favour SilverLining; the released code uses test-time bias labels (engine/slvr_utils.py:8-42, 115-122). A57 "
              "disclosure: the extension to three configurations (released defaults, released algorithm with the paper's settings, paper "
              "version) was decided after seeing released-algorithm results with the paper's settings; every added configuration can only "
              "favour SilverLining. A59 disclosure: the futility rule and the reduced machine-5 order were decided after the A49 results and "
              "P8 sets 1-2 were seen; they only stop runs early and never change a run.")


def half_aucs(y, b, s):
    return (roc_auc_score(y[b != 0], s[b != 0]), roc_auc_score(y[b == 0], s[b == 0]), roc_auc_score(y, s))


def local_runs(cfg, st):
    rows, per = [], []
    for m, v in METHODS.items():
        if cfg == "a52" and m == "ERM":
            continue
        for s in (10, 11, 12):
            pat = f"{ROOTS[cfg]}/s{s}/{st}_{'erm' if v == 'erm' else f'slvr_{v}_erm'}_{s}" + ("" if v == "erm" else "_k*")
            d = glob.glob(pat)
            if len(d) != 1 or not Path(d[0], "test_counter.npz").exists():
                continue
            d = Path(d[0]); sel = float(torch.load(d / "best.pth", map_location="cpu", weights_only=False)["best_score"])
            r = {"cfg": cfg, "setting": st, "method": m, "seed": s, "run": d.name, "val_clean_auroc_selected": sel, "machine": 5}
            for split in ("test", "test_counter"):
                z = np.load(d / f"{split}.npz", allow_pickle=True)
                sc = z["op"][:, 1].astype(float) - z["op"][:, 0].astype(float); y, b = z["y_r"].astype(int), z["y_b"].astype(int)
                per.append(pd.DataFrame({"cfg": cfg, "setting": st, "method": m, "seed": s, "split": split, "img_idx": z["img_idx"],
                                         "label": y, "bias_label": b, "score": sc}))
                a, c, al = half_aucs(y, b, sc)
                r[f"{split}_shortcut_half_auroc"], r[f"{split}_clean_half_auroc"], r[f"{split}_all_auroc"] = a, c, al
            rows.append(r)
    return rows, per


def machine3_runs(st):
    gf = RES / f"gate_{st}.json"
    if not gf.exists():
        return [], []
    g = json.loads(gf.read_text()); sc = pd.read_csv(RES / "runs" / f"scores_{st}.csv.gz")
    rows = []
    for r in g["per_run"]:
        rows.append({"cfg": "a49", "setting": st, "method": r["method"], "seed": int(r["seed"]), "run": r["run"],
                     "val_clean_auroc_selected": r["val_clean_auroc_selected"], "machine": 3,
                     **{k: r[k] for k in r if k.endswith("_auroc")}})
    return rows, [sc.assign(cfg="a49")]


def main():
    dec = [json.loads(x) for x in open(L / "decisions.jsonl")] if (L / "decisions.jsonl").exists() else []
    runs, per = [], []
    for st in SETTINGS:
        r3, p3 = machine3_runs(st); runs += r3; per += p3
        for cfg in ROOTS:
            r, p = local_runs(cfg, st)
            if cfg == "a49":   # machine 3's committed runs take precedence; this machine adds only what machine 3 did not run
                have = {(x["method"], x["seed"]) for x in r3}
                keep = [x for x in r if (x["method"], x["seed"]) not in have]
                r = keep; p = [q for q in p if (q.method.iloc[0], q.seed.iloc[0]) not in have]
            runs += r; per += p
            if p:
                pd.concat(p).to_csv(RES / "runs" / f"scores_{st}_{cfg}_m5.csv.gz", index=False, float_format="%.6f")
    R = pd.DataFrame(runs)
    futile = {(d["cfg"], d["setting"]) for d in dec if d.get("event") == "futility check" and d["result"] != "continues"}
    rows = []
    for (cfg, st, m), g in R.groupby(["cfg", "setting", "method"], sort=False):
        pub = TABLE1[st][m]; mean = float(g.test_counter_shortcut_half_auroc.mean())
        rows.append({"cfg": cfg, "setting": st, "method": m, "gated_variant": GATE[st] == m, "n_seeds": len(g),
                     "seeds": ",".join(map(str, sorted(g.seed))), "counter_mean": mean,
                     "counter_sd": float(g.test_counter_shortcut_half_auroc.std()) if len(g) > 1 else float("nan"),
                     "clean_half_mean": float(g.test_counter_clean_half_auroc.mean()), "val_clean_mean": float(g.val_clean_auroc_selected.mean()),
                     "published": pub, "gap": mean - pub})
    T = pd.DataFrame(rows)
    gates = []
    for st in SETTINGS:
        for cfg in ("rd", "a49", "a52"):
            t = T[(T.cfg == cfg) & (T.setting == st) & (T.method == GATE[st])]
            if t.empty:
                status = NOT_RUN.get((cfg, st), "not run (see skipped runs: A59 futility / A60 budget)"); gates.append({"setting": st, "cfg": cfg, "status": status}); continue
            t = t.iloc[0]
            if (cfg, st) in futile:
                status = "failed by futility after 1 seed (A59)"
            elif t.n_seeds < 3:
                status = f"incomplete ({t.n_seeds} of 3 seeds; no gate)"
            else:
                status = "PASS" if abs(t.gap) <= 0.05 else "FAIL"
            gates.append({"setting": st, "cfg": cfg, "gated_variant": GATE[st], "n_seeds": int(t.n_seeds), "mean": t.counter_mean,
                          "sd": t.counter_sd, "published": t.published, "gap": t.gap, "passes_0.05": bool(t.n_seeds == 3 and abs(t.gap) <= 0.05),
                          "passes_0.03": bool(t.n_seeds == 3 and abs(t.gap) <= 0.03), "status": status})
    G = pd.DataFrame(gates)
    verdict = {}
    for st in SETTINGS:
        p = G[(G.setting == st) & (G.status == "PASS")]
        cands = T[(T.setting == st) & (T.method != "ERM")]
        if not p.empty:
            pc = cands[cands.cfg.isin(p.cfg) & (cands.n_seeds == 3)].sort_values("val_clean_mean", ascending=False).iloc[0]
            verdict[st] = {"reproduced": True, "passing_cfgs": p.cfg.tolist(), "target_cfg": pc.cfg, "target_variant": pc.method,
                           "rule": "A57: passing configuration; if several, highest 3-seed mean clean-validation AUROC (its best variant, A51 (1))"}
        elif cands.empty:
            verdict[st] = {"reproduced": False, "target_cfg": None, "target_variant": None, "rule": "no SilverLining run in this setting"}
        else:
            full = cands[cands.n_seeds == 3]
            pool = full if not full.empty else cands
            bc = pool.sort_values("val_clean_mean", ascending=False).iloc[0]
            verdict[st] = {"reproduced": False, "target_cfg": bc.cfg, "target_variant": bc.method,
                           "rule": "A57: no configuration passes -> second-tier, descriptive, against the best configuration run = highest "
                                   "mean clean-validation AUROC among variant runs with 3 seeds" + ("" if not full.empty else " (none had 3 seeds: best single-seed)")}
    skipped = [d for d in dec if str(d.get("event", "")).startswith(("skipped", "failed", "blocked"))]
    out = {"disclosure": DISCLOSURE, "configurations": CFG_LABEL, "gates": G.to_dict("records"), "per_method": T.to_dict("records"),
           "per_run": R.to_dict("records"), "setting_verdict": verdict, "decisions": dec, "skipped_or_failed": skipped}
    (RES / "gates.json").write_text(json.dumps(out, indent=1, default=float))
    T.to_csv(RES / "gates.csv", index=False, float_format="%.6f")
    M = ["# P9 SilverLining — gates of every configuration (machine 5; A47, A49, A52, A57, A59, A60)", "", DISCLOSURE, "",
         "Metric: AUROC on the counter-shortcut half (312 images) of the 624-image counter test (A49); clean half beside. Seeds 10, 11, 12. "
         "Selection: best clean-validation AUROC (their code). Gate: |3-seed mean − published| ≤ 0.05 (0.03 also reported).", "",
         "## Gates (the setting's own variant)", "", "| setting | configuration | seeds | mean ± SD | published | gap | 0.05 | 0.03 | status |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, g in G.iterrows():
        if "mean" not in g or pd.isna(g.get("mean")):
            M.append(f"| {g.setting} | {g.cfg} | — | — | | | | | {g.status} |"); continue
        sd = "" if pd.isna(g.sd) else f" ± {g.sd:.3f}"
        M.append(f"| {g.setting} | {g.cfg} | {int(g.n_seeds)} | {g['mean']:.3f}{sd} | {g.published:.2f} | {g.gap:+.3f} | "
                 f"{'pass' if g['passes_0.05'] else 'fail'} | {'pass' if g['passes_0.03'] else 'fail'} | {g.status} |")
    M += ["", "## Setting verdicts (A57)", ""]
    for st, v in verdict.items():
        M.append(f"- **{st}: {'REPRODUCED' if v['reproduced'] else 'not reproduced (second-tier)'}** — comparison target: {v['target_cfg']} "
                 f"{v['target_variant']} ({v['rule']}).")
    M += ["", "## Every configuration × method", "", "| setting | cfg | method | seeds | counter-shortcut mean ± SD | published | gap | clean half | clean-val (selected) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, t in T.sort_values(["setting", "cfg"]).iterrows():
        sd = "" if pd.isna(t.counter_sd) else f" ± {t.counter_sd:.3f}"
        lab = t.method + (" — added by machine 5, not registered (corner ERM for the location crossover)" if (t.cfg == "rd" and t.method == "ERM") else "")
        M.append(f"| {t.setting} | {t.cfg} | {lab} | {t.seeds} | {t.counter_mean:.3f}{sd} | {t.published:.2f} | {t.gap:+.3f} | "
                 f"{t.clean_half_mean:.3f} | {t.val_clean_mean:.4f} |")
    M += ["", "## Configurations", ""] + [f"- **{k}**: {v}" for k, v in CFG_LABEL.items()]
    M += ["", "## Skipped / failed runs (A59, A60)", ""] + ([f"- {json.dumps(s)}" for s in skipped] or ["- none recorded by the queue (see STATUS for runs not in the order)"])
    (RES / "gates.md").write_text("\n".join(M) + "\n"); print("\n".join(M))


if __name__ == "__main__":
    main()

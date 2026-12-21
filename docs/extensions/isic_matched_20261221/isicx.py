"""ISIC matched-baseline extension (POST HOC, EXPLORATORY). CPU only; saved predictions only.
P1: T4 vs Original PCBM / Remove / Retrain / Reweight / CBDebug on the five CBDebug ISIC trap-set splits (618 test images each).
P2: T4 vs DISC / ERM (P8 'their' rows) / CBDebug / Original / Reweight on the exact DISC-CBDebug common test intersection.
Bootstrap = T4B's (bench.weights / bench.ranks): one multinomial weight per unique image id per draw, shared across splits, seeds,
methods and both priorities; AUROC recomputed per split and seed; seeds averaged within split, splits averaged equally.
Paths from environment: KIT (T4 kit dir with bench.py), T4P (dir with cbd1-5.npz), CBDS (cbdebug_scores.csv.gz),
DISCS (P8 scores_test.csv.gz), SPL (dir with split{k}_{train,val,test}.csv), OUT. Stages: preflight | run"""
import os, sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["KIT"]); import bench as B
OUT = Path(os.environ["OUT"]); SPLITS = (1, 2, 3, 4, 5); P1M = ("Original", "Remove", "Retrain", "Reweight", "CBDebug"); P2M = ("DISC", "ERM", "CBDebug", "Original", "Reweight")
EXPECT = {"Original": 0.407547, "Remove": 0.445646, "Retrain": 0.405962, "Reweight": 0.544771, "CBDebug": 0.497585, "T4": 0.690283}
DRAWS = 20000; FAMILY = [("P1", m) for m in P1M] + [("P2", m) for m in P2M]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def j(rec):
    with open(OUT / "journal.jsonl", "a") as f: f.write(json.dumps({"utc": time.strftime("%F %T", time.gmtime()), **rec}, default=str) + "\n")
def auc(y, s): return float(B.ranks(np.asarray(y, float), np.asarray(s, float), np.ones((1, len(y))), False)[0])


def load():
    T = {}
    for k in SPLITS:
        z = np.load(Path(os.environ["T4P"]) / f"cbd{k}.npz", allow_pickle=False); T[k] = {n: z[n] for n in z.files}
    c = pd.read_csv(os.environ["CBDS"]); c["id"] = c.image.str.split(".").str[0]
    d = pd.read_csv(os.environ["DISCS"]); d = d[d.rule == "their"].copy()
    S = {k: {s: pd.read_csv(Path(os.environ["SPL"]) / f"split{k}_{s}.csv") for s in ("train", "val", "test")} for k in SPLITS}
    for k in SPLITS:
        for s in S[k]: S[k][s]["id"] = S[k][s].image.str.split(".").str[0]
    return T, c, d, S


def disc_partition(S, k):
    """P8 split(k, 'primary') rebuilt from the saved CBDebug-pipeline CSVs (which keep the trap-set test CSV row index)."""
    from sklearn.model_selection import train_test_split
    te = pd.concat([S[k]["val"], S[k]["test"]]).sort_values("Unnamed: 0").reset_index(drop=True); assert te["Unnamed: 0"].is_unique   # original trap-set row order = ascending source index (validated by the exact ordered iv / it match below)
    iv, it = train_test_split(np.arange(len(te)), test_size=0.8, random_state=0)
    assert (te.id.to_numpy()[iv] == S[k]["val"].id.to_numpy()).all() and (te.id.to_numpy()[it] == S[k]["test"].id.to_numpy()).all(), "CBDebug pipeline split differs from DISC rule"
    order = np.concatenate([iv, it]); test = te.iloc[order[:len(it)]]; val = te.iloc[order[len(it):]]
    return {"fit": set(S[k]["train"].id), "val": set(val.id), "test": list(test.id)}


def scores(T, c, d, k, ids):
    """dict column -> score vector aligned to ids, y."""
    out = {}; t = pd.Series(np.arange(len(T[k]["ids"])), index=T[k]["ids"].astype(str)); out["T4|0"] = T[k]["p"][t.loc[ids].to_numpy()]
    y = T[k]["y"][t.loc[ids].to_numpy()]
    for m in set(P1M) | {"CBDebug", "Original", "Reweight"}:
        for sd in (1, 2, 3):
            r = c[(c.split == k) & (c.method == m) & (c.seed == sd)].set_index("id"); assert r.index.is_unique and len(r) == 618
            out[f"{m}|{sd}"] = r.loc[ids, "score"].to_numpy(); assert (r.loc[ids, "label"].to_numpy() == y).all()
    for m in ("DISC", "ERM"):
        r = d[(d.trapset == k) & (d.method == m)].set_index("image_id"); assert r.index.is_unique and len(r) == 618
        if set(ids) <= set(r.index): out[f"{m}|0"] = r.loc[ids, "score"].to_numpy(); assert (r.loc[ids, "label"].to_numpy() == y).all()
    return y, out


def preflight():
    T, c, d, S = load(); rec = {"hashes": {p: sha(os.environ[e] if e in ("CBDS", "DISCS") else Path(os.environ[e]) / p) for e, p in (("CBDS", "cbdebug_scores.csv.gz"), ("DISCS", "scores_test.csv.gz"))}}
    rec["hashes"].update({f"cbd{k}.npz": sha(Path(os.environ["T4P"]) / f"cbd{k}.npz") for k in SPLITS}); rec["hashes"].update({f"split{k}_{s}.csv": sha(Path(os.environ["SPL"]) / f"split{k}_{s}.csv") for k in SPLITS for s in ("train", "val", "test")})
    lab = {}; per = {}; inter = {}; full = {}
    for k in SPLITS:
        ids = T[k]["ids"].astype(str); assert len(set(ids)) == len(ids) == 618 and set(ids) == set(S[k]["test"].id) and (ids == S[k]["test"].id.to_numpy()).all()
        assert not set(ids) & (set(S[k]["train"].id) | set(S[k]["val"].id)); assert ((T[k]["p"] >= 0) & (T[k]["p"] <= 1)).all()
        ys = S[k]["test"].set_index("id").loc[ids, "label"].to_numpy(); assert (ys == T[k]["y"]).all()
        for i, v in zip(ids, T[k]["y"]): assert lab.setdefault(i, int(v)) == v
        y, sc = scores(T, c, d, k, list(ids)); assert np.allclose(sc["CBDebug|1"], T[k]["base"][:, 0]) and np.allclose(np.column_stack([sc[f"CBDebug|{s}"] for s in (1, 2, 3)]), T[k]["base"])
        per[k] = {m: float(np.mean([auc(y, sc[f"{m}|{s}"]) for s in (1, 2, 3)])) for m in P1M}; per[k]["T4"] = auc(y, sc["T4|0"])
        P = disc_partition(S, k); dt = d[(d.trapset == k)]
        for m in ("DISC", "ERM"):
            r = dt[dt.method == m]; assert r.image_id.is_unique and len(r) == 618 and set(r.image_id) == set(P["test"]), f"DISC rows != DISC test partition ({m}, {k})"
            full.setdefault(m, []).append(auc(r.label, r.score))
        common = [i for i in ids if i in set(P["test"])]
        assert len(common) == len(set(common)) == 464, (k, len(common))
        assert not set(common) & (P["fit"] | P["val"]) and not set(common) & (set(S[k]["train"].id) | set(S[k]["val"].id))
        for m in ("DISC", "ERM"):
            r = dt[dt.method == m].set_index("image_id"); assert (r.loc[common, "label"].to_numpy() == S[k]["test"].set_index("id").loc[common, "label"].to_numpy()).all()
        inter[k] = {"n": len(common), "positives": int(S[k]["test"].set_index("id").loc[common, "label"].sum()), "disc_test_minus_common_in_cbd_val": len(set(P["test"]) & set(S[k]["val"].id)),
                    "cbd_test_minus_common_in_disc_val": len(set(ids) & P["val"])}
    means = {m: float(np.mean([per[k][m] for k in SPLITS])) for m in EXPECT}
    for m, v in EXPECT.items(): assert round(means[m], 6) == v, (m, means[m], v)
    fm = {m: float(np.mean(v)) for m, v in full.items()}; assert round(fm["DISC"], 3) == 0.489 and round(fm["ERM"], 3) == 0.507, fm
    rec.update(n_unique_test_images=len(lab), per_split=per, means=means, p8_full_means=fm, p8_full_per_set=full, intersection=inter, labels_consistent_across_splits=True,
               score_orientation="higher = positive (malignant) for every method, as in the original analyses (AUROC computed without flipping)",
               seeds={"T4": "deterministic (single)", **{m: [1, 2, 3] for m in P1M}, "DISC": "single run (their protocol)", "ERM": "single run"},
               p8_gate="FAILED (published-value agreement: DISC 0.551, ERM 0.364; reproduced 0.489 / 0.507) — preserved")
    assert len(lab) == 975
    (OUT / "agg/preflight.json").write_text(json.dumps(rec, indent=1)); j({"event": "preflight PASS", "means": means, "p8": fm}); print(json.dumps({k: rec[k] for k in ("means", "p8_full_means", "intersection", "n_unique_test_images")}, indent=1))


def run():
    T, c, d, S = load(); allids = np.concatenate([T[k]["ids"].astype(str) for k in SPLITS]); off = {k: i * 618 for i, k in enumerate(SPLITS)}
    blocks = {}
    for k in SPLITS:
        ids = list(T[k]["ids"].astype(str)); y, sc = scores(T, c, d, k, ids); blocks[("P1", k)] = (y, sc, np.arange(618) + off[k])
        P = disc_partition(S, k); common = [i for i in ids if i in set(P["test"])]; pos = pd.Series(np.arange(618), index=ids).loc[common].to_numpy()
        y2, sc2 = scores(T, c, d, k, common); blocks[("P2", k)] = (y2, sc2, pos + off[k])
    cols = {"P1": ["T4|0"] + [f"{m}|{s}" for m in P1M for s in (1, 2, 3)], "P2": ["T4|0", "DISC|0", "ERM|0"] + [f"{m}|{s}" for m in ("CBDebug", "Original", "Reweight") for s in (1, 2, 3)]}
    res = {pr: [] for pr in cols}; t0 = time.time()
    for W in B.weights(allids, DRAWS):
        for pr in cols:
            per = []
            for k in SPLITS:
                y, sc, cix = blocks[(pr, k)]; w = W[:, cix]; per.append(np.column_stack([B.ranks(y.astype(float), sc[col], w, False) for col in cols[pr]]))
            res[pr].append(np.stack(per, 1))
    res = {pr: np.concatenate(v) for pr, v in res.items()}          # draws x splits x columns; row 0 = point
    def method_split(pr, m):
        ix = [i for i, col in enumerate(cols[pr]) if col.split("|")[0] == m]; return res[pr][:, :, ix].mean(2)      # seeds averaged within split
    out = {"settings": {"draws": DRAWS, "seed": B.SEED, "weights": "bench.weights: multinomial over 975 unique image ids, shared across splits/seeds/methods/priorities",
                        "family": [f"{p}:T4-{m}" for p, m in FAMILY], "family_size": len(FAMILY), "adjusted": "Bonferroni two-sided percentile (0.25 / 99.75) and Holm on bootstrap p"}, "P1": {}, "P2": {}}
    pvals = {}
    for pr, ms in (("P1", P1M), ("P2", P2M)):
        t4 = method_split(pr, "T4"); out[pr]["T4"] = {"per_split": t4[0].tolist(), "mean": float(t4[0].mean())}
        for m in ms:
            b = method_split(pr, m); dd = t4.mean(1) - b.mean(1); ok = np.isfinite(t4).all(1) & np.isfinite(b).all(1); u = dd[1:][ok[1:]]
            p = float(min(1., 2 * (1 + min((u <= 0).sum(), (u >= 0).sum())) / (1 + len(u)))); pvals[(pr, m)] = p
            out[pr][m] = {"per_split": b[0].tolist(), "mean": float(b[0].mean()), "delta": float(dd[0]), "per_split_delta": (t4[0] - b[0]).tolist(),
                          "ci95": np.quantile(u, [.025, .975]).tolist(), "ci_bonf10": np.quantile(u, [.0025, .9975]).tolist(), "p_raw": p,
                          "valid_draws": int(len(u)), "undefined_draws": int((~ok[1:]).sum()), "lower_tail": int((u <= 0).sum()), "upper_tail": int((u >= 0).sum()),
                          "leave_one_split_out_delta": [float(np.delete(t4[0] - b[0], i).mean()) for i in range(5)]}
            if pr == "P1": out[pr][m]["seed_per_split"] = {s: [float(res[pr][0, i, cols[pr].index(f"{m}|{s}")]) for i in range(5)] for s in (1, 2, 3)}
    order = sorted(pvals, key=pvals.get); run_max = 0.0
    for r, key in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - r) * pvals[key])); out[key[0]][key[1]]["p_holm"] = run_max
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT / "agg/isicx_results.json", "w"), indent=1)
    rows = [{"priority": pr, "comparator": m, "comparator_mean_auroc": out[pr][m]["mean"], "t4_mean_auroc": out[pr]["T4"]["mean"], "delta": out[pr][m]["delta"],
             "ci95_lo": out[pr][m]["ci95"][0], "ci95_hi": out[pr][m]["ci95"][1], "bonf10_lo": out[pr][m]["ci_bonf10"][0], "bonf10_hi": out[pr][m]["ci_bonf10"][1],
             "p_raw": out[pr][m]["p_raw"], "p_holm": out[pr][m]["p_holm"], "valid_draws": out[pr][m]["valid_draws"], "undefined_draws": out[pr][m]["undefined_draws"],
             "loso_min": min(out[pr][m]["leave_one_split_out_delta"]), "loso_max": max(out[pr][m]["leave_one_split_out_delta"])} for pr, ms in (("P1", P1M), ("P2", P2M)) for m in ms]
    pd.DataFrame(rows).to_csv(OUT / "agg/isicx_contrasts.csv", index=False)
    ps = [{"priority": pr, "method": m, **{f"split{k}": out[pr][m]["per_split"][i] for i, k in enumerate(SPLITS)}, "mean": out[pr][m]["mean"]} for pr, ms in (("P1", ("T4",) + P1M), ("P2", ("T4",) + P2M)) for m in ms]
    pd.DataFrame(ps).to_csv(OUT / "agg/isicx_per_split.csv", index=False)
    j({"event": "run complete", "seconds": out["seconds"]}); print(pd.DataFrame(rows).round(4).to_string()); print(pd.DataFrame(ps).round(4).to_string())
    forest(rows)


def forest(rows):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    lab = {"Original": "Original PCBM", "Remove": "Concept removal", "Retrain": "Removal + retrain", "Reweight": "Removal + reweight", "CBDebug": "CBDebug", "DISC": "DISC (P8 repro.)", "ERM": "ERM (DISC baseline)"}
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200); yy = []; names = []
    for i, r in enumerate(rows):
        y = len(rows) - i + (0.6 if r["priority"] == "P1" else 0)
        ax.plot([r["bonf10_lo"], r["bonf10_hi"]], [y, y], color="#9aa5b1", lw=1.2, solid_capstyle="butt")
        ax.plot([r["ci95_lo"], r["ci95_hi"]], [y, y], color="#1f4e79", lw=3, solid_capstyle="butt"); ax.plot(r["delta"], y, "o", color="#1f4e79", ms=5)
        yy.append(y); names.append(f"{lab[r['comparator']]}")
    ax.axvline(0, color="#333", lw=0.8, ls="--"); ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("T4 minus comparator, mean AUROC over 5 trap-set splits", fontsize=8); ax.tick_params(axis="x", labelsize=8)
    top = max(yy); tr = ax.get_yaxis_transform()
    ax.text(0.02, top + 0.7, "Full ISIC test sets (618 images per split)", fontsize=8, weight="bold", transform=tr, backgroundcolor="white")
    ax.text(0.02, 5.7, "DISC–CBDebug common test intersection (464 per split)", fontsize=8, weight="bold", transform=tr, backgroundcolor="white")
    ax.set_ylim(0.3, top + 1.3); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Paired bootstrap: thick = 95 % CI, thin = Bonferroni (10 contrasts)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "agg/forest_isic_matched.png"); fig.savefig(OUT / "agg/forest_isic_matched.pdf")


if __name__ == "__main__": {"preflight": preflight, "run": run}[sys.argv[1]]()

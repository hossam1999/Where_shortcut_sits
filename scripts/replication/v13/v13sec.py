"""v13 secondary analyses (docs/PREREGISTRATION_V13.md §6.5); run only after `v13.py score`.  Each command scores once.
    python v13sec.py overlap   T2 / T3 re-analysed without the images flagged by DermFM-Zero's released overlap audit (all arms)
    python v13sec.py padcv     PAD patient-disjoint 5-fold assessment, every method refit on identical grouped splits
Never selection-relevant."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import v13 as V
import boot

DEDUP = Path("/workspace/third_party/DermFM-Zero/data_deduplication/results_released/zero-shot-benchmark")
CV = V.W / "padcv"; CV.mkdir(parents=True, exist_ok=True)


def once(name):
    m = V.MARK / f"{name}.started"
    if m.exists(): sys.exit(f"refusing: {m} exists")
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


def done(name): (V.MARK / f"{name}.done").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


def flagged():
    out = set()
    for f in ("HAM-official-7-zero-shot", "pad-zero-shot"):
        o = pd.read_csv(DEDUP / f / "overlaps.csv"); out |= set(o.downstream_image.str.split("/").str[-1].str.rsplit(".", n=1).str[0])
    return out


def overlap():
    once("overlap"); fl = flagged(); S = pd.read_csv(V.RES / "confirmation_scores.csv.gz"); rows = []
    S["stem"] = S.image.str.rsplit(".", n=1).str[0]
    for test in V.TASKS:
        s = S[(S.test == test) & ~S.stem.isin(fl)]; arms = list(s.arm.unique()); K = len([c for c in s.columns if c.startswith("p") and c[1:].isdigit()])
        base = s[s.arm == "A"].set_index("image"); y = base.label.to_numpy(); cl = base.cluster.to_numpy(); FB = boot.FoldBoot([(y, cl)])
        P = {a: s[s.arm == a].set_index("image").loc[base.index][[f"p{c}" for c in range(K)]].to_numpy() for a in arms}
        n_ex = int(S[(S.test == test) & (S.arm == "A")].stem.isin(fl).sum())
        for b in [a for a in arms if a != "A"]:
            r = FB.contrast([P["A"]], [P[b]], alpha=0.05); rows.append({"test": test, "arm": "A", "comparator": b, "n_excluded": n_ex, "n": len(y), **V.acc_row(r)})
    R = pd.DataFrame(rows); R.to_csv(V.RES / "overlap_sensitivity.csv", index=False); print(R.round(4).to_string(), flush=True); done("overlap")


def folds():
    from sklearn.model_selection import StratifiedGroupKFold
    d = V.e7_meta("PAD"); f = np.empty(len(d), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(d)), d.label, d.cluster)): f[te] = k
    d["fold"] = f; return d


def padcv():
    import e7, v13open
    once("padcv"); d = folds(); keys = list(d.image); b = V.gr("pad", keys); b["L"] = V.V11.L("pad_e7", keys)
    y = d.label.to_numpy(); K = int(y.max()) + 1
    # audit (label-free except class support)
    sh = d.image_path.map(lambda p: hashlib.sha256(open(V.W.parent / "p1_dermfmzero/lp" / p.replace("data/", "", 1), "rb").read()).hexdigest())
    ex = d.assign(sha=sh).groupby("sha").cluster.nunique(); g = b["G"] / np.linalg.norm(b["G"], axis=1, keepdims=True); S = g @ g.T
    np.fill_diagonal(S, 0); cl = d.cluster.to_numpy(); near = np.argwhere(np.triu(S >= 0.98) & (cl[:, None] != cl[None, :]))
    audit = {"exact_duplicate_groups_across_patients": int((ex > 1).sum()), "near_duplicate_pairs_across_patients_cos098": int(len(near)),
             "fold_class_support": {int(k): {int(c): int(n) for c, n in d[d.fold == k].label.value_counts().sort_index().items()} for k in range(5)},
             "fold_patients": {int(k): int(d[d.fold == k].cluster.nunique()) for k in range(5)}}
    json.dump(audit, open(V.RES / "padcv_audit.json", "w"), indent=1); print("AUDIT", audit, flush=True)
    oof = {a: np.zeros((len(d), K)) for a in ("A", "G+L tuned", *e7.MODELS, "DermFM-Zero-Open")}; log = []; fl = []
    for k in range(5):
        sp = np.where(d.fold == k, "test", np.where(d.fold == (k + 1) % 5, "val", "train"))
        csv = CV / f"fold{k}.csv"; d.assign(split=sp)[["image_path", "label", "split", "diag"]].to_csv(csv, index=False)
        idx = {s: np.flatnonzero(sp == s) for s in ("train", "val", "test")}; te = idx["test"]; tn = np.array(keys)[te]
        for arm in ("A", "G+L tuned"):
            best = None
            for a in V.ALPHAS:
                for Cc in V.CS:
                    m = V.fit(arm, b, y, idx["train"], a, Cc); v = float((V.proba(m, arm, b, idx["val"]).argmax(1) == y[idx["val"]]).mean())
                    log.append({"fold": k, "arm": arm, "alpha": a, "C": Cc, "val_acc": v, "converged": m.converged})
                    if best is None or v > best[0]: best = (v, a, Cc, m)
            oof[arm][te] = V.proba(best[3], arm, b, te); print("CV", k, arm, best[:3], flush=True)
        for mo in e7.MODELS:
            _, pred = e7.their(mo, csv, f"v13cv{k}_{mo}"); oof[mo][te] = e7.probs_of(pred, tn)
        _, pred = v13open.their(str(csv), f"cv{k}"); oof["DermFM-Zero-Open"][te] = e7.probs_of(pred, tn)
        fl.append((y[te], cl[te], te))
    pd.DataFrame(log).to_csv(V.RES / "padcv_candidates.csv", index=False)
    sc = pd.concat([pd.DataFrame({"arm": a, "fold": d.fold, "image": keys, "cluster": cl, "label": y, **{f"p{c}": P[:, c] for c in range(K)}}) for a, P in oof.items()])
    sc.to_csv(V.RES / "padcv_scores.csv.gz", index=False)
    FB = boot.FoldBoot([(f[0], f[1]) for f in fl]); rows = []
    for bb in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B", "DermFM-Zero-Open", "G+L tuned"):
        r = FB.contrast([oof["A"][f[2]] for f in fl], [oof[bb][f[2]] for f in fl], alpha=0.05)
        rows.append({"arm": "A", "comparator": bb, **V.acc_row(r)})
    R = pd.DataFrame(rows); R["p_holm"] = V.V11_holm(R.p); R["verdict"] = np.where((R["diff"] > 0) & (R.p_holm < 0.05), "beaten", "not beaten")
    R.to_csv(V.RES / "padcv.csv", index=False); print(R.round(4).to_string(), flush=True); done("padcv")


if __name__ == "__main__":
    {"overlap": overlap, "padcv": padcv}[sys.argv[1]]()

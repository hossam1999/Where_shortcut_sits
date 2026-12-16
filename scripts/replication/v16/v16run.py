"""v16 runner (docs/PREREGISTRATION_V16.md).  Main venv; the prototype (v16.py, compare_v16.py, pilot.py) is used unchanged.
    python v16run.py freeze   locked roster / cells, fold hashes, code hashes, settings -> results/v16/frozen.json (no fit)
    python v16run.py score    one-time (marker scored/all.started before any test or held-out prediction): E7 HAM / PAD fits, the
                              grouped PAD refits of every core method, all predictions saved, then the single joint analysis
Features, fold CSVs and official-probe outputs stay in /workspace/data/v16."""
import hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v14"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1")]
import v16 as P
import compare_v16 as CV
import pilot as PL
import v13 as V
import v14core as K14

W = Path("/workspace/data/v16"); (W / "cv").mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/v16"; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
META = "/workspace/data/p27_padufes/metadata.csv"
TEST = {"HAM": "T2", "PAD": "T3"}; E7SET = {"HAM": (1.0, 10.0), "PAD": (1.0, 1.0)}
CONS, RANK = 0.25, 0.05
CORE_E7 = {"Open": ("v13", "DermFM-Zero-Open"), "DermLIP_ViT": ("v13", "DermLIP_ViT-B-16"), "DermLIP_PanDerm": ("v13", "DermLIP_PanDerm-B"),
           "G": ("v13", "G"), "GL": ("v13", "G+L tuned"), "GL_at_A": ("v13", "G+L @A"), "V13_A": ("v13", "A"), "V14": ("v14", "v14")}
EXTRA_E7 = {"v8": ("v8", "v8"), "v8L": ("v8", "v8L"), "v9": ("v9", "v9"),
            **{f"v11_{a}": ("v11", a) for a in ("A", "A-small", "A|wf1-selection", "G", "G+Lm", "G+Lz", "L", "P+L")},
            "v13_A-shuffled": ("v13", "A-shuffled"), "v13_G+R": ("v13", "G+R"), "v13_L": ("v13", "L"),
            "v14_unmatched": ("v14", "v14 control: unmatched retrieval"), "v14_views_averaged": ("v14", "v14 control: matched, views averaged")}
PAD_ONLY = {"v11_A|G from P27 copies": ("v11", "A|G from P27 copies")}
SCORES = {"v8": "results/v8/confirmation_scores.csv.gz", "v9": "results/v9/confirmation_T1-T3_scores.csv.gz",
          "v10": "results/v10/confirmation_scores.csv.gz", "v11": "results/v11/confirmation_scores.csv.gz",
          "v12": "results/v12/confirmation_scores.csv.gz", "v13": "results/v13/confirmation_scores.csv.gz",
          "v14": "results/v14/confirmation_scores.csv.gz"}
ABL = {"GL (v16 solver)": (0.0, 0.0), "consistency only": (CONS, 0.0), "ranking only": (0.0, RANK), "V16": (CONS, RANK)}


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def frame(ds):
    """E7 rows in v13 order with label, cluster (HAM lesion / PAD patient key), lesion and patient IDs."""
    d, b, y, idx = V.task_data(TEST[ds])
    if ds == "PAD":
        pats, les = PL.align_pad(list(d.image), d.cluster.to_numpy(), pd.read_csv(META, dtype=str))
    else:
        les = d.cluster.astype(str).to_numpy(); pats = None
    return d, b, y, idx, les, pats


def saved(ver, arm, test, names):
    s = pd.read_csv(ROOT / SCORES[ver]); s = s[(s.test == test) & (s.arm == arm)].set_index("image")
    assert s.index.is_unique and set(names) <= set(s.index), (ver, arm, test)
    s = s.loc[list(names)]; K = 6 if test == "T3" else 7
    return s[[f"p{c}" for c in range(K)]].to_numpy(), s.label.to_numpy()


def roster():
    """Locked cells: protocol -> {name: source}.  v10 / v12 included only if their T2 / T3 predictions exist at freeze."""
    e7 = dict(CORE_E7, **EXTRA_E7)
    for ver in ("v10", "v12"):
        f = ROOT / SCORES[ver]
        if f.exists():
            arms = pd.read_csv(f, usecols=["test", "arm"]); arms = arms[arms.test.isin(["T2", "T3"])].arm.unique()
            for a in arms:
                if a not in ("DermLIP_ViT-B-16", "DermLIP_PanDerm-B"): e7[f"{ver}_{a}"] = (ver, a)
    return {"HAM": e7, "PAD": dict(e7, **PAD_ONLY), "PAD_grouped": {k: "refit in fold" for k in CORE_E7}}


def freeze():
    fz = RES / "frozen.json"
    if fz.exists(): sys.exit("refusing: frozen.json exists")
    d = V.e7_meta("PAD"); y = d.label.to_numpy(); fo = np.full(len(d), -1)
    for k, (tr, va, te) in enumerate(P.patient_folds(y, d.cluster.astype(str).to_numpy())): fo[te] = k
    import v13sec; assert (fo == v13sec.folds().fold.to_numpy()).all()
    R = roster()
    for ds in ("HAM", "PAD"):                                   # every saved E7 cell must load and align now (labels only)
        names = list(V.e7_meta(ds).query("split == 'test'").image)
        for n, (ver, arm) in R[ds].items():
            p, lab = saved(ver, arm, TEST[ds], names); assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5), n
    reg = subprocess.run(["git", "log", "-1", "--format=%H", "--", "docs/PREREGISTRATION_V16.md"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    fr = {"frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "registration_commit": reg,
          "settings": {"consistency": CONS, "ranking": RANK, "e7_alpha_C": E7SET, "grouped": "G+L selection per fold (v13 grid, accuracy)"},
          "roster": {k: {n: list(v) if isinstance(v, tuple) else v for n, v in r.items()} for k, r in R.items()},
          "n_cells": int(sum(len(r) for r in R.values())), "fold_assignment_sha1": hashlib.sha1(fo.tobytes()).hexdigest(),
          "code_sha256": {p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
          "pilot_log_sha256": sha("/workspace/logs/v16_pilot.log"), "scores_sha256": {v: sha(ROOT / f) for v, f in SCORES.items() if (ROOT / f).exists()}}
    json.dump(fr, open(fz, "w"), indent=1); print("V16_FROZEN cells", fr["n_cells"], flush=True)


# ------------------------------------------------------------------ fitting helpers
def v16fit(b, y, rows, les, pats, alpha, C, cons, rank, shuffle=False):
    l, p = les[rows], (None if pats is None else pats[rows])
    if shuffle:                                                  # diagnostic: (patient, lesion) keys permuted within diagnosis
        rng = np.random.default_rng(16); key = np.array([f"{a}|{c}" for a, c in zip(p if p is not None else l, l)]); yy = y[rows]
        for c in np.unique(yy):
            ix = np.flatnonzero(yy == c); key[ix] = key[ix][rng.permutation(len(ix))]
        p = np.array([k.split("|")[0] for k in key]) if p is not None else None; l = np.array([k.split("|")[1] for k in key])
    if pats is None: rank = 0.0
    return P.fit(b["G"][rows], b["L"][rows], y[rows], l, p, C=C, alpha=alpha, consistency=cons, ranking=rank)


def select(arm, b, y, tr, va):
    bl, ua, rb, _ = V.ARMS[arm]; best = None
    for a in (V.ALPHAS if ua else (None,)):
        for Cc in V.CS:
            m = V.fit(arm, b, y, tr, 1.0 if a is None else a, Cc); v = float((V.proba(m, arm, b, va).argmax(1) == y[va]).mean())
            if best is None or v > best[0]: best = (v, a, Cc, m)
    return best


def fold_predict(d, b, y, les, pats, cl, names, X, tr, va, te, csvname, tag):
    """Every core method and v16 / ablations fitted on tr (selection on va), predicting te.  Official probes via their own code."""
    t = {}; t0 = time.time(); out = {}; inf = {}
    sp = np.full(len(d), "", object); sp[tr], sp[va], sp[te] = "train", "val", "test"; keep = sp != ""
    csv = W / "cv" / f"{csvname}.csv"; d.assign(split=sp)[keep][["image_path", "label", "split", "diag"]].to_csv(csv, index=False)
    import e7, v13open
    for mo, nm in (("DermLIP_ViT-B-16", "DermLIP_ViT"), ("DermLIP_PanDerm-B", "DermLIP_PanDerm")):
        _, pr = e7.their(mo, csv, f"{tag}_{mo}"); out[nm] = e7.probs_of(pr, names[te])
    _, pr = v13open.their(str(csv), tag); out["Open"] = e7.probs_of(pr, names[te]); t["official"] = time.time() - t0; t0 = time.time()
    g = select("G", b, y, tr, va); out["G"] = V.proba(g[3], "G", b, te)
    gl = select("G+L tuned", b, y, tr, va); out["GL"] = V.proba(gl[3], "G+L tuned", b, te)
    A = select("A", b, y, tr, va); out["V13_A"] = V.proba(A[3], "A", b, te)
    out["GL_at_A"] = V.proba(V.fit("G+L @A", b, y, tr, A[1], A[2]), "G+L @A", b, te); t["v13_heads"] = time.time() - t0; t0 = time.time()
    trs = tr[np.argsort(names[tr], kind="stable")]; ga, gC = gl[1], gl[2]
    def pf(i, j): return V.proba(V.fit("G+L tuned", b, y, trs[i], ga, gC), "G+L tuned", b, trs[j])
    par, _, _ = K14.crossfit([x[trs] for x in X], y[trs], cl[trs], pf)
    bank = K14.Bank([x[trs] for x in X], y[trs], cl[trs]); e = bank.evidence([x[te] for x in X], cl[te], out["GL"])
    out["V14"] = K14.adjust(out["GL"], e["raw"], **par); t["v14"] = time.time() - t0; t0 = time.time()
    for n, (cons, rank) in ABL.items():
        m = v16fit(b, y, tr, les, pats, ga, gC, cons, rank); out[n] = P.predict(m, b["G"][te], b["L"][te])
        inf[n] = {kk: m[kk] for kk in ("repeated", "informative", "pairs", "iterations")}
    m = v16fit(b, y, tr, les, pats, ga, gC, CONS, RANK, shuffle=True); out["V16 shuffled pairing"] = P.predict(m, b["G"][te], b["L"][te])
    t["v16_and_ablations"] = time.time() - t0
    lg = {"n_train": len(tr), "n_val": len(va), "n_test": len(te), "G_C": g[2], "GL_alpha": ga, "GL_C": gC, "A_alpha": A[1], "A_C": A[2],
          "V14_beta": par["beta"], "V14_scale": par["scale"], **{f"sec_{k}": round(v) for k, v in t.items()}}
    return out, lg, inf


def profile():
    """Engineering profile on non-test rows only (E7 PAD train + val; pilot-style split): timing and plumbing of one grouped fold."""
    d, b, y, idx, les, pats = frame("PAD"); cl = d.cluster.astype(str).to_numpy(); names = d.image.to_numpy(); X = K14.views(b["G"], b["L"])
    from sklearn.model_selection import StratifiedGroupKFold
    trv = idx["train"]; i, j = next(StratifiedGroupKFold(3, shuffle=True, random_state=16).split(trv, y[trv], cl[trv]))
    out, lg, inf = fold_predict(d, b, y, les, pats, cl, names, X, trv[i], trv[j], idx["val"], "profile", "v16profile")
    va = idx["val"]; print("PROFILE", lg, flush=True)
    print("PROFILE_ACC (E7 validation rows; development only)", {n: int((p.argmax(1) == y[va]).sum()) for n, p in out.items()}, len(va), flush=True)
    assert all(np.isfinite(p).all() and p.shape == (len(va), 6) for p in out.values())


def score():
    import e7, v13open
    st = MARK / "all.started"
    if st.exists(): sys.exit(f"refusing: {st} exists")
    fr = json.load(open(RES / "frozen.json")); st.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())); R = roster()
    assert {k: sorted(v) for k, v in R.items()} == {k: sorted(v) for k, v in fr["roster"].items()}, "roster changed since freeze"
    preds, info, log = {}, {}, []
    # ---------------- E7 HAM / PAD (training rows only; frozen G+L settings)
    for ds in ("HAM", "PAD"):
        d, b, y, idx, les, pats = frame(ds); te = idx["test"]; a, C = E7SET[ds]; names = list(d.image.to_numpy()[te]); P_ = {}
        for n, (cons, rank) in ABL.items():
            if ds == "HAM" and n == "ranking only": continue
            m = v16fit(b, y, idx["train"], les, pats, a, C, cons, rank); P_[n] = P.predict(m, b["G"][te], b["L"][te])
            info[f"{ds}|{n}"] = {k: m[k] for k in ("repeated", "informative", "pairs", "iterations")}; print("E7", ds, n, info[f"{ds}|{n}"], flush=True)
        m = v16fit(b, y, idx["train"], les, pats, a, C, CONS, RANK, shuffle=True); P_["V16 shuffled pairing"] = P.predict(m, b["G"][te], b["L"][te])
        for n, (ver, arm) in R[ds].items():
            p, lab = saved(ver, arm, TEST[ds], names); assert (lab == y[te]).all(); P_[n] = p
        preds[ds] = {"y": y[te], "groups": d.cluster.astype(str).to_numpy()[te], "names": names, "p": P_}
    # ---------------- grouped PAD: every core method refitted inside each fold
    d, b, y, idx, les, pats = frame("PAD"); cl = d.cluster.astype(str).to_numpy(); names = d.image.to_numpy(); Kc = int(y.max()) + 1
    oof = {n: np.full((len(d), Kc), np.nan) for n in list(CORE_E7) + list(ABL) + ["V16 shuffled pairing"]}; fold = np.full(len(d), -1)
    X = K14.views(b["G"], b["L"])
    for k, (tr, va, te) in enumerate(P.patient_folds(y, cl)):
        fold[te] = k; out, lg, inf = fold_predict(d, b, y, les, pats, cl, names, X, tr, va, te, f"fold{k}", f"v16cv{k}")
        for n, p in out.items(): oof[n][te] = p
        log.append(dict(fold=k, **lg)); info.update({f"fold{k}|{n}": v for n, v in inf.items()}); print("FOLD", k, log[-1], inf["V16"], flush=True)
    assert all(np.isfinite(p).all() for p in oof.values()) and (fold >= 0).all()
    preds["PAD_grouped"] = {"y": y, "groups": cl, "names": list(names), "p": oof, "folds": fold}
    rows = []
    for pr_, Pd in preds.items():
        for a, p in Pd["p"].items():
            rows.append(pd.DataFrame({"protocol": pr_, "arm": a, "image": Pd["names"], "group": Pd["groups"], "label": Pd["y"],
                                      "fold": Pd.get("folds", np.zeros(len(Pd["y"]), int)), **{f"p{c}": p[:, c] for c in range(p.shape[1])}}))
    pd.concat(rows).to_csv(RES / "scores.csv.gz", index=False); pd.DataFrame(log).to_csv(RES / "grouped_choices.csv", index=False)
    json.dump(info, open(RES / "fit_info.json", "w"), indent=1, default=int)
    (MARK / "all.predictions_saved").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    analyse(preds, R)


def analyse(preds, R):
    def cmp(Pd, names, sub=None):
        s = np.ones(len(Pd["y"]), bool) if sub is None else sub
        return CV.compare(Pd["y"][s], Pd["groups"][s], {"V16": Pd["p"]["V16"][s], **{n: Pd["p"][n][s] for n in names}},
                          folds=None if "folds" not in Pd else Pd["folds"][s])
    rows = []
    for pr_, Pd in preds.items():
        for r in cmp(Pd, list(R[pr_])): rows.append(dict(r, protocol=pr_))
    J = pd.DataFrame(rows); o = np.argsort(J.p.to_numpy(), kind="stable"); adj = np.empty(len(J)); run = 0.0
    for i, ix in enumerate(o): run = max(run, min(1.0, J.p.iloc[ix] * (len(J) - i))); adj[ix] = run
    J["p_holm"] = adj; J["win"] = (J.delta > 0) & (J.p_holm < 0.05); J.to_csv(RES / "joint.csv", index=False)
    abl = [dict(r, protocol=pr_) for pr_, Pd in preds.items() for r in cmp(Pd, [n for n in list(ABL) + ["V16 shuffled pairing"] if n in Pd["p"] and n != "V16"])]
    pd.DataFrame(abl).to_csv(RES / "ablations.csv", index=False)
    # sensitivities (descriptive): DermFM-Zero overlap-flagged images; PAD suspect duplicate groups (exact file hash or G cosine >= 0.98
    # across patients); every registered cell re-scored with those images removed
    import v13sec; fl = v13sec.flagged(); d, b, y, idx, les, pats = frame("PAD"); stem = d.image.str.rsplit(".", n=1).str[0].to_numpy()
    sh = d.image_path.map(lambda p: sha(V.W.parent / "p1_dermfmzero/lp" / p.replace("data/", "", 1))).to_numpy()
    g = b["G"] / np.linalg.norm(b["G"], axis=1, keepdims=True); S = g @ g.T; np.fill_diagonal(S, 0); cl = d.cluster.astype(str).to_numpy()
    near = np.argwhere(np.triu(S >= 0.98) & (cl[:, None] != cl[None, :])); sus = set(d.image.to_numpy()[near.ravel()])
    dup = pd.Series(sh).duplicated(keep=False).to_numpy(); sus |= set(d.image.to_numpy()[dup])
    aud = {"pad_exact_hash_groups": int(pd.Series(sh)[dup].nunique()), "pad_near_duplicate_pairs_across_patients_cos098": int(len(near)),
           "pad_suspect_images": len(sus), "pad_suspect_fraction_of_patients": float(pd.Series(cl[np.isin(d.image, list(sus))]).nunique() / len(set(cl))),
           "overlap_flagged": len(fl)}
    sens = []
    for pr_, Pd in preds.items():
        nm = np.asarray(Pd["names"]); st_ = np.array([x.rsplit(".", 1)[0] for x in nm])
        for lab, keep in (("excluding overlap-flagged", ~np.isin(st_, list(fl))), ("excluding suspect duplicates", ~np.isin(nm, list(sus)))):
            if pr_ == "HAM" and lab == "excluding suspect duplicates": continue
            for r in cmp(Pd, list(R[pr_]), keep): sens.append(dict(r, protocol=pr_, sensitivity=lab, n_excluded=int((~keep).sum())))
    pd.DataFrame(sens).to_csv(RES / "sensitivities.csv", index=False); json.dump(aud, open(RES / "duplicate_audit.json", "w"), indent=1)
    ctx = []
    from sklearn.metrics import f1_score, recall_score
    for pr_, Pd in preds.items():
        for a, p in Pd["p"].items():
            pr = p.argmax(1); y = Pd["y"]; ok = (pr == y).astype(float); g = pd.Series(ok).groupby(Pd["groups"]).mean()
            ctx.append({"protocol": pr_, "arm": a, "correct": int(ok.sum()), "n": len(y), "acc": ok.mean(), "macro_f1": f1_score(y, pr, average="macro"),
                        "group_equal_acc": g.mean(), "ece15": V.ece(y, p), **{f"recall_{c}": r for c, r in enumerate(recall_score(y, pr, average=None, zero_division=0))}})
    pd.DataFrame(ctx).to_csv(RES / "context.csv", index=False)
    ok = bool(J.win.all())
    print(J[["protocol", "comparator", "v16_acc", "reference_acc", "delta", "low", "high", "p", "p_holm", "win"]].round(4).to_string(), flush=True)
    print("V16_OVERALL_SUCCESS" if ok else "V16_OVERALL_NOT_MET", {p: f"{int(J[J.protocol == p].win.sum())}/{int((J.protocol == p).sum())}" for p in preds}, flush=True)
    (MARK / "all.done").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


PAPERS = ("Open", "DermLIP_ViT", "DermLIP_PanDerm")
SOLUTIONS = ("V16", "V14", "V13_A", "GL", "GL_at_A", "G")


def papers():
    """Amendment 3 (author, 2026-12-16 ~17:05 UTC, before any v16 test or held-out result was seen; supersedes amendments 1-2):
    "v16 must succeed in what v14 failed in while maintaining its successes" - v14's own rules on HAM T2 and PAD T3:
      primary   : beat DermFM-Zero-Open on HAM and PAD, Holm-2   (v14 failed on PAD: 0.811 vs 0.803, Holm p 0.60)
      thesis    : beat DermLIP ViT-B/16 and PanDerm-B on HAM and PAD, Holm-4   (v14 passed)
    success = all 6 cells beaten.  Same rule for each previous solution.  PAD patient-disjoint vs the three probes: reported
    (Holm-3 within, descriptive), not required - as for v14.  Analysis of the saved one-time predictions only; no refit."""
    out = RES / "papers.csv"
    if out.exists(): sys.exit("refusing: papers.csv exists")
    assert (MARK / "all.predictions_saved").exists()
    S = pd.read_csv(RES / "scores.csv.gz"); rows = []; arms = sorted(set(S.arm) - set(PAPERS))
    for pr_ in ("HAM", "PAD", "PAD_grouped"):
        s = S[S.protocol == pr_]; K = 7 if pr_ == "HAM" else 6; base = s[s.arm == "V16"].set_index("image"); y = base.label.to_numpy()
        def P_of(a):
            t = s[s.arm == a].set_index("image").loc[base.index]; assert (t.label.to_numpy() == y).all() and (t.fold.to_numpy() == base.fold.to_numpy()).all()
            return t[[f"p{c}" for c in range(K)]].to_numpy()
        ref = {a: P_of(a) for a in PAPERS}
        for cand in arms:
            if cand not in set(s.arm): continue
            for r in CV.compare(y, base.group.astype(str).to_numpy(), {"V16": P_of(cand), **ref},
                                folds=base.fold.to_numpy().astype(int) if pr_ == "PAD_grouped" else None):
                r = dict(r, protocol=pr_, solution=cand); r["solution_acc"] = r.pop("v16_acc")
                r["family"] = "unseen patients (descriptive)" if pr_ == "PAD_grouped" else ("primary: Open" if r["comparator"] == "Open" else "thesis: DermLIP")
                rows.append(r)
    J = pd.DataFrame(rows); J["p_holm"] = np.nan
    for _, g in J.groupby(["solution", "family"]):
        o = g.index[np.argsort(g.p.to_numpy(), kind="stable")]; run = 0.0
        for i, ix in enumerate(o): run = max(run, min(1.0, J.p[ix] * (len(g) - i))); J.loc[ix, "p_holm"] = run
    J["beaten"] = (J.delta > 0) & (J.p_holm < 0.05); J.to_csv(out, index=False)
    summ = []
    for cand, g in J.groupby("solution"):
        req = g[g.family != "unseen patients (descriptive)"]
        cell = lambda fam, pr: "beaten" if g[(g.family == fam) & (g.protocol == pr)].beaten.all() else "not beaten"
        summ.append({"solution": cand, "required_beaten": f"{int(req.beaten.sum())}/{len(req)}",
                     "verdict": "SUCCESS" if len(req) == 6 and req.beaten.all() else "NOT_MET",
                     "HAM_vs_Open": cell("primary: Open", "HAM"), "PAD_vs_Open": cell("primary: Open", "PAD"),
                     "HAM_vs_DermLIP": cell("thesis: DermLIP", "HAM"), "PAD_vs_DermLIP": cell("thesis: DermLIP", "PAD"),
                     "unseen_patients_vs_papers": (f"{int(g[g.protocol == 'PAD_grouped'].beaten.sum())}/3" if (g.protocol == "PAD_grouped").any() else "not run")})
    Sm = pd.DataFrame(summ); Sm.to_csv(RES / "papers_summary.csv", index=False)
    print(J[J.solution.isin(SOLUTIONS)][["solution", "family", "protocol", "comparator", "solution_acc", "reference_acc", "fixes", "breaks", "delta", "low", "high", "p", "p_holm", "beaten"]].round(4).to_string(), flush=True)
    print(Sm.to_string(), flush=True)
    v = Sm.set_index("solution").verdict
    print("V16_PAPERS_SUCCESS" if v["V16"] == "SUCCESS" else "V16_PAPERS_NOT_MET", "| solutions meeting the rule:", list(v[v == "SUCCESS"].index), flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "score": score, "profile": profile, "papers": papers}[sys.argv[1]]()

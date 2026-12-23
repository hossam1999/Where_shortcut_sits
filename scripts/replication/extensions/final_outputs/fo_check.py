"""A80 Part 1, check: every primary contrast of A74 to A79 recomputed from the committed files alone and compared with the committed results.
    python fo_check.py A74 ... A79     (one or more studies; reads results/predictions/ and other committed files only)      python fo_check.py merge"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "3"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
sys.path[:0] = [str(EXT / d) for d in ("loc_confirm", "natural19", "cpt", "same_encoder", "hair_location", "panderm_loc")] + [str(ROOT / "src")]; TOL = 1e-6; PART = Path(os.environ.get("FO_PART", "/tmp/fo_check"))
G = lambda g: "g" + g.astype(str).str.zfill(7)                                                # same order as the numbers
res = lambda s: pd.read_csv(ROOT / f"results/extensions/{s}/results.csv")


def load(f):
    p = PRED / f; assert sha(p) == json.load(open(PRED / "manifest.json"))["files"][f]["sha256"]; d = check_table(pd.read_csv(p, dtype={"image": str}, float_precision="round_trip")); d["p1"] = d.score
    if "group" in d: d["group"] = G(d.group)
    return d


def cmp(study, q, got, want, keys=("estimate", "lo975", "hi975")):
    """One row per number; got and want are dict-like."""
    return [{"study": study, "contrast": q, "number": k, "recomputed": float(got[k]), "reported": float(want[k]), "difference": float(got[k]) - float(want[k]), "equal": bool(abs(float(got[k]) - float(want[k])) <= TOL)} for k in keys]


def loc(d):
    import lc; inv = {"unmodified": "clean", "disc outside": "outside", "disc inside": "inside", "neutral disc inside": "neutral_inside", "neutral disc outside": "neutral_outside"}; return d.assign(classifier=d.model, version=d.test_condition.map(inv), p0=1 - d.p1)


def A74():
    import lc, lc_report; m = lc.cpu_mods(); m.torch.set_num_threads(3); R = res("loc_confirm_20261222"); out = []
    for ds in ("HIBA", "MSKCC"):
        S = lc_report.tables(m.boot, loc(load(f"A74_loc_confirm/{ds}.csv.gz")))
        for q in ("H1: I = loss(A1-in) - loss(A1-out)", "H2: loss(A1-in) - loss(T4)"): out += cmp("A74", f"{ds} {q}", next(r for r in S["rows"] if r["quantity"] == q), R[(R.dataset == ds) & (R.quantity == q)].iloc[0])
    return out


def A75():
    import cp_score as C; d = load("A75_cpt/isic2018_traps.csv.gz"); c = d[d.model != "T4"]; P = pd.DataFrame({"variant": c.model.str[-1], "split": c.split, "seed": c.train_condition.str[5:].astype(int), "version": c.test_condition, "image": c.image, "label": c.label, "logit_difference": c.score}); S = C.analyse(P, d[d.model == "T4"][["split", "image", "label", "p1"]], True); R = res("cpt_20261222")
    return [r for q in ("CPT (variant P), split 5", "T4 - CPT, five splits") for r in cmp("A75", q, next(r for r in S["rows"] if r["quantity"] == q), R[(R.quantity == q)].iloc[0], ("estimate", "lo95", "hi95"))]


def A76():
    import lc, pl; m = lc.cpu_mods(); m.torch.set_num_threads(3); R = res("panderm_loc_20261222"); out = []
    for ds in ("HIBA", "MSKCC"):
        t = loc(load(f"A74_loc_confirm/{ds}.csv.gz")); S = pl.analysis(m.boot, pd.concat([loc(load(f"A76_panderm_loc/{ds}.csv.gz")), t[(t.classifier == "T4") & t.version.isin(pl.VERS)]])); q = pl.PRIMARY[0]; out += cmp("A76", f"{ds} {q}", next(r for r in S["rows"] if r["kind"] == "primary"), R[(R.dataset == ds) & (R.images_used == "all") & (R.kind == "primary")].iloc[0])
    return out


def n19(): d = load("A77_natural19/isic2019_traps.csv.gz"); return d.assign(bias=d.train_condition.str[5:], arm=d.model, test=d.test_condition.map({"reversed test of the same bias": "own", "unbiased test": "unbiased"}))


def A77():
    import n19 as N, n19_run as R7; d = n19(); u = dict(zip(d.image, d.group)); e = N.epvt_scores(); own = d[(d.bias == "1") & (d.test == "own")]; R = res("natural19_20261222"); R = R[R.kind == "primary"]; t = own[(own.split == 1) & (own.arm == "T4")]; a, v, x, *_ = R7.q1(u, t, e[e.bias == 1.0]); out = cmp("A77", "Q1: T4 - EPVT, bias 1, split 1", R7.row("", "", a - v, x, True), R[R.quantity.str.startswith("Q1")].iloc[0])
    arms = sorted(set(own.arm)); pt, D, _ = R7.Boot(u).run({(k, z): (tuple(g.image), g.label.to_numpy(), g.p1.to_numpy()) for (k, z), g in own.groupby(["split", "arm"], sort=False)}); M = lambda q, z: np.mean([q[(k, z)] for k in range(1, 6)], 0)
    return out + cmp("A77", "Q2: T4 - T3, bias 1, mean of splits 1-5", R7.row("", "", M(pt, "T4") - M(pt, "T3"), M(D, "T4") - M(D, "T3"), True), R[R.quantity.str.startswith("Q2")].iloc[0])


def A78():
    import se_run as R8, n19 as N; d = load("A75_cpt/isic2018_traps.csv.gz"); c = d[d.model != "T4"]; cpt = pd.DataFrame({"variant": c.model.str[-1], "split": c.split, "seed": c.train_condition.str[5:].astype(int), "version": c.test_condition, "image": c.image, "label": c.label, "logit_difference": c.score}); R = res("same_encoder_20261222"); R = R[R.kind == "primary"]
    P = load("A78_same_encoder/isic2018_traps_cpt_encoder.csv.gz").rename(columns={"model": "arm"}); a = R8.e1(P, cpt, d[d.model == "T4"])[0]; Q = load("A78_same_encoder/isic2019_traps_epvt_encoder.csv.gz").rename(columns={"model": "arm"}); e = N.epvt_scores(); old = N.groups_of; N.groups_of = lambda im, les: np.array([les[i] for i in im], dtype=object); q = n19()
    b = R8.e2(Q, e[e.bias == 1.0], q[(q.bias == "1") & (q.split == 1) & (q.test == "own") & (q.arm == "T4")], dict(zip(Q.image, Q.group)), set())[0]; N.groups_of = old
    return cmp("A78", a["quantity"], a, R[R.quantity == a["quantity"]].iloc[0]) + cmp("A78", b["quantity"], b, R[R.quantity == b["quantity"]].iloc[0])


def hair(d="main"):
    """(predictions, test sets, groups) of one A79 design in the form of hl_run.analyse."""
    q = load(f"A79_hair_location/{d}_design.csv.gz"); s = q.test_condition.map(lambda t: "clean" if t.startswith("unmodified") else ("rev_" if t.startswith("reversed") else "corr_") + t.split()[-1]); q = q.assign(set=s, trained=q.train_condition.str[5:], arm=q.model, design=d); one = q[(q.arm == "M0") & (q.trained == "inside")]
    return q.drop_duplicates(["arm", "trained", "fold", "image"])[["design", "fold", "trained", "arm", "image", "p1"]], {(d, k, z): g[["image", "label"]].rename(columns={"label": "y"}).reset_index(drop=True) for (k, z), g in one.groupby(["fold", "set"], sort=False)}, dict(zip(q.image, q.group))


def A79():
    import hl_run as R9; R = res("hair_location_20261223"); P, E, u = hair(); S, _ = R9.analyse(P, E, u, designs=("main",)); out = []
    for r in S:
        if r["kind"] == "primary": out += cmp("A79", r["quantity"], r, R[(R.kind == "primary") & (R.quantity == r["quantity"])].iloc[0])
    b = load("A79_hair_location/part_b_isic2018_traps.csv.gz").rename(columns={"model": "arm"}); t = load("A75_cpt/isic2018_traps.csv.gz"); B = R9.part_b(b, t[t.model == "T4"]); q = "T4 - N1, mean of five splits"
    return out + cmp("A79", "Part B: " + q, next(r for r in B if r["quantity"] == q), R[R.quantity == q].iloc[0], ("estimate", "lo95", "hi95"))


def merge():
    d = pd.concat([pd.read_csv(PART / f"{s}.csv") for s in ("A74", "A75", "A76", "A77", "A78", "A79")]); o = Path(os.environ.get("FO_OUT", PRED / "recomputed_primary_contrasts.csv")); d.to_csv(o, index=False); print("MERGED", len(d), "numbers,", int(d.equal.sum()), "equal; largest difference", d.difference.abs().max()); assert d.equal.all()


if __name__ == "__main__":
    if sys.argv[1] == "merge": merge()
    else:
        PART.mkdir(parents=True, exist_ok=True)
        for s in sys.argv[1:]: d = pd.DataFrame(globals()[s]()); d.to_csv(PART / f"{s}.csv", index=False); print(s, "equal" if d.equal.all() else "DIFFERENT", f"largest difference {d.difference.abs().max():.2e}", flush=True); print(d.to_string() if not d.equal.all() else "", end="")

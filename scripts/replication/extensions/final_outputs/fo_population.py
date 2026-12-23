"""A80 Part 5: who is in the test populations.  Aggregates only, no cell below 5.   python fo_population.py lookup | write
Sources: the committed prediction files (images, labels), ISIC's public metadata (diagnosis, age, sex, body site, lesion and patient IDs), A79's hair groups.  Long format: one row per shown cell.
Small cells: a category is shown only if its count is at least 5, or 0, in every column of that data set (label 1, label 0, hair groups); all others go into one pooled category, which takes further categories until it is itself 0 or at least 5 everywhere, so no small count follows by subtraction.  A category without a row for a column has no image there."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
from fo_examples import WORK, lookup
MIN = 5; POOL = "other categories, pooled (each too small to show)"; NA = "not given"; POP = RES / "population"
FILES = {"A74/A76 HIBA": "A74_loc_confirm/HIBA", "A74/A76 MSKCC": "A74_loc_confirm/MSKCC", "A75 ISIC 2018 trap sets": "A75_cpt/isic2018_traps", "A77 ISIC 2019 trap sets": "A77_natural19/isic2019_traps", "A79 main design": "A79_hair_location/main_design"}; POSITIVE = {"A74/A76 MSKCC": "PanDerm's binary label (melanoma and part of the carcinomas)", "BCN20000 (nine diagnoses)": "melanoma"}


def pool(t):
    """t: categories x columns (counts).  Returns the table with small categories pooled."""
    t = t.copy(); bad = [c for c in t.index if c != NA and ((t.loc[c] > 0) & (t.loc[c] < MIN)).any()]
    if NA in t.index and ((t.loc[NA] > 0) & (t.loc[NA] < MIN)).any(): bad.append(NA)
    if not bad: return t
    while True:
        s = t.loc[bad].sum(); rest = [c for c in t.index if c not in bad]
        if not ((s > 0) & (s < MIN)).any() or not rest: break
        bad.append(t.loc[rest].sum(axis=1).idxmin())
    out = t.loc[rest].copy(); out.loc[POOL] = s
    if ((s > 0) & (s < MIN)).any(): out = out.drop(POOL)                                                                 # everything pooled and still small: shown nowhere
    return out


def merge(x):
    """Subtypes of melanoma and of squamous cell carcinoma are counted together."""
    return "Melanoma (all subtypes)" if x.startswith("Melanoma") else "Squamous cell carcinoma (all subtypes)" if x.startswith("Squamous cell carcinoma") else x


def few(x): return "below 5" if 0 < x < MIN else str(int(x))


def record(i):
    c = json.loads((WORK / "meta" / f"{i}.json").read_text())["metadata"].get("clinical", {}) if (WORK / "meta" / f"{i}.json").exists() else {}
    a = c.get("age_approx"); return {"isic": i, "diagnosis": merge(next((c[f"diagnosis_{k}"] for k in (3, 2, 1) if c.get(f"diagnosis_{k}")), NA)), "malignancy": c.get("diagnosis_1") or NA, "sex": c.get("sex") or NA, "age": NA if a is None else "under 20" if a < 20 else "80 and over" if a >= 80 else f"{int(a) // 10 * 10}-{int(a) // 10 * 10 + 9}", "age_value": a, "body site": c.get("anatom_site_1") or NA, "lesion": c.get("lesion_id"), "patient": c.get("patient_id")}


def populations():
    out = {}
    for n, f in FILES.items(): d = pd.read_csv(PRED / f"{f}.csv.gz", dtype={"image": str}, usecols=lambda c: c in ("image", "label", "group")).drop_duplicates("image"); out[n] = d.assign(isic=d.image.str.extract(r"(ISIC_\d{7})")[0]).reset_index(drop=True)
    b = pd.read_csv(ROOT / "results/v7l_p1/e0_manifest.csv.gz", dtype=str); out["BCN20000 (nine diagnoses)"] = pd.DataFrame({"image": b.image, "isic": b.isic_id, "label": b.binary_label.astype(int), "group": b.lesion_id, "own": b.diagnosis}); return out


def write():
    R, S = [], []; POP.mkdir(parents=True, exist_ok=True)
    for n, d in populations().items():
        assert d.image.is_unique; m = pd.DataFrame([record(i) for i in d.isic]); m = m.drop(columns="isic"); d = pd.concat([d, m], axis=1); found = int(d.isic.map(lambda i: (WORK / "meta" / f"{i}.json").exists()).sum()); cols = {"all": np.ones(len(d), bool), "label 1": (d.label == 1).to_numpy(), "label 0": (d.label == 0).to_numpy()}
        if n.startswith("A79"): h = pd.read_csv(DATA / "hair_location/cohort.csv", dtype={"image": str}).set_index("image").hair.reindex(d.image); assert h.notna().all(); cols.update({f"hair {x}": (h == x).to_numpy() for x in sorted(h.unique())})
        for c, k in cols.items():
            q = d[k]; a = q.age_value.dropna().astype(float); S.append({"label": "*", "dataset": n, "column": c, "images": len(q), "positives (label 1)": int(q.label.sum()) if q.label.sum() == 0 or q.label.sum() >= MIN else np.nan, "groups used by the study": q.group.nunique() if "group" in q else np.nan, **({"lesion IDs in ISIC": few(q.lesion.nunique()), "images without lesion ID": few(q.lesion.isna().sum()), "patient IDs in ISIC": few(q.patient.nunique()), "images without patient ID": few(q.patient.isna().sum())} if c == "all" else {}), "images without age": few(len(q) - len(a)), "age median": a.median(), "age lower quartile": a.quantile(.25), "age upper quartile": a.quantile(.75), "meaning of label 1": POSITIVE.get(n, "melanoma"), "images found in ISIC's metadata": found if c == "all" else np.nan})
        if "own" in d: d["diagnosis"] = d.own
        for v in ("diagnosis", "malignancy", "sex", "age", "body site"):
            t = pd.DataFrame({c: d[v][k].value_counts() for c, k in cols.items()}).reindex(d[v].unique()).fillna(0).astype(int).sort_values("all", ascending=False); t = pool(t); t = t.loc[[c for c in t.index if c not in (POOL, NA)] + [c for c in (POOL, NA) if c in t.index]]
            if v == "age": t = t.loc[sorted((c for c in t.index if c not in (POOL, NA)), key=lambda s: (s[0] == "8", s[0] != "u", s)) + [c for c in (POOL, NA) if c in t.index]]
            for c, r in t.iterrows(): R += [{"label": "*", "dataset": n, "variable": v, "category": c, "column": k, "images": int(x), "share": round(x / int(cols[k].sum()), 4)} for k, x in r.items() if x]
    R = pd.DataFrame(R); S = pd.DataFrame(S); assert R.images.min() >= MIN
    R.to_csv(POP / "distributions.csv", index=False); S.to_csv(POP / "counts.csv", index=False); print(S.drop(columns=["label", "meaning of label 1"]).to_string()); print(R[R.column.isin(["all", "label 1"]) & (R.variable == "diagnosis")].pivot_table(index=["dataset", "category"], columns="column", values="images", sort=False).to_string())


if __name__ == "__main__": lookup([i for d in populations().values() for i in d.isic]) if sys.argv[1] == "lookup" else write()

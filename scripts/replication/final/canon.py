"""Canonical (corrected) aggregate tables after A73 am. 16.  Historical outputs are never modified: this script only reads
results/final/{complete_rows,ablation_rows}/ and writes results/final/canonical/.

HAM10000 location (am. 16): the corrected rows replace the superseded ones everywhere in the canonical tables.
  - complete_rows/loc_ham_am16.csv replaces complete_rows/loc_ham.csv (vF-img-PD vs the DermLIP probes, 8 rows).
  - ablation: A1 / A3 / A4 / A6 arm rows and the contrasts A4 - A3, A4 - A6, A1 - A0 come from ablation_rows/ham_am16.csv;
    A0 / A2 / A5 arm rows and the contrast A2 - A0 (unaffected: no lesion block) come from ablation_rows/ham.csv;
    A3 - A2 and A4 - A5 mix a corrected and an un-refitted arm whose per-image predictions were never saved: marked unavailable.
  - interactions: ham_am16_interaction.csv only.
The superseded HAM rows are written separately (superseded_ham.csv), labelled "superseded: pipeline mismatch (Amendment 16)", beside the
corrected ones, for the side-by-side report.  Every active (benchmark, arm / quantity, position, metric, test) key is asserted unique.

    python canon.py            # writes results/final/canonical/*.csv and prints a summary"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; RES = ROOT / "results/final"; ROWS = RES / "ablation_rows"; CROWS = RES / "complete_rows"; OUT = RES / "canonical"
SUPERSEDED = "superseded: pipeline mismatch (Amendment 16)"; CORRECTED = "reported (Amendment 16 correction)"
HAM_CORR_ARMS = ("A1", "A3", "A4", "A6"); HAM_CORR_CONTRASTS = ("A4 - A3", "A4 - A6", "A1 - A0"); HAM_KEEP_ARMS = ("A0", "A2", "A5"); HAM_KEEP_CONTRASTS = ("A2 - A0",)
HAM_UNAVAILABLE = {"A3 - A2": "unavailable: A3 corrected (am. 16) but A2 not refitted and its per-image predictions were never saved",
                   "A4 - A5": "unavailable: A4 corrected (am. 16) but A5 not refitted and its per-image predictions were never saved"}


def _key_cols(df, cand):
    return [c for c in cand if c in df.columns]


def assert_unique(df, cols, what):
    k = df[cols].apply(lambda r: "|".join(map(str, r)), axis=1); dup = k[k.duplicated(keep=False)]
    if len(dup): raise AssertionError(f"{what}: duplicate active keys {sorted(set(dup))[:5]}")


def ham_ablation(old, new):
    """Canonical HAM ablation rows from the superseded (old) and corrected (new) tables."""
    old = old.copy(); new = new.copy(); keep = []
    for (pos, test), g in old.groupby(["position", "test"], sort=False):
        n = new[(new.position == pos) & (new.test == test)]
        for _, r in g.iterrows():
            q = r.arm
            if r.kind == "arm" and q in HAM_CORR_ARMS:
                m = n[(n.kind == "arm") & (n.arm == q)]; assert len(m) == 1, (pos, test, q); keep.append(m.iloc[0].to_dict() | {"canonical_source": "ablation_rows/ham_am16.csv"})
            elif r.kind == "contrast" and q in HAM_CORR_CONTRASTS:
                m = n[(n.kind == "contrast") & (n.arm == q)]; assert len(m) == 1, (pos, test, q); keep.append(m.iloc[0].to_dict() | {"canonical_source": "ablation_rows/ham_am16.csv"})
            elif (r.kind == "arm" and q in HAM_KEEP_ARMS) or (r.kind == "contrast" and q in HAM_KEEP_CONTRASTS):
                keep.append(r.to_dict() | {"canonical_source": "ablation_rows/ham.csv (unaffected by am. 16)"})
            elif r.kind == "contrast" and q in HAM_UNAVAILABLE:
                d = {c: (r[c] if c in ("benchmark", "kind", "arm", "position", "test", "metric", "bootstrap_unit") else np.nan) for c in old.columns}
                keep.append(d | {"label": HAM_UNAVAILABLE[q], "canonical_source": "unavailable"})
            else: raise AssertionError(f"unclassified HAM ablation row {r.kind} {q}")
    out = pd.DataFrame(keep)
    extra = set(map(tuple, new[["kind", "arm", "position", "test"]].astype(str).to_numpy())) - set(map(tuple, out[["kind", "arm", "position", "test"]].astype(str).to_numpy()))
    if extra: raise AssertionError(f"corrected HAM rows not placed: {sorted(extra)[:5]}")
    return out


def build(rows_dir=ROWS, crows_dir=CROWS, out_dir=OUT, write=True):
    files = sorted(Path(rows_dir).glob("*.csv"))
    arms = [f for f in files if not f.stem.endswith("_interaction") and "_am12" not in f.stem and "_am16" not in f.stem]
    A = []
    for f in arms:
        d = pd.read_csv(f)
        if f.stem == "ham":
            d = ham_ablation(d, pd.read_csv(Path(rows_dir) / "ham_am16.csv"))
        else: d["canonical_source"] = f"ablation_rows/{f.name}"
        A.append(d)
    A = pd.concat(A, ignore_index=True)
    I = []
    for f in sorted(Path(rows_dir).glob("*_interaction.csv")):
        if f.stem == "ham_interaction": continue                      # superseded by ham_am16_interaction
        d = pd.read_csv(f); d["canonical_source"] = f"ablation_rows/{f.name}"; I.append(d)
    I = pd.concat(I, ignore_index=True)
    sup_abl = pd.read_csv(Path(rows_dir) / "ham.csv"); sup_abl = sup_abl[sup_abl.arm.isin(HAM_CORR_ARMS + tuple(HAM_UNAVAILABLE) + HAM_CORR_CONTRASTS)].assign(label=SUPERSEDED)
    sup_int = pd.read_csv(Path(rows_dir) / "ham_interaction.csv").assign(label=SUPERSEDED)
    # complete table: every complete_rows file, the superseded HAM location rows replaced by the am. 16 rows
    C = []
    for f in sorted(Path(crows_dir).glob("*.csv")):
        if f.stem == "loc_ham": continue
        d = pd.read_csv(f); d["canonical_source"] = f"complete_rows/{f.name}"; C.append(d)
    C = pd.concat(C, ignore_index=True); sup_loc = pd.read_csv(Path(crows_dir) / "loc_ham.csv").assign(label=SUPERSEDED)
    assert_unique(A, _key_cols(A, ["benchmark", "kind", "arm", "position", "metric", "test"]), "canonical ablation")
    assert_unique(I, _key_cols(I, ["benchmark", "arm", "quantity", "metric"]), "canonical interactions")
    C["method"] = C["method"].fillna("vF-img-PD") if "method" in C else "vF-img-PD"         # rows without a method column are vF-img-PD rows
    assert_unique(C, _key_cols(C, ["benchmark", "method", "comparator", "metric", "split"]), "canonical complete table")
    ham_b = A.benchmark.astype(str).str.contains("HAM10000"); assert not A[ham_b & A.arm.isin(HAM_CORR_ARMS) & (A.kind == "arm")].canonical_source.str.contains("ham.csv").any()
    assert not C.canonical_source.eq("complete_rows/loc_ham.csv").any() and not I.canonical_source.eq("ablation_rows/ham_interaction.csv").any()
    if write:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        A.to_csv(Path(out_dir) / "ablation.csv", index=False); I.to_csv(Path(out_dir) / "ablation_interaction.csv", index=False); C.to_csv(Path(out_dir) / "complete_rows.csv", index=False)
        pd.concat([sup_loc.assign(table="complete_rows/loc_ham.csv"), sup_abl.assign(table="ablation_rows/ham.csv"), sup_int.assign(table="ablation_rows/ham_interaction.csv")],
                  ignore_index=True).to_csv(Path(out_dir) / "superseded_ham.csv", index=False)
    return A, I, C


if __name__ == "__main__":
    A, I, C = build(); print("canonical ablation rows", len(A), "| interactions", len(I), "| complete rows", len(C), flush=True)
    h = A[A.benchmark.astype(str).str.contains("HAM10000") & (A.test == "reversed")]
    print(h[["position", "kind", "arm", "value", "canonical_source"]].to_string(), flush=True)

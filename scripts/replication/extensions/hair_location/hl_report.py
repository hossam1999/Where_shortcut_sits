"""A79 step 4: tables and manifest from the saved statistics (python hl_run.py write | manifest)."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import hl as H, hl_run as R
lc = H.lc
f = lambda r, a="lo95", b="hi95": "undefined" if pd.isna(r["estimate"]) else f"{r['estimate']:.3f}" + (f" [{r[a]:.3f}, {r[b]:.3f}]" if r.get(a) is not None and not pd.isna(r.get(a)) else "")
TITLE = {"main": "Main design (balanced for source and lesion size)", "source": "Second design (balanced for source only)", "nocorner": "Main design, rebuilt without images that have a dark corner"}; NAME = {"N0": "N0 whole", "N1": "N1 whole + erasure", "M0": "M0 masked", "M1": "M1 masked + erasure", "T4": "T4"}


def tables(S, ch, counts, bal, left):
    Q = {(r["design"], r["quantity"]): r for r in S["rows"]}; per = pd.DataFrame(S["per_fold"]); md = ["### Primary contrasts\n", "| Label | Contrast | Estimate [97.5 % interval] | Valid draws | Result |", "|---|---|---|---|---|"]; h1, h2 = "H1: interaction I of M0", "H2: M1 - M0, hair inside in training and test"
    md += [f"| * | **{q}** | {f(Q[('main', q)], 'lo975', 'hi975')} | {Q[('main', q)]['n_valid']:,} | {Q[('main', q)]['result']} |" for q in (h1, h2)]; o = Q[("main", "M1, hair inside: reversed - correlated")]; md += ["", f"Over-correction check: M1 with hair inside, reversed minus correlated AUROC = {f(o)} (95 %): {o['result']} (limit 0.02)."]
    for d in H.DESIGNS:
        g = lambda q: f(Q[(d, q)]); arms = [a for a in H.ARMS if (d, f"{a}, trained inside, clean") in Q]; md += ["", f"## {TITLE[d]}", ""]
        if d != "main": md += [f"I of M0 = {f(Q[(d, h1)], 'lo975', 'hi975')}; M1 − M0 with hair inside = {f(Q[(d, h2)], 'lo975', 'hi975')} (97.5 %, descriptive); M1 reversed minus correlated = {g('M1, hair inside: reversed - correlated')}.", ""]
        md += ["### AUROC, mean of five folds [95 % interval]\n", "| Label | Classifier | Trained with hair | Reversed test, hair outside | Reversed test, hair inside | Loss (outside − inside) | Correlated, hair outside | Correlated, hair inside | Clean |", "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| * | {NAME[a]} | {t} | " + " | ".join([g(f"{a}, trained {t}, rev_outside"), g(f"{a}, trained {t}, rev_inside"), g(f"loss of {a}, trained with hair {t}"), g(f"{a}, trained {t}, corr_outside"), g(f"{a}, trained {t}, corr_inside"), g(f"{a}, trained {t}, clean")]) + " |" for a in arms for t in H.POSITIONS]
        md += ["", "### Interaction I = loss(trained inside) − loss(trained outside) [95 % interval]\n", "| Label | " + " | ".join(NAME[a] for a in arms) + " |", "|---|" + "---|" * len(arms), "| * | " + " | ".join(g(h1 if a == "M0" else f"I of {a}") for a in arms) + " |"]
        md += ["", "### Differences on the reversed test, hair at the same position in training and test [95 % interval]\n", "| Label | Contrast | Hair outside | Hair inside |", "|---|---|---|---|"] + [f"| * | {x} − {y} | {g(f'{x} - {y}, hair outside')} | {g(f'{x} - {y}, hair inside')} |" for x, y in (("M0", "N0"), ("M1", "M0"), ("N1", "N0"), ("M1", "N1"), ("N1", "M0"), ("T4", "M0"), ("T4", "N1"), ("T4", "N0"), ("T4", "M1"))]
        md += ["", f"Crossover, (M0 − N0) with hair outside minus (M0 − N0) with hair inside: {g('(M0 - N0) with hair outside minus (M0 - N0) with hair inside')}."]
        z = per[(per.design == d) & (per.kind == "per fold")]; md += ["", "### Per fold [95 % interval]\n", "| Label | Quantity | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |", "|---|---|---|---|---|---|---|"] + [f"| * | {q} | " + " | ".join(f(r) for r in x.sort_values("fold").to_dict("records")) + " |" for q, x in z.groupby("quantity", sort=False)]
    P = "ISIC 2018 (Part B)"; g = lambda q: f(Q[(P, q)]); md += ["", "## Part B: ISIC 2018 trap sets, PanDerm-L [95 % interval]\n", "| Label | Classifier | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 | Mean |", "|---|---|---|---|---|---|---|---|"] + [f"| * | {n} | " + " | ".join(g(f"{a}, split {k}") for k in range(1, 6)) + f" | {g(f'{a}, mean of five splits')} |" for a, n in (("N0", "N0"), ("N1", "N1 (erasure, unmodified images only)"), ("T4", "T4 (saved refit of A75)"))] + ["", f"T4 − N1 = {g('T4 - N1, mean of five splits')}: {Q[(P, 'T4 - N1, mean of five splits')]['result']}. N1 − N0 = {g('N1 - N0, mean of five splits')}."]
    md += ["", "## Images per set (all folds)\n", "| Label | Design | Set | Images | Melanomas (with hair) | Others (with hair) | Smallest fold: melanomas |", "|---|---|---|---|---|---|---|"]
    for (d, s), x in counts.groupby(["design", "set"], sort=False): v = x[["images", "melanoma", "melanoma_with_hair", "other", "other_with_hair"]].sum(); md.append(f"| * | {d} | {s} | {v.images:,} | {v.melanoma:,} ({v.melanoma_with_hair:,}) | {v.other:,} ({v.other_with_hair:,}) | {x.melanoma.min()} |")
    md += ["", "Sums over folds; an image can be in the training sets of up to three folds.", "", "## Lesion area: standardised difference, hair minus free images (mean of folds)\n", "| Label | Design | Hair | Class | Before | Training | Validation | Reversed test | Correlated test |", "|---|---|---|---|---|---|---|---|---|"] + [f"| * | {r.design} | {r.hair} | {r['class']} | " + " | ".join(f"{r[c]:.2f}" for c in ("before", "train", "val", "rev", "corr")) + " |" for _, r in bal.iterrows()]
    md += ["", "## Images left out of T4 (no valid disc place), sum over folds\n", "| Label | Design | Set | Left out | Melanomas among them | Of |", "|---|---|---|---|---|---|"] + [f"| * | {d} | {s} | {x.without_disc_place.sum():,} | {x.melanoma.sum():,} | {x.of.sum():,} |" for (d, s), x in left.groupby(["design", "set"], sort=False)]
    md += ["", "## Chosen settings (validation data only): C (λ for T4), validation AUROC\n", "| Label | Set | " + " | ".join(H.ARMS) + " |", "|---|---|" + "---|" * len(H.ARMS)] + [f"| * | {s} | " + " | ".join("–" if a not in q["choices"] else f"C {q['choices'][a]['C']}" + (f", λ {q['choices'][a]['lambda']}" if q["choices"][a]["lambda"] else "") + f"; {q['choices'][a]['val_auroc']:.3f}" + (f"; {q['choices'][a]['n_failed_candidates']} failed" if q["choices"][a]["n_failed_candidates"] else "") for a in H.ARMS) + " |" for s, q in ch["sets"].items()]
    return "\n".join(md) + "\n"


def write(out=None):
    out = Path(out or H.RES); S = json.load(open(H.PRIV / "stats.json")); t = tables(S, json.load(open(H.RES / "choices.json")), *(pd.read_csv(H.RES / n) for n in ("counts.csv", "balance.csv", "t4_left_out.csv"))); pd.DataFrame(S["rows"]).to_csv(out / "results.csv", index=False); pd.DataFrame(S["per_fold"]).to_csv(out / "per_fold.csv", index=False); (H.PRIV / "tables.md" if out == H.RES else out / "tables.md").write_text(t); print(t)


def manifest():
    ch = json.load(open(H.RES / "choices.json")); S = json.load(open(H.PRIV / "stats.json")); j = {"study": ch["study"], "written_utc": time.strftime("%F %H:%M", time.gmtime()), "results": {r["quantity"]: r["result"] for r in S["rows"] if r["kind"] == "primary"}, "freeze_commit": R.git("log", "-1", "--format=%H", "--", str(H.RES / "choices.json")).decode().strip(), **{k: ch[k] for k in ("code_commit", "code_sha256", "protocol_sha256", "inputs_sha256")},
        "results_sha256": {p.name: lc.sha_file(p) for p in sorted(H.RES.glob("*.*")) if p.name != "manifest.json"}, "start_marker": (H.RES / "scored/all_test_sets.started").read_text().strip(), "private_sha256": {**{f"scores/{p.name}": lc.sha_file(p) for p in (R.PRED, R.PREDB)}, **{f"heads/{p.name}": lc.sha_file(p) for p in sorted(R.HEADS.glob("*.npz"))}}}
    (H.RES / "manifest.json").write_text(json.dumps(j, indent=1)); print("MANIFEST", j["results"])

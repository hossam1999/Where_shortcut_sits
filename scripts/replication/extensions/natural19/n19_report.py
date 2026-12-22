"""A77 step 4: tables and manifest from the saved statistics (python n19_run.py write | manifest).  Values of earlier models are read from committed files, never recomputed."""
import json, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import n19 as N, n19_run as R
lc = N.lc


def committed():
    """Saved values of earlier models on split 1: [(model, bias 1, bias 0.9, file)]."""
    v = pd.read_csv(N.EPVT / "arms/v7l_comparison.csv").set_index("bias").ours_mean; f = "results/final/complete_rows/epvt.csv"; q = pd.read_csv(N.ROOT / f); vf = {b: float(q[q.benchmark.str.contains(rf"bias {re.escape(b)} \(")].vF_img_PD.iloc[0]) for b in ("1", "0.9")}
    t = (N.EPVT / "arms/comparison_bias1_0.9.md").read_text(); m = re.search(r"ERM \(5 seeds, reference\): bias 1 ([\d.]+), bias 0\.9 ([\d.]+)", t)
    return [("vF-img-PD (PanDerm-L, erases artifact labels)", vf["1"], vf["0.9"], f), ("v7L", float(v[1.0]), float(v[0.9]), "results/replication/epvt/arms/v7l_comparison.csv"), ("ERM (five seeds)", float(m[1]), float(m[2]), "results/replication/epvt/arms/comparison_bias1_0.9.md")]


f = lambda r, a="lo95", b="hi95": "undefined" if pd.isna(r["estimate"]) else f"{r['estimate']:.3f}" + (f" [{r[a]:.3f}, {r[b]:.3f}]" if r.get(a) is not None and not pd.isna(r.get(a)) else "")


def tables(S, ch, prep, place):
    U = [r for r in S["rows"] if not (r["kind"] == "image-level version")]; Q = {r["quantity"]: r for r in U}; IMG = {r["quantity"]: r for r in S["rows"] if r["kind"] == "image-level version"}; per = pd.DataFrame(S["per_split"]); arms = S["arms_scored"]; md = ["### Primary contrasts\n", "| Label | Contrast | Estimate [97.5 % interval] | Image-level version [97.5 %] | Result |", "|---|---|---|---|---|"]
    for q in ("Q1: T4 - EPVT, bias 1, split 1", "Q2: T4 - T3, bias 1, mean of splits 1-5"): md.append(f"| * | **{q}** | {f(Q[q], 'lo975', 'hi975')} | {f(IMG[q], 'lo975', 'hi975')} | {Q[q]['result']} |")
    t = Q["T4 beside the published EPVT value, bias 1, split 1"]; md += ["", f"T4 at bias 1, split 1: {f(t)} (95 %) beside the published 0.746 (read from Fig. 3a, ±0.005), unpaired: {t['result'].lower()}."]
    md += ["", "### AUROC of every arm [95 % interval]\n", "| Label | Test set | " + " | ".join(arms) + " | EPVT (5 saved seeds) |", "|---|---|" + "---|" * (len(arms) + 1)] + [f"| * | bias 1, split {k} | " + " | ".join(f(Q[f"{a}, bias 1, split {k}"]) for a in arms) + f" | {f(Q['EPVT (five saved seeds), bias 1, split 1']) if k == 1 else '–'} |" for k in range(1, 6)]
    md += ["| * | **bias 1, mean of splits 1-5** | " + " | ".join(f(Q[f"{a}, bias 1, mean of splits 1-5"]) for a in arms) + " | – |", "| * | bias 0.9, split 1 | " + " | ".join(f(Q[f"{a}, bias 0.9, split 1"]) for a in arms) + f" | {f(Q['EPVT (five saved seeds), bias 0.9, split 1'])} |"]
    P = [("T4", "T3"), ("T2", "T1"), ("N1", "N0"), ("T4", "N0"), ("T4", "N1")]; g = lambda a, b, k: Q.get(f"{a} - {b}, bias 1, split {k}"); md += ["", "### Differences between arms [95 % interval]\n", "| Label | Contrast | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 | Mean of splits 1-5 | Bias 0.9, split 1 |", "|---|---|---|---|---|---|---|---|---|"]
    for a, b in P: m = Q["Q2: T4 - T3, bias 1, mean of splits 1-5"] if (a, b) == ("T4", "T3") else Q[f"{a} - {b}, bias 1, mean of splits 1-5"]; md.append(f"| * | {a} − {b} | " + " | ".join(f(g(a, b, k)) for k in range(1, 6)) + f" | {f(m)} | {f(Q[f'{a} - {b}, bias 0.9, split 1'])} |")
    md += [f"| * | T4 − EPVT | {f(Q['Q1: T4 - EPVT, bias 1, split 1'])} | – | – | – | – | – | {f(Q['T4 - EPVT, bias 0.9, split 1'])} |", "", "### Earlier models on split 1 (saved values, not recomputed)\n", "| Label | Model | Bias 1 | Bias 0.9 | File |", "|---|---|---|---|---|"] + [f"| * | {n} | {a:.3f} | {b:.3f} | `{p}` |" for n, a, b, p in committed()]
    md += ["", "### Subsets of the bias-1 test sets (mean of splits 1-5) [95 % interval]\n", "| Label | Subset | Images per split | Melanomas per split | T4 | T3 | T4 − T3 |", "|---|---|---|---|---|---|---|"]
    for kind in ("subset", "artifact group"):
        for tag in dict.fromkeys(r["quantity"].split(", ", 1)[1] for r in U if r["kind"] == kind): a, b, d = Q[f"T4, {tag}"], Q[f"T3, {tag}"], Q.get(f"T4 - T3, {tag}"); md.append(f"| * | {tag} | {a['images_per_split']} | {a['melanoma_per_split']} | {f(a)} | {f(b)} | {f(d) if d else 'undefined'} |")
    md += ["", "### Unbiased check: `test_bias_0_1`, images in no training or validation file of that bias [95 % interval]\n", "| Label | Trained at | Images (melanomas) | T4 | T3 | N0 | EPVT | T4 − EPVT |", "|---|---|---|---|---|---|---|---|"] + [f"| * | bias {b} | {Q[f'T4, test_bias_0_1, trained at bias {b}']['images_per_split']} ({Q[f'T4, test_bias_0_1, trained at bias {b}']['melanoma_per_split']}) | " + " | ".join(f(Q[f"{a}, test_bias_0_1, trained at bias {b}"]) for a in ("T4", "T3", "N0", "EPVT", "T4 - EPVT")) + " |" for b in ("1", "0.9")]
    p5 = per[per.arm != "EPVT"]; b1 = p5[p5.bias == "1"].groupby("arm")[["balanced_accuracy", "sensitivity", "specificity"]].mean(); b9 = p5[p5.bias == "0.9"].set_index("arm"); md += ["", "### Decisions at 0.5\n", "| Label | Arm | Bias 1 (mean of splits): balanced accuracy | sensitivity | specificity | Bias 0.9: balanced accuracy | sensitivity | specificity |", "|---|---|---|---|---|---|---|---|"] + [f"| * | {a} | " + " | ".join(f"{d.loc[a, c]:.3f}" for d in (b1, b9) for c in ("balanced_accuracy", "sensitivity", "specificity")) + " |" for a in arms]
    md += ["", "### Chosen settings (validation data only)\n", "| Label | Set | " + " | ".join(N.ARMS) + " |", "|---|---|" + "---|" * 6]
    for s, q in ch["sets"].items(): md.append(f"| * | {s} | " + " | ".join((f"C {c['C']}" + (f", λ {c['lambda']}" if c["lambda"] else "") + f"; val {c['val_auroc']:.3f}" + (f"; {c['n_failed_candidates']} failed" if c["n_failed_candidates"] else "")) if c["status"] == "ok" else c["status"] for c in (q["choices"][a] for a in N.ARMS)) + " |")
    md += ["", "### Images\n", "| Label | Set | Training (melanomas): released → used | Validation: released → used | Test (melanomas) | Test images whose lesion is in training | Test images without a lesion ID |", "|---|---|---|---|---|---|---|"]
    for r in prep["sets"]: q = place["sets"][r["set"]]; md.append(f"| * | {r['set']} | {r['train_images']:,} ({r['train_melanoma']:,}) → {q['train']['kept']:,} ({q['train']['kept_melanoma']:,}) | {r['val_images']:,} → {q['val']['kept']:,} | {r['test_images']:,} ({r['test_melanoma']:,}) | {r['test_images_whose_lesion_is_in_training']:,} | {r['test_without_lesion_id']:,} |")
    return "\n".join(md) + "\n"


def write(out=None):
    out = Path(out or N.RES); S = json.load(open(N.PRIV / "stats.json")); L = lambda n: json.load(open(N.PRIV / n)); t = tables(S, json.load(open(N.RES / "choices.json")), L("prep_data.json"), L("prep_place.json")); pd.DataFrame(S["rows"]).to_csv(out / "results.csv", index=False); pd.DataFrame(S["per_split"]).to_csv(out / "per_split.csv", index=False); (N.PRIV / "tables.md" if out == N.RES else out / "tables.md").write_text(t); print(t)


def manifest():
    ch = json.load(open(N.RES / "choices.json")); S = json.load(open(N.PRIV / "stats.json")); j = {"study": ch["study"], "written_utc": time.strftime("%F %H:%M", time.gmtime()), "results": {r["quantity"]: r["result"] for r in S["rows"] if r["kind"] == "primary"}, "freeze_commit": R.git("log", "-1", "--format=%H", "--", str(N.RES / "choices.json")).decode().strip(), **{k: ch[k] for k in ("code_commit", "code_sha256", "protocol_sha256", "inputs_sha256", "clean_inputs_sha256")},
        "results_sha256": {p.name: lc.sha_file(p) for p in sorted(N.RES.glob("*.*")) if p.name != "manifest.json"}, "start_marker": (N.RES / "scored/all_test_sets.started").read_text().strip(), "private_sha256": {"scores/predictions.csv.gz": lc.sha_file(R.PRED), **{f"heads/{p.name}": lc.sha_file(p) for p in sorted(R.HEADS.glob("*.npz"))}}}
    (N.RES / "manifest.json").write_text(json.dumps(j, indent=1)); print("MANIFEST", j["results"])

"""Export sanitized aggregate records of the post-X3 multiclass work into the repository (no identifiers, no per-image data).
Reads private study folders; writes results/extensions/multiclass_final and docs/extensions/multiclass_final/registrations.
Absolute container paths in records are replaced by <WORKSPACE>/. Run from the repository root."""
import json, re, shutil, sys, csv
from pathlib import Path
import numpy as np
P = Path("/workspace/data/extensions"); R = Path("results/extensions/multiclass_final"); D = Path("docs/extensions/multiclass_final/registrations")
S = Path("scripts/extensions/multiclass_final")
BAD = re.compile(r"ISIC_\d{5}|PAT_\d|IL_\d{4}|/root/|/tmp/|\d+\.\d+\.\d+\.\d+:\d+|@gmail|X-Amz|redivis|token", re.I)
CLS = ["melanoma", "squamous cell carcinoma", "nevus", "basal cell carcinoma", "seborrheic keratosis", "actinic keratosis", "solar lentigo", "dermatofibroma", "vascular lesion"]
ARMNAME = {"R0": "PanDerm-L linear probe (R0)", "R7": "v7L (R7)", "T4-9": "T4-9", "T4-9b": "T4-9b"}

def clean(text):
    text = text.replace("/workspace/", "<WORKSPACE>/")
    hits = BAD.findall(text)
    assert not hits, f"sensitive pattern {hits[:3]}"
    return text

def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(clean(Path(src).read_text()))

def chronology(src, dst):
    keep = []
    for line in Path(src).read_text().splitlines():
        r = json.loads(line); keep.append(json.dumps(r, sort_keys=True))
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(clean("\n".join(keep) + "\n"))

# ---------- raw aggregate records
for f in ("bcn_table.json", "cbd_table.json", "choices.json", "registration.json"): put(P / "t4_bench_v1" / f, R / "t4b" / f)
put(P / "t4_bench_v1_record/input_hashes.json", R / "t4b/input_hashes.json"); chronology(P / "t4_bench_v1_record/run_log.jsonl", R / "t4b/chronology.jsonl")
for f in ["eval.json", "audit.json", "seal.json"] + [f"choice_rs{k}.json" for k in range(5)]: put(P / "t4_ls_v1" / f, R / "t4ls" / f)
chronology(P / "t4_ls_v1_record/run_log.jsonl", R / "t4ls/chronology.jsonl")
for f in ["eval.json", "seal.json", "choice_released.json"] + [f"choice_rs{k}.json" for k in range(5)]: put(P / "t4b9_v1" / f, R / "t4b9" / f)
chronology(P / "t4b9_v1_record/run_log.jsonl", R / "t4b9/chronology.jsonl")
W = P / "t4_9_decision_pilot_work"
for f in ("pilot_output.json", "analysis.json"): put(W / f, R / "decision_pilot" / f)
for f in ("refit_provenance.json", "t4_provenance.json"): put(W / "inputs" / f, R / "decision_pilot" / f)
chronology(P / "milk10k_v1_record/run_log.jsonl", R / "milk10k/chronology.jsonl")
# registrations and reports (as written at the time)
for src, name in [(P / "t4_bench_v1_record/REGISTRATION.md", "T4B_REGISTRATION.md"), (P / "t4_bench_v1_record/REPORT.md", "T4B_REPORT.md"),
                  (P / "t4_ls_v1_record/REGISTRATION.md", "T4LS_REGISTRATION.md"), (P / "t4b9_v1_record/REGISTRATION.md", "T4B9_REGISTRATION.md"),
                  (W / "PROTOCOL_FROZEN.md", "DECISION_PILOT_PROTOCOL_FROZEN.md"), (W / "FEASIBILITY_LOG.md", "DECISION_PILOT_LOG.md"),
                  (P / "milk10k_v1_record/REGISTRATION.md", "MILK10K_REGISTRATION.md"), (P / "milk10k_plan/PLAN.md", "MILK10K_PLAN.md"),
                  ("/workspace/t4_9_decision_pilot_src/README.md", "DECISION_PILOT_README_as_supplied.md"),
                  ("/workspace/t4_lp_src/START_HERE.md", "T4LP_START_HERE_as_supplied.md"), ("/workspace/t4_lp_src/METHOD.md", "T4LP_METHOD_as_supplied.md"),
                  ("/workspace/t4_bench_kit/kit/T4_BENCHMARK_AGENT.md", "T4B_BRIEF_as_supplied.md")]:
    put(src, D / name)

# ---------- unified tables from the T4B9 evaluation (contains R0, R7, T4-9, T4-9b on identical images)
e = json.loads((P / "t4b9_v1/eval.json").read_text()); MET = ["wf1", "bacc", "auroc_w", "aupr_w"]
rows = []
for ev in ("released", "lesion_disjoint"):
    E = e[ev]
    for a in ("R0", "R7", "T4-9", "T4-9b"):
        for m in MET:
            iv = E["arm_intervals"][a][m]; rows.append({"evaluation": ev, "arm": ARMNAME[a], "metric": m, "value": E["points"][a][m],
                 "ci95_lo": iv["ci95"][0], "ci95_hi": iv["ci95"][1], "draws_valid": iv["valid"], "source": "T4B9-20261220-v1 eval.json"})
    rows += [{"evaluation": ev, "arm": "T4-LP", "metric": m, "value": "", "ci95_lo": "", "ci95_hi": "", "draws_valid": "", "source": "closed at validation screen (see t4lp/screen.json)"} for m in MET]
R.mkdir(parents=True, exist_ok=True)
def wcsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
wcsv(R / "unified_comparison.csv", rows)
pd_rows = []
for ev in ("released", "lesion_disjoint"):
    for c, v in e[ev]["contrasts"].items():
        for m in MET:
            x = v[m]; pd_rows.append({"evaluation": ev, "contrast": c.replace("R0", "PanDerm").replace("R7", "v7L"), "metric": m, "diff": x["diff"],
                 "ci95_lo": x["ci95"][0], "ci95_hi": x["ci95"][1], "adjusted_lo": "", "adjusted_hi": "", "adjusted_level": "none registered",
                 "p_two_sided": x["p"], "draws_valid": x["valid"], "source": "T4B9-20261220-v1"})
t = json.loads((P / "t4_ls_v1/eval.json").read_text())["crossed_bootstrap"]["contrasts"]
for c, v in t.items():
    for m in MET:
        x = v[m]; pd_rows.append({"evaluation": "lesion_disjoint", "contrast": c.replace("R0", "PanDerm").replace("R7", "v7L"), "metric": m, "diff": x["diff"],
             "ci95_lo": x["ci95"][0], "ci95_hi": x["ci95"][1], "adjusted_lo": x.get("adj975", ["", ""])[0], "adjusted_hi": x.get("adj975", ["", ""])[1],
             "adjusted_level": "97.5% Bonferroni (family of 2, wF1 only)" if "adj975" in x else "none registered", "p_two_sided": x["p"], "draws_valid": x["valid"], "source": "T4LS-20261220-v1"})
b = json.loads((P / "t4_bench_v1/bcn_table.json").read_text()); kmap = {"weighted_f1": "wf1", "balanced_accuracy": "bacc", "weighted_ovr_auroc": "auroc_w", "weighted_average_precision": "aupr_w"}
for k, m in kmap.items():
    x = b[k]; pd_rows.append({"evaluation": "released", "contrast": "T4-9 - PanDerm", "metric": m, "diff": x["delta"], "ci95_lo": x["ci95"][0], "ci95_hi": x["ci95"][1],
         "adjusted_lo": x.get("adjusted_ci", ["", ""])[0], "adjusted_hi": x.get("adjusted_ci", ["", ""])[1],
         "adjusted_level": "97.5% Bonferroni (family of 2: CBDebug + BCN, wF1 only)" if "adjusted_ci" in x else "none registered",
         "p_two_sided": x["p_two_sided"], "draws_valid": x["valid"], "source": "T4B-20261220-v1 (kit bootstrap, image-level on released split)"})
c = json.loads((P / "t4_bench_v1/cbd_table.json").read_text())
pd_rows.append({"evaluation": "CBDebug ISIC splits (binary)", "contrast": "T4 - reproduced CBDebug", "metric": "auroc", "diff": c["delta"], "ci95_lo": c["ci95"][0], "ci95_hi": c["ci95"][1],
     "adjusted_lo": c["adjusted_ci"][0], "adjusted_hi": c["adjusted_ci"][1], "adjusted_level": "97.5% Bonferroni (family of 2)", "p_two_sided": c["p_two_sided"], "draws_valid": c["valid"], "source": "T4B-20261220-v1"})
wcsv(R / "paired_differences.csv", pd_rows)
ps = []
for ev in ("released", "lesion_disjoint"):
    for r in e[ev]["per_split"]:
        ps.append({"evaluation": ev, "split": ("released" if ev == "released" else f"rs{r['split']}"), "arm": ARMNAME[r["arm"]], **{m: r[m] for m in MET}})
wcsv(R / "per_split.csv", ps)
pc = []
for ev in ("released", "lesion_disjoint"):
    for a in ("R0", "R7", "T4-9", "T4-9b"):
        for i, cn in enumerate(CLS):
            pc.append({"evaluation": ev, "arm": ARMNAME[a], "class": cn, "recall": e[ev]["points"][a][f"recall_{i}"], "f1": e[ev]["points"][a][f"f1_{i}"]})
wcsv(R / "per_class.csv", pc)
# frozen settings
fz = []
for k in range(5):
    a = json.loads((P / f"t4_ls_v1/choice_rs{k}.json").read_text()); fz.append({"model": "T4-9", "split": f"rs{k}", "class_balance_p": 0, "C": a["choice"]["C"], "lambda": a["choice"]["lambda"], "val_wf1": a["choice"]["wf1"], "val_bacc": "", "flags_used": a["flags_used"], "state_sha256": a["state_sha256"]})
ch = json.loads((P / "t4_bench_v1/choices.json").read_text()); fz.append({"model": "T4-9", "split": "released", "class_balance_p": 0, "C": ch["choice"]["C"], "lambda": ch["choice"]["lambda"], "val_wf1": ch["choice"]["wf1"], "val_bacc": "", "flags_used": "", "state_sha256": ch["sha256"]})
for s in ["released"] + [f"rs{k}" for k in range(5)]:
    a = json.loads((P / f"t4b9_v1/choice_{s}.json").read_text()); x = a["choice"]
    fz.append({"model": "T4-9b", "split": s, "class_balance_p": x["pow"], "C": x["C"], "lambda": x["lambda"], "val_wf1": x["wf1"], "val_bacc": x["bacc"], "flags_used": a["flags_used"], "state_sha256": a["state_sha256"]})
wcsv(R / "frozen_settings.csv", fz)
tr = []
for s in ["released"] + [f"rs{k}" for k in range(5)]:
    for t in json.loads((P / f"t4b9_v1/choice_{s}.json").read_text())["trials"]:
        tr.append({"model": "T4-9b grid", "split": s, "p": t["pow"], "lambda": t["lambda"], "C": t["C"], "val_wf1": t.get("wf1"), "val_bacc": t.get("bacc"), "score": t.get("score"), "n_iter": t.get("n_iter"), "converged": t.get("wf1") is not None})
wcsv(R / "t4b9_validation_trials.csv", tr)
print("exported", len(list(R.rglob("*"))), "result files;", len(list(D.glob("*"))), "registrations")

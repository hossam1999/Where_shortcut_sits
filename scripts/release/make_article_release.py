"""Export the code-only public repository of the article (lesion-mask-shortcuts).

  python scripts/release/make_article_release.py /path/to/empty/target_dir

Goes in: the scripts of the studies in the article, every project module they import, and their tests.  clean.py removes
links to internal documents from comments and drops checks that only the project itself needs.
Stays out: protocols, results, predictions, images, features, weights, manuscripts, prompts, status logs, reader-study files, third-party code.
Stops if a file looks as if it holds a credential."""
import collections, os, re, subprocess, sys
from pathlib import Path

from clean import clean

ROOT = Path(__file__).resolve().parents[2]; E = "scripts/replication/extensions/"
STUDIES = ["assignments_crossed", "changed_position", "combined_method", "copies_isic2019", "cpt", "encoder_location", "external_benchmark", "final_checks", "final_outputs",
           "gain_by_position", "hair_location", "hair_specific", "last_checks", "loc_confirm", "marked_sensitivity", "matched_whole", "mskcc_diagnosis", "natural19", "own_tests", "panderm_loc",
           "retune_isic", "same_encoder", "x1_followup", "a7_a8_pad"]
ENTRY = ["scripts/run_transplant.py", "scripts/run_finetune_spec.py", "scripts/run_spec_e13.py", "scripts/data/train_lesion_unet.py", "scripts/data/prepare_isic2019.py", "scripts/data/prepare_spec_cohort.py",
         "scripts/data/train_unet_spec.py", "scripts/replication/isic2019_artifacts/audit.py", E + "closeout/baseline_audit.py"]
MOVE = {"docs/extensions/isic_matched_20261221/isicx.py": E + "isic_matched/isic_matched.py"}
DROP = {"test_p4_phases.py", "agent_run.py", "x1_report.py", "backup_manifest.py", "inventory.py", "private_inventory.py", "regen.py", "x2cd_regen_core.py", "private_inventory_x3.py", "export_sanitized.py"}      # bookkeeping of private files; a test that reads an old private commit
NEVER = ("scripts/replication/p23_pewton/", "scripts/replication/p9c_silverlining/", "scripts/replication/p16_cbdebug/cbdebug.py", "scripts/replication/armd_train.py",
         "scripts/replication/p1_location_arms.py", "scripts/replication/p3_train.py", "scripts/replication/p4_train.py", "third_party/", "scripts/release/",  # copies, ports or patches of other authors' code
         "scripts/extensions/multiclass_final/milk10k/", "scripts/extensions/multiclass_final/t4_lp/", "scripts/extensions/multiclass_final/decision_pilot/",
         "scripts/extensions/multiclass_final/t4b9/", "scripts/extensions/multiclass_final/t4zb/", E + "x1_followup/B4/", E + "x2/", E + "x2_final/")   # data set or methods not in the article
SECRET = re.compile(r"(KGAT_[A-Za-z0-9]{8,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY"
                    r"|[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|alexu)\.|(?i:api[_-]?key|access[_-]?token|auth[_-]?token|password)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{20,})")


def git(*a): return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True, env={**os.environ, "TZ": "UTC"}).stdout


def modules():
    al = [f for f in git("ls-files", "scripts", "src", "tests").split("\n") if f.endswith(".py")]; tracked = set(al); by = collections.defaultdict(list)
    for f in al: by[Path(f).stem].append(f)
    seed = [f for f in al if any(f.startswith(E + s + "/") for s in STUDIES) or f.startswith("scripts/extensions/multiclass_final/")] + [f for f in ENTRY if f in tracked]
    seed += [f for f in al if f.startswith("tests/extensions/") and "reader_review" not in f]; seen, todo = {}, [(f, "entry") for f in seed if Path(f).name not in DROP]
    while todo:
        f, why = todo.pop()
        if f in seen or f.startswith(NEVER) or Path(f).name in DROP or "reader_review" in f: continue
        seen[f] = why; src = (ROOT / f).read_text()
        names = re.findall(r"^\s*(?:from\s+([\w.]+)\s+import\s+([^\n#]+)|import\s+([^\n#]+))|;\s*(?:from\s+([\w.]+)\s+import\s+([^\n;#]+)|import\s+([^\n;#]+))|:\s*import\s+([^\n;#]+)", src, re.M)
        want = set()
        for a, b, c, d, e2, g, h in names:
            for m, items in ((a, b), (d, e2)):
                if m: want.add(m); want |= {f"{m}.{x.split(' as ')[0].strip(' ()')}" for x in items.split(",")}
            for grp in (c, g, h): want |= {x.split(" as ")[0].strip().split(";")[0] for x in grp.split(",") if x.strip()}
        want |= set(re.findall(r"\bwtss(?:\.[a-z_0-9]+)+", src)) | set(re.findall(r"(?:^|[;:])\s*(?:import|from)\s+(\w+)", src, re.M))
        for w in want:
            if w.startswith("wtss"):
                p = "src/" + w.replace(".", "/")
                todo += [(q, f) for q in (p + ".py", p + "/__init__.py") if q in tracked]; continue
            c = by.get(w.split(".")[0], [])
            if len(c) > 1:
                near = [q for q in c if Path(q).parent == Path(f).parent] + [q for q in c if Path(q).parent.name in src]
                c = near or [q for q in c if "tests/" not in q]
            todo += [(q, f) for q in c if q.startswith("tests/") <= f.startswith("tests/")]
    return seen


def main(target):
    if target.exists() and any(q.name != ".git" for q in target.iterdir()): sys.exit(f"{target} is not empty")
    code = modules(); out = {f: f for f in code} | MOVE
    text = {b: clean((ROOT / a).read_text(), a) for a, b in out.items()}
    for n in ("README.md", "requirements.txt", "conftest.py", "gitignore", "LICENSE", "DATA_MANIFEST.md"): text[{"gitignore": ".gitignore", "DATA_MANIFEST.md": "docs/DATA_MANIFEST.md"}.get(n, n)] = (ROOT / "scripts/release/article" / n).read_text()
    text["pyproject.toml"] = ('[build-system]\nrequires = ["setuptools>=68"]\nbuild-backend = "setuptools.build_meta"\n\n[project]\nname = "wtss"\nversion = "1.0.0"\n'
                              'description = "Code of the article: Where the shortcut sits"\nrequires-python = ">=3.12"\nlicense = {text = "MIT"}\n\n[tool.setuptools.packages.find]\nwhere = ["src"]\n')
    bad = [f for f, t in text.items() if SECRET.search(t)]
    if bad: sys.exit("credential-like or private text, nothing exported: " + ", ".join(bad))
    for f, t in text.items(): (target / f).parent.mkdir(parents=True, exist_ok=True); (target / f).write_text(t)
    print(len(out), "code files"); return out


if __name__ == "__main__": main(Path(sys.argv[1]).resolve())

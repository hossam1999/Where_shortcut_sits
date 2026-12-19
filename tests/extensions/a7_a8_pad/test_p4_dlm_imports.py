"""P4.3 masked-only DermLIP score: in a fresh lane process the validation-only selection must find `probe` (src/).

Regression for the P4.3-masked-score stop of 2026-12-19 07:44 (ModuleNotFoundError: No module named 'probe' in probe_choose, before
any selection fit). p4_score imported `data` (which puts src/ on sys.path and forces CPU float64 probes) before its DermLIP selection;
p4_dlm_score did not. Synthetic data only.
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m pytest -q tests/extensions/a7_a8_pad/test_p4_dlm_imports.py"""
import inspect, os, subprocess, sys, textwrap
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; HERE = ROOT / "scripts/replication/extensions/a7_a8_pad"
sys.path[:0] = [str(HERE)]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import p4

CODE = textwrap.dedent('''
    import sys; sys.path.insert(0, %r); sys.argv = ["run.py", "p4_dlm_score"]
    import numpy as np, run as R, p4
    %s
    r = np.random.default_rng(0); X = r.standard_normal((200, 16)); y = (X[:, 0] + 0.5 * r.standard_normal(200) > 0).astype(int)
    rec = p4.probe_choose(X[:150], y[:150], X[150:], y[150:], (r.random((150, 1)) < 0.3).astype(int), True)
    print("OK", rec["status"])
''')


def _run(pre):
    return subprocess.run([sys.executable, "-c", CODE % (str(HERE), pre)], capture_output=True, text=True, cwd=str(ROOT),
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})


def test_fresh_process_without_data_import_reproduces_the_failure():
    r = _run("pass"); assert r.returncode != 0 and "No module named 'probe'" in r.stderr


def test_fresh_process_with_the_score_setup_runs_the_selection():
    r = _run("import data as Dt; Dt.cpu_leace()"); assert r.returncode == 0, r.stderr[-2000:]; assert "OK" in r.stdout


def test_p4_dlm_score_sets_up_before_selection():
    src = inspect.getsource(p4.p4_dlm_score)
    assert src.index("import data as Dt; Dt.cpu_leace()") < src.index('frozen_or_select("p4_dlm", p4_dlm_select)')
    assert "import data as Dt" in inspect.getsource(p4.p4_score).split("frozen_or_select")[0]     # same setup as P4-score's DermLIP selection

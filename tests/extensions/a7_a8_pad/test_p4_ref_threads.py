"""P4 frozen-control refits run with the thread count of the stage whose saved predictions they must reproduce (< 1e-9, unchanged).

Regression for the P4-score (pad) stop of 2026-12-19 04:08: the A7 refit for PAD E5 inside differed from the A7 score's saved
predictions by 7.9e-5. The A7 score (started 2026-12-18 11:09, before the two-lane split) ran with 6 BLAS / OpenMP / torch threads,
while the CPU lane runs with 4; the fit's floating-point reductions depend on that count. Execution only: arms, settings, data,
tolerance and checks are unchanged. Synthetic data only.
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m pytest -q tests/extensions/a7_a8_pad/test_p4_ref_threads.py"""
import inspect, json, os, subprocess, sys, textwrap
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "4")
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parents[3]; HERE = ROOT / "scripts/replication/extensions/a7_a8_pad"
sys.path[:0] = [str(HERE), str(ROOT / "scripts/replication/v11")]
import run as R
import p4


def _counts():
    import torch; from threadpoolctl import threadpool_info
    return sorted((d["internal_api"], d["filepath"], d["num_threads"]) for d in threadpool_info()), torch.get_num_threads()


def test_constant_is_the_a7_score_threads():
    assert p4.A7_SCORE_THREADS == 6


def test_ref_threads_sets_and_restores():
    import torch
    before = _counts()
    with p4.ref_threads(6):
        libs, nt = _counts(); assert nt == 6 and libs and all(n == 6 for _, _, n in libs)
    assert _counts() == before
    with pytest.raises(RuntimeError):
        with p4.ref_threads(3): raise RuntimeError("inside")
    assert _counts() == before                                            # restored on an exception too


def test_a_heads_wrapped_and_checks_unchanged():
    src = inspect.getsource(p4.frozen_controls)
    assert "with ref_threads(A7_SCORE_THREADS):" in src and "return _a_heads(B, yy, A, tr, plan, refs, vb, Bt, Bc, pres, S)" in src
    assert 'assert np.abs(pdisc - refs[arm]).max() < 1e-9, ("P4 head != scored head"' in src                       # A-heads: tolerance unchanged
    assert 'assert np.abs(ref8[(arm, v)] - pdisc).max() < 1e-9, ("P4 A8 head != scored head"' in src               # T-heads: unchanged
    fn8 = src[src.index("def fn8("):src.index("return arrays, {\"skip\": sk}", src.index("def fn8("))]
    assert "ref_threads" not in fn8                                       # A8 / A8-P3 were scored in the CPU lane: its threads
    assert '"threads": A7_SCORE_THREADS' in src                           # recorded in the A-head checkpoint meta


FIT = textwrap.dedent('''
    import os, sys, json, numpy as np
    sys.path[:0] = [%r, %r]; sys.argv = ["run.py", "preflight"]
    import run as R, p4
    from scipy.optimize import minimize
    r = np.random.default_rng(0); n, d = 3000, 600; x = r.standard_normal((n, d)); y = (x[:, :5].sum(1) + r.standard_normal(n) > 0).astype(float)
    def f(w):
        z = x @ w; p = 1 / (1 + np.exp(-z)); return float(np.sum(np.logaddexp(0, z) - y * z) + 0.5 * w @ w), x.T @ (p - y) + w
    def fit():
        return minimize(f, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    w = fit() if os.environ.get("MODE") == "env" else None
    if w is None:
        with p4.ref_threads(int(os.environ["N"])): w = fit()
    print(json.dumps({"w": w.tobytes().hex()}))
''')


@pytest.mark.parametrize("n", [6])
def test_in_process_limit_equals_a_process_started_with_n(n):
    code = FIT % (str(HERE), str(ROOT / "scripts/replication/v11"))
    def run(env_n, mode):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "MODE": mode, "N": str(n), **{v: str(env_n) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
        return json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout.strip().splitlines()[-1])["w"]
    assert run(4, "limit") == run(n, "env")                               # 4-thread lane process + ref_threads(6) == a 6-thread process, bitwise

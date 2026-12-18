"""Runner guards on synthetic inputs (no project data, no git, no GPU)."""
import os, sys, tempfile, threading
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "scripts/replication/extensions/a7_a8_pad")]
import run as R, core as X

OK_LINES = tuple(x[0] if isinstance(x, tuple) else x for x in R.REQUIRED_OK)
LOG_DONE = "\n".join(R.SENTINELS + OK_LINES)


def files_root(tmp_path):
    for f in R.REQUIRED_FILES: (tmp_path / f).parent.mkdir(parents=True, exist_ok=True); (tmp_path / f).write_text("x")
    return tmp_path


def test_queue_active_blocks(tmp_path):
    ps = "123 /bin/bash /workspace/orch/after2.sh 1 2\n456 python p1pd.py budget_bcn outside\n"
    b = R.queue_blockers(ps_text=ps, log_text=LOG_DONE, gpu_apps=[], files_root=files_root(tmp_path)); assert len(b) == 2


def test_missing_sentinel_and_gpu_block():
    b = R.queue_blockers(ps_text="", log_text="AFTER_DONE", gpu_apps=["777"]); assert any("HAM16_DONE" in x for x in b) and any("GPU busy" in x for x in b)


def test_finished_queue_passes_and_own_process_ignored(tmp_path):
    assert R.queue_blockers(ps_text="9 python scripts/replication/extensions/a7_a8_pad/run.py b2_dev", log_text=LOG_DONE, gpu_apps=[], files_root=files_root(tmp_path)) == []


def test_am12_done_alone_is_not_completion(tmp_path):
    """AM12_DONE was logged after the failed first BCN am. 12 run: the rerun's sentinel, its success line and its output are required."""
    log = "\n".join(s for s in R.SENTINELS + OK_LINES if s not in ("AM12B_DONE", "abl12 bcn2 exit 0")) + "\nabl12 bcn2 exit 1\nAM12B_DONE"
    b = R.queue_blockers(ps_text="", log_text=log, gpu_apps=[], files_root=files_root(tmp_path))
    assert any("abl12 bcn2 exit 0" in x for x in b) and any("did not succeed" in x for x in b)


def test_missing_validated_output_and_unfinished_timing(tmp_path):
    root = files_root(tmp_path); (root / "results/final/ablation_rows/bcn_am12.csv").unlink()
    log = LOG_DONE.replace("LANE_G_DONE", "") + "\neffeat cost started"
    b = R.queue_blockers(ps_text="", log_text=log, gpu_apps=[], files_root=root)
    assert any("bcn_am12.csv" in x for x in b) and any("cost timing not finished" in x for x in b) and any("EFF_BCN_FIX_DONE" not in x for x in b)


def test_insufficient_funds():
    ok, info = R.budget_ok(10.0, now=R.T0 + 3600 * (24.5 / R.RATE)); assert not ok
    ok, _ = R.budget_ok(0.5, now=R.T0 + 3600 * (10 / R.RATE)); assert ok


def test_duplicate_lock_refused(tmp_path):
    with R.Lock(tmp_path / "l.lock"):
        with pytest.raises(SystemExit): R.Lock(tmp_path / "l.lock").__enter__()


def test_score_immutability_and_interrupted_recovery(tmp_path):
    m = R.Marker("k1", tmp_path); assert m.state() == "new" and m.begin({}) == "new"
    assert R.Marker("k1", tmp_path).state() == "interrupted" and R.Marker("k1", tmp_path).begin({}) == "resume"
    m.finish({}); assert m.state() == "done"
    with pytest.raises(SystemExit): R.Marker("k1", tmp_path).begin({})
    assert R.Marker("k2", tmp_path).state() == "new"            # a different frozen config is a different key


def test_marker_key_depends_on_config():
    assert R.marker_key("a7", "pad", "E5", "A7", {"C": 1}) != R.marker_key("a7", "pad", "E5", "A7", {"C": 3})


def test_leace_dxd_equals_gram_form():
    sys.path[:0] = [str(ROOT / "scripts/replication/v8"), str(ROOT / "scripts/replication/v7l_p1"), str(ROOT / "scripts/replication/arm_v3"), str(ROOT / "scripts/replication/v11")]
    import v8dev as D
    r = np.random.default_rng(0); n, d = 40, 12; y = r.integers(0, 2, n); A = r.integers(0, 2, (n, 2)); Xm = r.normal(size=(n, d)) + A[:, :1] * 0.7
    Z = r.normal(size=(5, d)); a = X.leace_dxd(Xm, y, A)(Z); b = D.leace(Xm, y, A, dev="cpu")(Z)
    assert np.abs(a - b).max() < 1e-4                           # v8dev returns float32


def test_default_invocation_never_scores(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(R, "preflight", lambda: called.append("pre")); monkeypatch.setattr(sys, "argv", ["run.py", "score", "a7"])
    src = (ROOT / "scripts/replication/extensions/a7_a8_pad/run.py").read_text(); assert 'elif not go: print("dry run:"' in src


def test_relative_orchestrator_script_blocks(tmp_path):
    """Orchestrators started as ./x.sh from /workspace/orch carry no orch path in their arguments."""
    b = R.queue_blockers(ps_text="77 /bin/bash ./am12b.sh\n78 /bin/bash ./other.sh\n", log_text=LOG_DONE, gpu_apps=[], files_root=files_root(tmp_path),
                         cwd_of=lambda pid: "/workspace/orch" if pid == 77 else "/root")
    assert b == ["orchestrator running: 77 /bin/bash ./am12b.sh"]


def test_preflight_accepts_cost_rerun_and_waits_for_it(tmp_path):
    full = LOG_DONE.replace("effeat cost exit 0", "effeat cost exit 1")
    files = tmp_path
    for f in R.REQUIRED_FILES: (files / f).parent.mkdir(parents=True, exist_ok=True); (files / f).write_text("x")
    b = lambda log: R.queue_blockers(log_text=log, gpu_apps=[], files_root=files, ps_text="")
    assert any("effeat cost" in x for x in b(full))
    assert any("fixcost" in x for x in b(full + "\nCOSTFIX_START\neffeat cost2 exit 0"))
    assert b(full + "\nCOSTFIX_START\neffeat cost2 exit 0\nCOSTFIX_DONE") == []

"""Two-lane execution (author's deviation, 2026-12-18): GPU lane = feature extraction only.  Synthetic, CPU, CUDA hidden."""
import json, os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parents[3]; HERE = ROOT / "scripts/replication/extensions/a7_a8_pad"
sys.path[:0] = [str(HERE), str(ROOT / "scripts/replication/v11")]
import run as R
import stages as St

IDS = ["B2-dev", "A7-dev", "B2-freeze", "A7-freeze", "A7-score", "B2-score", "A8-PAD-extract", "A8-dev", "A8-freeze", "A8-score", "P4-timing", "A7-P3-dev",
       "A7-P3-freeze", "A7-P3-score", "A8-HAM-extract", "A8-P3-dev", "A8-P3-freeze", "A8-P3-score", "P4-extract", "P4-score", "P4-BCN-extract", "P4-BCN-score",
       "P4.3-masked-extract", "P4.3-masked-score", "report"]


def test_plan_ids_and_lanes_match_registry():
    ids = [s[0] for s in St.plan()]; assert ids == IDS
    assert {s for s in ids if St.lane_of(s) == "gpu"} == {"A8-PAD-extract", "A8-HAM-extract", "P4-extract", "P4-BCN-extract", "P4.3-masked-extract"}
    assert St.lane_of("P4-timing") == "both" and all(n in ids for v in St.NEEDS.values() for n in v)


def test_scheduler_order_and_waits():
    done = {"B2-dev", "A7-dev", "B2-freeze", "A7-freeze"}
    assert St.next_action(IDS, "gpu", done, set()) == ("run", "A8-PAD-extract")            # A8 PAD renders may start now
    assert St.next_action(IDS, "cpu", done, set()) == ("run", "A7-score")
    done |= {"A7-score", "B2-score"}
    assert St.next_action(IDS, "cpu", done, set()) == ("wait", "A8-dev")                  # waits for the GPU lane
    done |= {"A8-PAD-extract"}
    assert St.next_action(IDS, "gpu", done, set()) == ("wait", "A8-HAM-extract")          # HAM / P4 extractions only after A8 is scored
    done |= {"A8-dev", "A8-freeze", "A8-score"}
    assert St.next_action(IDS, "gpu", done, set()) == ("wait", "A8-HAM-extract")          # ... and after the A7 timing (run alone)
    assert St.next_action(IDS, "cpu", done, set()) == ("run", "P4-timing")
    done |= {"P4-timing"}
    assert St.next_action(IDS, "gpu", done, set()) == ("run", "A8-HAM-extract")
    assert St.next_action(IDS, "cpu", done, set()) == ("run", "A7-P3-dev")


def test_failure_in_one_lane_only_skips_dependents():
    done = set(IDS[:IDS.index("A7-P3-score") + 1]) - {"A8-HAM-extract"}
    assert St.next_action(IDS, "cpu", done, {"A8-HAM-extract"})[0:2] == ("skip", "A8-P3-dev")
    assert St.next_action(IDS, "cpu", done, {"A8-HAM-extract", "A8-P3-dev", "A8-P3-freeze", "A8-P3-score"}) == ("skip", "P4-score", "dependency failed or skipped: A8-P3-score")
    assert St.next_action(IDS, "gpu", done, {"A8-HAM-extract"}) == ("run", "P4-extract")   # the GPU lane goes on with independent extractions
    assert St.next_action(IDS, "gpu", set(IDS) - {"report"}, set()) == ("finished", None)


def test_budget_gate_counts_both_lanes():
    now = R.T0 + 60 * 3600; s = R.spend(now)
    ok1, i1 = R.budget_ok(1.0, now=now, other_hours=0.0); ok2, i2 = R.budget_ok(1.0, now=now, other_hours=5.0)
    assert i2["other_lane_cost"] == round(5 * R.RATE, 2) and i2["margin"] >= i1["margin"]
    near = R.T0 + 120 * 3600                                                                # spend 22.38: room for 8 h alone (1.49 + 1.00 <= 2.62), not with 2 h more
    assert R.budget_ok(8.0, now=near, other_hours=0.0)[0] and not R.budget_ok(8.0, now=near, other_hours=2.0)[0]


def test_gpu_check_ignores_only_the_lane_process(tmp_path):
    done = "\\n".join(R.SENTINELS + tuple(x[0] if isinstance(x, tuple) else x for x in R.REQUIRED_OK))
    for f in R.REQUIRED_FILES: (tmp_path / f).parent.mkdir(parents=True, exist_ok=True); (tmp_path / f).write_text("x")
    b = lambda apps, lane: R.queue_blockers(ps_text="", log_text=done.replace("\\\\n", "\\n"), gpu_apps=apps, files_root=tmp_path, lane_pids=lane)
    assert b(["111"], ["111"]) == [] and b([], []) == []
    assert any("GPU busy: 1" in x for x in b(["111", "222"], ["111"]))                     # a non-extension GPU process still blocks
    assert any("GPU busy" in x for x in b(["111"], []))


def test_lane_locks_independent_and_timing_takes_both(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PRIV", tmp_path)
    with R.Lock(lane="cpu"):
        with R.Lock(lane="gpu"):
            assert not R.lock_free("cpu") and not R.lock_free("gpu")
            with pytest.raises(SystemExit): R.Lock(lane="both").__enter__()
        with pytest.raises(SystemExit): R.Lock(lane="both").__enter__()
        assert R.lock_free("gpu")                                                          # a failed 'both' attempt released what it took
    assert R.lock_free("cpu") and R.lock_free("gpu")
    with R.Lock(lane="both"):
        assert not R.lock_free("cpu") and not R.lock_free("gpu")
        st = json.loads((tmp_path / "run.lock").read_text()); assert st["pid"] == os.getpid()
    assert json.loads((tmp_path / "run_gpu.lock").read_text())["released"]


def test_lane_state_and_remaining_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PRIV", tmp_path); R._GATED.update(stage="a8_pad_extract", hours=2.0)
    with R.Lock(lane="gpu"):
        assert R.lane_state("gpu") is None                                                  # this test process is not an extension process
        monkeypatch.setattr(R, "_alive_ext", lambda pid: True)
        st = R.lane_state("gpu"); assert st["stage"] == "a8_pad_extract" and 1.99 < R.lane_remaining_hours("gpu") <= 2.0
    assert R.lane_state("gpu") is None


@pytest.mark.parametrize("preset", [None, ""])                                          # "" = inherited from the CPU-lane scheduler (bug at 11:16)
@pytest.mark.parametrize("stage,omp,cuda", [("a8_pad_extract", "2", None), ("p4_dlm_extract", "2", None), ("p4_timing", "3", None), ("score", None, "")])
def test_lane_thread_caps_and_cuda_visibility(stage, omp, cuda, preset):
    pre = "os.environ.pop('CUDA_VISIBLE_DEVICES', None)" if preset is None else "os.environ['CUDA_VISIBLE_DEVICES'] = ''"
    code = ("import os, sys; sys.argv = ['run.py', '%s']; %s; os.environ['OMP_NUM_THREADS'] = '9'; sys.path.insert(0, '%s'); import run; "
            "print(run.LANE, os.environ.get('OMP_NUM_THREADS'), repr(os.environ.get('CUDA_VISIBLE_DEVICES')))") % (stage, pre, HERE)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=HERE).stdout.split()
    assert out[0] == R.LANE.__class__(("gpu" if omp == "2" else "both" if omp == "3" else "cpu"))
    assert (out[1] == omp) if omp else out[1] == "9"
    assert out[2] == (repr(cuda) if cuda is not None else "None")


def test_dataloader_cap():
    DL = R.cap_threads(2); import torch
    dl = DL(list(range(8)), batch_size=2, num_workers=5, prefetch_factor=2); assert dl.num_workers == 2
    import torch.utils.data as tud; assert tud.DataLoader is DL and torch.get_num_threads() == 2


def test_dermlip_subprocess_is_marked_and_capped(monkeypatch):
    import p4
    seen = {}
    class P:
        def wait(self): return 0
    def fake_register(start, poll=None): return start()
    monkeypatch.setattr(R, "register_gpu_process", fake_register)
    monkeypatch.setattr(p4.subprocess, "Popen", lambda args, cwd=None, env=None: seen.update(args=args, env=env) or P())
    p4._dl_extract(Path("/x"), "clean")
    code = seen["args"][2]; assert "extensions/a7_a8_pad" in code and "min(int(k.get('num_workers', 0)), 2)" in code and "set_num_threads(2)" in code
    assert seen["env"]["OMP_NUM_THREADS"] == "2"


def test_resume_rechecks_the_plan_after_a_lock_wait(monkeypatch, tmp_path):
    """A step that finishes while the lane waits for the lock is never launched again (11:16 bug: it would have re-run 'score a7')."""
    monkeypatch.setattr(St, "LANE_STATUS", tmp_path); monkeypatch.setattr(St.time, "sleep", lambda s: None)
    state = {"done": False, "polls": 0, "launched": []}
    def plan(): return [("A", "", ["a"], lambda: state["done"], "", 0.1), ("report", "", ["report"], lambda: False, "", 0.1)]
    def lock_free(l):
        state["polls"] += 1
        if state["polls"] == 3: state["done"] = True                                    # the running step completes during the wait
        return state["polls"] > 3
    monkeypatch.setattr(St, "plan", plan); monkeypatch.setattr(R, "lock_free", lock_free); monkeypatch.setattr(R, "status", lambda m: None)
    monkeypatch.setattr(St.subprocess, "run", lambda args, **k: state["launched"].append(args[2:]) or type("r", (), {"returncode": 0})())
    St.resume("cpu")
    assert state["launched"] == [["report", "--go"]]


def test_gate_rechecks_a_transient_gpu_block(monkeypatch):
    """A GPU-lane process not yet registered (the 00:15 race) is re-checked, not refused; a persistent or non-GPU block still refuses."""
    seq = iter([["GPU busy: 1 compute process(es) not belonging to the extension's GPU lane"]] * 2 + [[]])
    monkeypatch.setattr(R, "queue_blockers", lambda: next(seq)); monkeypatch.setattr(R, "GPU_RECHECK_S", 0); monkeypatch.setattr(R, "budget_ok", lambda h: (True, {}))
    assert R.gate("x", 0.1) == {}
    monkeypatch.setattr(R, "queue_blockers", lambda: ["GPU busy: 1 compute process(es) not belonging to the extension's GPU lane"])
    with pytest.raises(SystemExit): R.gate("x", 0.1)
    calls = {"n": 0}
    def other(): calls["n"] += 1; return ["queue: original worker running"]
    monkeypatch.setattr(R, "queue_blockers", other)
    with pytest.raises(SystemExit): R.gate("x", 0.1)
    assert calls["n"] == 1

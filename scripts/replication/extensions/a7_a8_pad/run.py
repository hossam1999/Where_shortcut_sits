"""A73 am. 17 extension runner (A7 / PAD-B2 / A8).  Separate from /workspace/orch; never hooked into it.  Protocol:
docs/extensions/a7_a8_pad/PROTOCOL.md.  The default invocation is a read-only preflight + dry run and never scores.

    python run.py                      # = preflight: blockers, spend, inputs, plan (read-only)
    python run.py audit                # read-only input audit -> prints the manifest (add --write to save it)
    python run.py b2_dev --go          # PAD validation-only choices (B1 parity, B2, B3)       -> results/extensions/a7_a8_pad/choices_b2.json
    python run.py a7_dev --go          # A7 grid on training-environment validation (PAD, BCN)  -> choices_a7.json
    python run.py a8_pad_extract --go  # PAD E5 renders + PanDerm-L W features for the training originals without a disc (GPU)
    python run.py a8_dev --go          # A8 T0-T4 selection on validation (PAD, BCN)            -> choices_a8.json
    python run.py freeze --go <study>  # commit + push the study's choices; verify the remote
    python run.py score --go <study>   # one-time score (markers); refuses unfrozen / changed choices or completed markers
    python run.py report --go          # tables + plots from saved predictions only
    python run.py resume --go          # the next unfinished stage in budget order, after every check
    python run.py a7_dev --go a7_p3    # P3: A7 on corrected HAM + rebuilt CBDebug (then freeze / score a7_p3)
    python run.py a8_ham_extract --go  # P3: HAM renders + W features for the training originals without a disc (GPU)
    python run.py a8_dev --go a8_p3    # P3: A8 on HAM + CBDebug (then freeze / score a8_p3)
    python run.py p4_extract --go      # P4 renders + features (GPU), A7 timing;  p4_score --go: P4.1-P4.4 (CPU)
    python run.py registry [--write]   # every registered experiment: status, dependency, cost, resume command (read-only unless --write)
Every stage with --go first checks: the original queue is finished (orchestrators, workers, sentinels, GPU), spend + margin < cap,
and the exclusive nonblocking lock; it exits 2 with the exact blocker otherwise.  CUDA is hidden except in the feature-extraction stages."""
import os, sys
GPU_STAGES = ("a8_pad_extract", "a8_ham_extract", "p4_extract", "p4_dlm_extract")      # GPU lane: feature extraction only (author, 2026-12-18)
EXCLUSIVE_STAGES = ("p4_timing",)                                                       # needs the GPU with both lanes idle (A7 timing)
STAGE = next((a for a in sys.argv[1:] if not a.startswith("--")), "preflight")
LANE = "gpu" if STAGE in GPU_STAGES else "both" if STAGE in EXCLUSIVE_STAGES else "cpu"
GPU_LANE_THREADS = 2                                                                    # author's cap for GPU-lane jobs (CPU lane keeps ~4 of 6.7 cores)
if LANE == "gpu":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = str(GPU_LANE_THREADS)
elif LANE == "both":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "3"   # as the official cost timing
if LANE == "cpu": os.environ["CUDA_VISIBLE_DEVICES"] = ""
elif os.environ.get("CUDA_VISIBLE_DEVICES") == "": del os.environ["CUDA_VISIBLE_DEVICES"]   # inherited from a CPU-lane scheduler: GPU-lane steps see the GPU
import fcntl, hashlib, json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; sys.path.insert(0, str(HERE))
import core as X
RESX = ROOT / "results/extensions/a7_a8_pad"; PRIV = Path("/workspace/data/extensions/a7_a8_pad"); PROTO = ROOT / "docs/extensions/a7_a8_pad/PROTOCOL.md"
LOG = Path("/workspace/logs/final.log"); STATUS = ROOT / "docs/extensions/a7_a8_pad/STATUS.md"; BRANCH = "claude/festive-bohr-95evo5"
CAP, RATE, T0 = 25.0, 0.1865, 1797341493
QUEUE_PATTERNS = ("/workspace/orch/", "scripts/replication/final/", "linear_eval.py", "abl12.py", "p1pd.py", "effeat.py", "effic.py", "e8.py",
                  "cbdrerun.py", "ham16.py", "a3feat.py", "pdfeat.py", "dlsame.py", "d7.py", "ablate.py", "a3.py", "padgroup.py")
SENTINELS = ("AFTER_DONE", "LANE_G_DONE", "CBD_DONE", "HAM16_DONE", "AM12_DONE", "AM12B_DONE", "EFF_BCN_FIX_DONE", "D7_DONE", "PADSTAR_DONE")
# AM12_DONE was logged although the first BCN am. 12 run failed: completion also requires these success lines and validated outputs
REQUIRED_OK = ("abl12 bcn2 exit 0", "effic bcn2 exit 0", "effic perf2 exit 0", ("effeat cost exit 0", "effeat cost2 exit 0"), "a3 loc_ham_am16 (3) exit 0",
               "ablate ham_am16 exit 0", "a3 loc_cbdebug3 exit 0")          # a tuple = any one of (effeat cost crashed at 07:55 on an import clash; rerun as cost2)
REQUIRED_FILES = ("results/final/ablation_rows/bcn_am12.csv", "results/final/ablation_rows/pad_am12.csv", "results/final/complete_rows/loc_ham_am16.csv",
                  "results/final/ablation_rows/ham_am16.csv", "results/final/complete_rows/loc_cbdebug.csv")
# hours of machine time per stage, from observed throughput on this rental (refined in the manifest as stages run); includes reporting
EST_H = {"b2": 0.5, "a7": 1.0, "a8_pad_extract": 0.3, "a8": 4.0, "report": 0.5, "p3": 3.0, "a7_p3": 1.0, "a8_ham_extract": 1.0, "a8_p3": 4.0,
         "p4_extract": 1.5, "p4": 2.0}
# studies: dev stage, freeze, one-time score; P3 studies are separate so the P1 / P2 freezes are never touched
STUDIES = {"b2": ("pad6",), "a7": ("pad", "bcn"), "a8": ("pad", "bcn"), "a7_p3": ("ham", "cbd"), "a8_p3": ("ham", "cbd")}


# ------------------------------------------------------------------ guards
def spend(now=None): return ((now or time.time()) - T0) / 3600 * RATE


def budget_ok(stage_hours, now=None, cap=CAP, other_hours=None):
    """True if spend now + projected cost of this stage AND of the other lane's running stage (remaining estimate; summed, conservative)
    + margin max(1, 15 % of that projected cost) stays under the cap."""
    if other_hours is None: other_hours = sum(lane_remaining_hours(l, now) for l in ("cpu", "gpu") if l != LANE and LANE != "both")
    s = spend(now); c = (stage_hours + other_hours) * RATE; m = max(1.0, 0.15 * c)
    return s + c + m <= cap, {"spend": round(s, 2), "stage_cost": round(stage_hours * RATE, 2), "other_lane_cost": round(other_hours * RATE, 2), "margin": round(m, 2), "cap": cap}


# ------------------------------------------------------------------ two lanes (author, 2026-12-18): CPU lane (dev / freeze / score / report) and GPU lane (extraction only)
def lock_path(lane): return PRIV / ("run.lock" if lane == "cpu" else "run_gpu.lock")


def _alive_ext(pid):
    try: return b"a7_a8_pad/run.py" in open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError: return False


def lane_state(lane):
    """The running stage of a lane ({pid, stage, hours, t0}) or None when the lane is idle."""
    try: d = json.loads(lock_path(lane).read_text() or "{}")
    except (OSError, ValueError): return None
    return d if d.get("pid") and _alive_ext(d["pid"]) and not d.get("released") else None


def lane_remaining_hours(lane, now=None):
    d = lane_state(lane)
    return 0.0 if d is None else max(0.0, float(d.get("hours", 0)) - ((now or time.time()) - float(d.get("t0", time.time()))) / 3600)


GPU_PIDS = PRIV / "gpu_lane_host_pids.json"


def gpu_host_pids():
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True); return [x.strip() for x in r.stdout.split() if x.strip()]


def lane_gpu_pids():
    """Host PIDs of the GPU lane's own CUDA processes (nvidia-smi shows host PIDs, not container PIDs), only while the lane runs."""
    st = lane_state("gpu")                                                              # the A7 timing ('both') holds the GPU lock too
    if st is None or not GPU_PIDS.exists(): return set()
    d = json.loads(GPU_PIDS.read_text()); return set(map(str, d.get("host_pids", []))) if d.get("lane_pid") == st.get("pid") else set()


def register_gpu_process(start_fn, poll=None):
    """Record the host PID(s) that appear on the GPU when this lane starts a CUDA context (the gate made sure no other GPU process ran)."""
    before = set(gpu_host_pids()); res = start_fn(); new = set()
    for _ in range(60):
        new = set(gpu_host_pids()) - before
        if new or (poll is not None and poll() is not None): break
        time.sleep(1)
    d = json.loads(GPU_PIDS.read_text()) if GPU_PIDS.exists() else {}
    if d.get("lane_pid") != os.getpid(): d = {"lane_pid": os.getpid(), "host_pids": []}
    d["host_pids"] = sorted(set(d["host_pids"]) | new); GPU_PIDS.parent.mkdir(parents=True, exist_ok=True); GPU_PIDS.write_text(json.dumps(d)); return res


def gpu_lane_start():
    """GPU-lane process setup: 2 torch threads, DataLoader workers capped at 2, own CUDA context registered."""
    import torch
    cap_threads(); register_gpu_process(lambda: torch.zeros(1, device="cuda"))


def cap_threads(n=GPU_LANE_THREADS):
    """torch intra-op threads = n; every DataLoader created afterwards gets at most n workers (pdfeat / v8feats look it up at call time)."""
    import torch, torch.utils.data as tud
    torch.set_num_threads(n)
    if not getattr(tud.DataLoader, "_lane_capped", False):
        class Capped(tud.DataLoader):
            _lane_capped = True
            def __init__(self, *a, **k):
                k["num_workers"] = min(int(k.get("num_workers", 0)), n)
                if k["num_workers"] == 0: k.pop("prefetch_factor", None)
                super().__init__(*a, **k)
        tud.DataLoader = Capped
    return tud.DataLoader


def manifest_add(entry):
    """GPU-lane manifest (aggregate, committed): what was extracted, file sizes and sha1, render-audit hashes."""
    f = RESX / "gpu_lane_manifest.json"; m = json.loads(f.read_text()) if f.exists() else []
    m.append({**entry, "t": time.strftime("%F %H:%M UTC", time.gmtime())}); RESX.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(m, indent=1))


def file_hashes(paths):
    out = {}
    for p in paths:
        p = Path(p); h = hashlib.sha1()
        with open(p, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""): h.update(blk)
        out[p.name] = {"bytes": p.stat().st_size, "sha1": h.hexdigest()}
    return out


def _cwd(pid):
    """Current and launch directory of a process (orchestrators cd into the main checkout after starting in /workspace/orch)."""
    out = []
    try: out.append(os.readlink(f"/proc/{pid}/cwd"))
    except OSError: pass
    try: out += [e[4:].decode() for e in open(f"/proc/{pid}/environ", "rb").read().split(b"\0") if e.startswith(b"PWD=")]
    except OSError: pass
    return " ".join(out)


def queue_blockers(ps_text=None, log_text=None, gpu_apps=None, me=os.getpid(), files_root="/workspace/Where_shortcut_sits", cwd_of=_cwd, lane_pids=None):
    """Reasons the original program is not verifiably finished (empty list = finished)."""
    out = []
    if ps_text is None: ps_text = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
    for line in ps_text.splitlines():
        pid, _, args = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) == me or "extensions/a7_a8_pad" in args or "shell-snapshots" in args: continue   # own runner; agent tool shells (their real children are listed themselves)
        if any(p in args for p in QUEUE_PATTERNS) and ("python" in args or "bash" in args): out.append(f"worker running: {pid} {args[:90]}")
        elif "bash" in args and ".sh" in args and any(d in cwd_of(int(pid)) for d in ("/workspace/orch", "/workspace/Where_shortcut_sits")): out.append(f"orchestrator running: {pid} {args[:90]}")   # started as ./x.sh
    if log_text is None: log_text = LOG.read_text() if LOG.exists() else ""
    for s in SENTINELS:
        if s not in log_text: out.append(f"sentinel missing in {LOG}: {s}")
    for s in REQUIRED_OK:
        alt = s if isinstance(s, tuple) else (s,)
        if not any(x in log_text for x in alt): out.append(f"success line missing in {LOG}: {' or '.join(alt)}")
    if "COSTFIX_START" in log_text and "COSTFIX_DONE" not in log_text: out.append("final-lane rerun (fixcost.sh) not finished")
    if "AM12B_DONE" in log_text and "abl12 bcn2 exit 0" not in log_text: out.append("BCN am. 12 rerun did not succeed")
    for f in REQUIRED_FILES:
        p = Path(files_root) / f
        if not p.exists() or p.stat().st_size == 0: out.append(f"validated output missing: {f}")
    if "effeat cost" in log_text and "LANE_G_DONE" not in log_text: out.append("exclusive cost timing not finished")
    if gpu_apps is None: gpu_apps = gpu_host_pids()
    if lane_pids is None: lane_pids = lane_gpu_pids()
    other = [p for p in gpu_apps if str(p) not in set(map(str, lane_pids))]           # only the extension's own GPU-lane process is ignored
    if other: out.append(f"GPU busy: {len(other)} compute process(es) not belonging to the extension's GPU lane")
    return out


_GATED = {"stage": STAGE, "hours": 0.0}


class Lock:
    """Nonblocking exclusive lock of this process's lane (cpu: run.lock, as registered; gpu: run_gpu.lock; 'both' takes the two, for the
    A7 timing).  The lock file records {pid, stage, hours, t0} for the other lane's budget gate."""
    def __init__(self, path=None, lane=None):
        self.lanes = ["cpu", "gpu"] if (lane or LANE) == "both" else [lane or LANE]; self.paths = [Path(path)] if path else [lock_path(l) for l in self.lanes]; self.fs = []
    def __enter__(self):
        for p in self.paths:
            p.parent.mkdir(parents=True, exist_ok=True); f = open(p, "a+")
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close(); self.__exit__(); raise SystemExit("blocked: another extension run holds the lock " + str(p))
            f.seek(0); f.truncate(); f.write(json.dumps({"pid": os.getpid(), "stage": _GATED["stage"], "hours": _GATED["hours"], "t0": time.time(),
                                                         "started": time.strftime('%F %H:%M:%S UTC', time.gmtime())})); f.flush(); self.fs.append(f)
        return self
    def __exit__(self, *a):
        for f in self.fs:
            f.seek(0); f.truncate(); f.write(json.dumps({"released": True, "pid": os.getpid()})); f.flush(); fcntl.flock(f, fcntl.LOCK_UN); f.close()
        self.fs = []


def lock_free(lane):
    """True if no process holds the lane's lock (probe without keeping it)."""
    p = lock_path(lane)
    if not p.exists(): return True
    with open(p, "a+") as f:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return False
        fcntl.flock(f, fcntl.LOCK_UN); return True


def proto_hash(): return hashlib.sha1(PROTO.read_bytes()).hexdigest() if PROTO.exists() else "missing"


def marker_key(study, dataset, split, arm, config):
    return hashlib.sha1(json.dumps([proto_hash(), study, dataset, split, arm, config], sort_keys=True, default=str).encode()).hexdigest()[:20]


class Marker:
    """Atomic one-time score marker: start record (O_EXCL) before evaluation, done record after; never deleted.  A start without done is
    an interrupted run: resumable only with the identical key (same inputs / frozen config)."""
    def __init__(self, key, root=None): self.dir = Path(root or PRIV / "markers"); self.start, self.done = self.dir / f"{key}.started", self.dir / f"{key}.done"
    def state(self): return "done" if self.done.exists() else "interrupted" if self.start.exists() else "new"
    def begin(self, meta):
        if self.done.exists(): raise SystemExit(f"refused: score already completed ({self.done})")
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.start.exists(): return "resume"
        fd = os.open(self.start, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, json.dumps({**meta, "t": time.strftime("%F %H:%M:%S UTC", time.gmtime())}).encode()); os.close(fd); return "new"
    def finish(self, meta):
        fd = os.open(self.done, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, json.dumps({**meta, "t": time.strftime("%F %H:%M:%S UTC", time.gmtime())}).encode()); os.close(fd)


class Checkpoints:
    """Verified per-unit score checkpoints, PRIV/checkpoints/<study>/<dataset>__<split>__<position>__<arm>.{npz,json} (private).
    meta holds the protocol hash, the frozen-configuration hash, the input-feature hash and the split hash of the unit.  A stored unit is
    reused only if its meta equals the current meta exactly and its array file still has the recorded sha1; any mismatch refuses (an
    interrupted score is never recomputed for a completed unit, and a unit is never reused with different inputs).  Writes are atomic
    (temporary file + rename; the json record is written last and is the commit point)."""
    def __init__(self, study, root=None): self.dir = Path(root or PRIV / "checkpoints") / study; self.reused = []; self.computed = []

    def _p(self, unit):
        n = "__".join(str(u).replace("/", "_") for u in unit); return self.dir / f"{n}.npz", self.dir / f"{n}.json"

    @staticmethod
    def _norm(meta): return json.loads(json.dumps(meta, sort_keys=True, default=str))

    def get(self, unit, meta):
        a, j = self._p(unit)
        if not j.exists(): return None
        rec = json.load(open(j))
        if rec["meta"] != self._norm(meta):
            diff = sorted(k for k in set(rec["meta"]) | set(self._norm(meta)) if rec["meta"].get(k) != self._norm(meta).get(k))
            raise SystemExit(f"refused: checkpoint {j.name} was made with different inputs ({', '.join(diff)})")
        if not a.exists() or _sha(a) != rec["sha1"]: raise SystemExit(f"refused: checkpoint {a.name} is missing or corrupted")
        with np.load(a, allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
        return arrays, rec.get("info", {})

    def put(self, unit, meta, arrays, info=None):
        self.dir.mkdir(parents=True, exist_ok=True); a, j = self._p(unit); tmp = a.with_name(a.stem + ".tmp.npz")
        np.savez(tmp, **arrays); os.replace(tmp, a)
        rec = {"unit": [str(u) for u in unit], "meta": self._norm(meta), "sha1": _sha(a), "info": self._norm(info or {}), "t": time.strftime("%F %H:%M:%S UTC", time.gmtime())}
        tj = j.with_name(j.stem + ".tmp.json"); json.dump(rec, open(tj, "w"), indent=1); os.replace(tj, j)

    def run(self, unit, meta, fn):
        """(arrays, info) from a verified checkpoint, else from fn() (then stored)."""
        r = self.get(unit, meta)
        if r is not None: self.reused.append(unit); return r
        arrays, info = fn(); self.put(unit, meta, arrays, info); self.computed.append(unit); return arrays, info


def frozen(study):
    """Choices file of a study, if committed and visible on the remote branch; else None."""
    f = RESX / f"choices_{study}.json"
    if not f.exists(): return None
    rel = str(f.relative_to(ROOT)); c = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", rel], capture_output=True, text=True).stdout.strip()
    if not c: return None
    subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin", BRANCH], capture_output=True)
    ok = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", c, f"origin/{BRANCH}"]).returncode == 0
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", rel], capture_output=True, text=True).stdout.strip()
    return json.load(open(f)) if ok and not dirty else None


def status(msg):
    with open(STATUS, "a") as f: f.write(f"- {time.strftime('%F %H:%M', time.gmtime())} — {msg}\n")


GPU_RECHECK_N, GPU_RECHECK_S = 12, 10


def gate(stage, hours):
    _GATED.update(stage=stage, hours=float(hours))
    b = queue_blockers()
    for _ in range(GPU_RECHECK_N):          # a GPU-lane CUDA process registers itself within ~60 s of starting (register_gpu_process): a block that is
        if not b or not all(str(x).startswith("GPU busy") for x in b): break          # only "GPU busy" is re-checked for up to 2 min (2026-12-19 00:15 race)
        time.sleep(GPU_RECHECK_S); b = queue_blockers()
    if b: print("BLOCKED", stage, *b, sep="\n  "); sys.exit(2)
    ok, info = budget_ok(hours)
    if not ok: print("BLOCKED", stage, "budget", info); sys.exit(2)
    return info


def _sha(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ stages
def preflight():
    b = queue_blockers(); s = spend()
    print("A73 am. 17 extension preflight (read-only)", time.strftime("%F %H:%M UTC", time.gmtime()))
    print("spend US$", round(s, 2), "of", CAP, "| remaining", round(CAP - s, 2))
    print("original queue:", "FINISHED" if not b else "ACTIVE"); [print("  -", x) for x in b[:12]]
    for st, h in EST_H.items(): print(f"  stage {st:15s} est {h:.1f} h  US${h * RATE:.2f}  budget_ok={budget_ok(h)[0]}")
    for st in ("b2", "a7", "a8"): print(f"  choices_{st}: {'frozen on remote' if frozen(st) else 'not frozen'}")
    print("next:", "wait (queue active)" if b else "b2_dev / a7_dev")


def audit(write=False):
    inputs = {"pad_e5_table": "/workspace/data/final/loc/table_e5.csv", "p27_place": "/workspace/data/p27_padufes/place.pkl", "p27_masks": "/workspace/data/p27_padufes/masks224.npy",
              "bcn_disc_table": "/workspace/data/v7l_p1/disc_table.csv", "bcn_masks": "/workspace/data/p26_panderm/masks224.npz",
              "padgroup_scores": str(ROOT / "results/final/padgroup_vfimgpd_scores.csv.gz"), "padgroup_choices": str(ROOT / "results/final/padgroup_vfimgpd.json"),
              "la_star": str(ROOT / "results/final/padgroup_la_star.csv"), "la_star_tau": str(ROOT / "results/final/padgroup_la_star_tau.json"),
              "abl_pad": str(ROOT / "results/final/ablation_rows/pad.csv"), "abl_bcn": str(ROOT / "results/final/ablation_rows/bcn.csv"),
              "ham_am16_rows": str(ROOT / "results/final/complete_rows/loc_ham_am16.csv"), "ham_am16_scores": str(ROOT / "results/final/ablation_ham_am16_scores.csv.gz"),
              "cbd_check": str(ROOT / "results/final/cbd_am16_check.json"), "ham_check": str(ROOT / "results/final/ham_am16_check.json")}
    for s in ("padloc_clean", "padloc_inside", "padloc_outside", "bcn", "bcnloc_inside", "bcnloc_outside", "pad"): inputs[f"pd_{s}"] = f"/workspace/data/final/pd/{s}.npz"
    for k in range(5):
        for f in ("panderm", "DermLIP_ViT-B-16", "DermLIP_PanDerm-B"): inputs[f"valtest_{f}_{k}"] = f"/workspace/data/final/padgroup/{f}_fold{k}_valtest.csv"
    man = {"protocol_sha1": proto_hash(), "inputs": {k: {"path": p, "exists": Path(p).exists(), "sha1": _sha(p) if Path(p).exists() and Path(p).stat().st_size < 3e9 else None} for k, p in inputs.items()},
           "coverage": {"pad_e5_disc_W": "1,073 of 2,166 (disc-present only); 772 training originals need renders", "bcn_disc_W": "12,131 feasible, complete"},
           "missing_reference_predictions": {"PAD/BCN A1-A6": "never saved -> declared locked-setting control refits", "HAM A2/A5": "not saved; not refitted (am. 16 restriction)"}}
    print(json.dumps({k: v for k, v in man.items() if k != "inputs"}, indent=1)); print({k: v["exists"] for k, v in man["inputs"].items()})
    if write: RESX.mkdir(parents=True, exist_ok=True); json.dump(man, open(RESX / "manifest.json", "w"), indent=1)
    return man


def b2_dev():
    gate("b2", EST_H["b2"]); import data as Dt
    if frozen("b2"): sys.exit("refused: choices_b2 already frozen")
    with Lock():
        P = Dt.pad_sixclass(); y, g = P["y"], P["g"]; import d7
        tau_ref = {(r["fold"], r["method"]): r["tau"] for r in json.load(open(ROOT / "results/final/padgroup_la_star_tau.json"))}; out = []
        for F in P["folds"]:
            assert F["refit_max_abs_dev"] < 1e-8, ("vF-img-PD refit != saved", F["k"])
            yv, gv = y[F["va"]], g[F["va"]]; assert not (set(gv) & set(g[F["te"]])) and not (set(gv) & set(g[F["tr"]]))
            for m, Pv in F["val"].items():
                t1, sc1 = d7.choose_tau(yv, Pv, F["prior"]); assert t1 == tau_ref[(F["k"], m + "-LA")], ("B1 parity", F["k"], m, t1)
                b2 = X.b2_fit(yv, Pv, gv, F["prior"]); b3 = X.b3_fit(yv, Pv, F["prior"])
                out.append({"fold": F["k"], "method": m, "prior": F["prior"].tolist(), "B1": {"tau": t1, "val": sc1}, "B2": b2, "B3": b3,
                            "val_support": np.bincount(yv, minlength=6).tolist(), "val_patients": int(len(set(gv)))})
                print("b2", F["k"], m, "tau1", t1, "B2", b2.get("rule"), b2.get("rho"), b2.get("tau"), b2.get("delta"), flush=True)
        RESX.mkdir(parents=True, exist_ok=True)
        json.dump({"study": "b2", "protocol_sha1": proto_hash(), "fold_sha1": P["sha"], "classes": P["classes"], "choices": out}, open(RESX / "choices_b2.json", "w"), indent=1, default=float)
        status("PAD B2 development choices written (validation rows only; B1 parity with am. 15 verified for 4 methods x 5 folds). Not yet frozen.")


def a7_dev(study="a7"):
    """A7 development (validation only): study 'a7' = PAD E5 + BCN E2 (P1); 'a7_p3' = corrected HAM + rebuilt CBDebug (P3)."""
    assert study in ("a7", "a7_p3"), study
    gate(study, EST_H[study]); import data as Dt
    if frozen(study): sys.exit(f"refused: choices_{study} already frozen")
    with Lock():
        VFm = Dt.cpu_leace(); from probe import BlockProbe; out = []
        for ds in STUDIES[study]:
            D, meta = Dt.LOC[ds]()
            for v in ("inside", "outside"):
                l1, _ = Dt.locked(ds, "A1", v)
                for s, S in enumerate(D[v]):
                    B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr, va = ix["train"], ix["val"]; At = A[tr]
                    sc, fails, msg = {}, {}, {}
                    for a in VFm.ALPHAS:
                        for c in VFm.CS:
                            m = X.A7(a, c, True, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], At)
                            sc[(a, c)] = VFm.score("auroc", yy[va], m.predict_proba([b[va] for b in B])); mf = X.material_failure(m); msg[(a, c)] = X.fit_message(m)
                            if mf: fails[(a, c)] = mf; print("material failure (never chosen)", ds, v, S["split"], a, c, mf, flush=True)
                    k, st, guard = X.guarded_select(sc, fails)           # author's grid-failure rule (smaller alpha, then smaller C on ties)
                    rep = {"n_tried": len(sc), "n_failed_candidates": len(fails), "guard_fired": guard, "status": st,
                           "failed": [{"alpha": a_, "C": c_, "reason": r, "message": msg[(a_, c_)]["message"]} for (a_, c_), r in fails.items()]}
                    if k is None:
                        out.append({"dataset": ds, "position": v, "split": S["split"], "A7": None, "A7@A1": {"alpha": l1[s][0], "C": l1[s][1]}, "A7_status": rep,
                                    "val_auroc": {f"{q[0]}|{q[1]}": x for q, x in sc.items()}}); print("a7", ds, v, S["split"], st, flush=True); continue
                    a, c = k
                    mb = X.A7(a, c, True, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], At); used = mb.used; conv = X.fit_message(mb)
                    import ablate                                     # real-data identity: A7 without erasure == ablate.Arm("A1") (validation rows)
                    pa = X.A7(l1[s][0], l1[s][1], False, VFm.eligible, VFm.leace_map, BlockProbe).fit([b[tr] for b in B], yy[tr], At).predict_proba([b[va] for b in B])
                    pb = ablate.Arm("A1", l1[s][0], l1[s][1]).fit([b[tr] for b in B], yy[tr], At).predict_proba([b[va] for b in B])
                    assert np.abs(pa - pb).max() < 1e-10, ("A7(no erasure) != A1", ds, v, s)
                    sup = {j: {"train_with": int(At[:, j].sum()), "eligible": j in used} for j in range(At.shape[1])}
                    out.append({"dataset": ds, "position": v, "split": S["split"], "A7": {"alpha": a, "C": c}, "A7@A1": {"alpha": l1[s][0], "C": l1[s][1]},
                                "val_auroc": {f"{q[0]}|{q[1]}": x for q, x in sc.items()}, "flags_used": used, "flag_support": sup, "selected_fit": conv, "A7_status": rep})
                    print("a7", ds, v, S["split"], a, c, "flags", used, flush=True)
        RESX.mkdir(parents=True, exist_ok=True); json.dump({"study": study, "protocol_sha1": proto_hash(), "choices": out}, open(RESX / f"choices_{study}.json", "w"), indent=1, default=str)
        import stages; stages.grid_report(study, out)
        status(f"{study} development choices written (training-environment validation AUROC only; author's grid-failure rule incl. the more-than-half guard; "
               f"{study}_grid_report.csv; datasets {', '.join(STUDIES[study])}). Not yet frozen.")


def freeze(study):
    f = RESX / f"choices_{study}.json"; assert f.exists(), f"no choices for {study}"
    c = json.load(open(f)); assert c["protocol_sha1"] == proto_hash(), "protocol changed since the choices were made"
    status(f"FREEZE {study}: choices_{study}.json committed before any {study} test evaluation (sha1 {_sha(f)}).")
    r = subprocess.run([str(HERE / "push.sh"), f"A73 am. 17: freeze {study} choices (before any score)", str(f.relative_to(ROOT)), str(STATUS.relative_to(ROOT))], cwd=ROOT)
    assert r.returncode == 0 and frozen(study), "freeze not visible on the remote"; print("FROZEN", study)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; go = "--go" in sys.argv
    cmd = a[0] if a else "preflight"
    if cmd in ("preflight",): preflight()
    elif cmd == "audit": audit("--write" in sys.argv)
    elif cmd == "registry": import stages; stages.registry("--write" in sys.argv)
    elif not go: print("dry run:", cmd, "(add --go to execute after the checks)"); preflight()
    elif cmd == "b2_dev": b2_dev()
    elif cmd == "a7_dev": a7_dev(*(a[1:] or ["a7"]))
    elif cmd == "freeze": freeze(a[1])
    elif cmd in ("score", "a8_pad_extract", "a8_ham_extract", "a8_dev", "report", "resume"):
        import stages; getattr(stages, cmd)(*a[1:])
    elif cmd in ("p4_extract", "p4_score", "p4_dlm_extract", "p4_dlm_score", "p4_timing"):
        import p4; getattr(p4, cmd)(*a[1:])
    else: sys.exit(f"unknown stage {cmd}")

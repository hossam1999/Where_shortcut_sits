"""Machine 5, P9 SilverLining (A57, A59, A60): the GPU queue for the reproduction configurations, in A59's order.

Configurations (clones under /workspace/third_party; checkpoint root per configuration and seed, because their cleaned-data paths
contain neither the seed nor the patch size):
  rd   released defaults (A57 item 1): clone `silverlining` = their code + port.patch ONLY; no hyperparameter on the command line
       (patch 7, K 1/128 / 1/128, alpha 0.5, 15 epochs, batch 64 = their defaults)           root /workspace/runs/rd/s<seed>/
  a49  released algorithm, paper settings (A49): + paper_settings.patch (patch 14); 20 epochs, K 1/128 / 1/256, alpha 0.95
                                                                                                root /workspace/runs/slvr/s<seed>/
  a52  paper-version cleaning (A52): a49 + paper_cleaning.patch, SLVR_PAPER_CLEAN=1; the spatial / spectral debiasers are the a49
       runs' trained ones (best.pth copied, as machine 3's queue); the Both variant's spatial debiaser is trained on the
       paper-cleaned spectral data                                                              root /workspace/runs/slvr_a52/s<seed>/
Only engineering options are added: --num_workers (DataLoader workers; A60 speed rule) and --disable_tqdm True (logging).

Futility (A59): after the first seed (10) of a configuration's gated variant in a setting, counter-shortcut-half AUROC more than
0.25 below the published value -> "failed by futility after 1 seed"; the remaining seeds of that configuration in that setting are
skipped. Budget (A60): a step list starts only if spend + its projected cost + the protected reserve <= US$15.
Crash (A60 (4)): one restart of the failed step from the start; a second failure = "failed (crash)"; the queue continues.

    nohup .venv/bin/python scripts/replication/m5_p9_queue.py <item> > /workspace/logs/p9m5/queue_<item>.log 2>&1 &
State: /workspace/logs/p9m5/steps.jsonl (one line per finished step: tag, seconds, status), decisions.jsonl.
"""
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

L = Path("/workspace/logs/p9m5"); L.mkdir(parents=True, exist_ok=True)
PY = "/workspace/envs/silverlining/bin/python"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
TP = Path("/workspace/third_party")
NPZ = "/workspace/data/medmnist/pneumoniamnist_224.npz"
CENT = "/workspace/data/replication/silverlining/loc_centroids.npz"
START = 1796085445.88   # instance start (vast start_date), 2026-12-01 00:37:25 UTC
RATE = 0.5781513        # US$/h (dph_total); bandwidth added from vastai at report time (US$0.0039/GB)
CAP = 15.0
WORKERS = "16"
PUBLISHED = {"pnu_spatial": 0.93, "pnu_spectral": 0.97, "pnu_both": 0.94}
GATED = {"pnu_spatial": "spatial", "pnu_spectral": "spectral", "pnu_both": "spectral_then_spatial"}
A49ARGS = ["--num_epochs", "20", "--k_spatial", "1/128", "--k_spectral", "1/256", "--alpha", "0.95"]
CFG = {"rd": dict(clone=TP / "silverlining", root="/workspace/runs/rd", args=[], env={}),
       "a49": dict(clone=TP / "silverlining_a49", root="/workspace/runs/slvr", args=A49ARGS, env={}),
       "a52": dict(clone=TP / "silverlining_a52", root="/workspace/runs/slvr_a52", args=A49ARGS, env={"SLVR_PAPER_CLEAN": "1"}),
       "loc": dict(clone=TP / "silverlining_loc", root="/workspace/runs/slvr_loc", args=A49ARGS, env={}),
       "rdloc": dict(clone=TP / "silverlining_rd_loc", root="/workspace/runs/rd_loc", args=[], env={})}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())


def spend():
    return (time.time() - START) / 3600 * RATE


def log(*a):
    print(now(), *a, flush=True)


def decide(**kw):
    kw["utc"] = now(); kw["spend_usd"] = round(spend(), 3)
    with open(L / "decisions.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
    log("DECISION", kw)


def step(cfg, setting, seed, algo, task):
    c = CFG[cfg]; tag = f"{cfg}_{setting}_{seed}_{algo}_{task}"
    if (L / f"{tag}.done").exists():
        return True
    root = f"{c['root']}/s{seed}/"; os.makedirs(root, exist_ok=True)
    env = dict(os.environ, SLVR_PNU_DIR=NPZ, SLVR_CHKPT_PATH=root, SLVR_LOC_CENTROIDS=CENT, **c["env"])
    cmd = [PY, "train.py", "--dataset", setting, "--seed", str(seed), "--algo", algo, "--task", task, *c["args"],
           "--disable_tqdm", "True", "--num_workers", WORKERS]
    for attempt in (1, 2):
        log("START", tag, "attempt", attempt, " ".join(cmd[1:]))
        t0 = time.time()
        with open(L / f"{tag}.log", "w") as f:
            rc = subprocess.call(cmd, cwd=c["clone"], env=env, stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        st = "done" if rc == 0 else "crash"
        with open(L / "steps.jsonl", "a") as f:
            f.write(json.dumps({"tag": tag, "cfg": cfg, "setting": setting, "seed": seed, "algo": algo, "task": task,
                                "attempt": attempt, "status": st, "seconds": round(dt, 1), "end_utc": now()}) + "\n")
        if rc == 0:
            (L / f"{tag}.done").touch(); log("DONE", tag, f"{dt / 60:.1f} min"); return True
        log("CRASH", tag, "rc", rc); shutil.move(L / f"{tag}.log", L / f"{tag}.crash{attempt}.log")
        if "out of memory" in (L / f"{tag}.crash{attempt}.log").read_text(errors="ignore").lower():
            decide(event="blocked (memory)", tag=tag, rule="A60 (2)"); return False
    decide(event="failed (crash)", tag=tag, rule="A60 (4)"); return False


def copy_db(setting, seed, v):
    """A52: reuse the a49 debiaser (training identical; only the cleaning differs)."""
    d = f"{setting}_slvr_{v}_db_{seed}"
    src, dst = f"{CFG['a49']['root']}/s{seed}/{d}/best.pth", f"{CFG['a52']['root']}/s{seed}/{d}/best.pth"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy(src, dst)


def variant(cfg, setting, seed, v):
    """One SilverLining variant: debiaser(s) -> clean -> ERM on cleaned data (test and test_counter scored once by their code)."""
    if cfg == "a52":
        if v in ("spectral", "spectral_then_spatial"):
            if not variant_db("a49", setting, seed, "spectral"):
                return False
            copy_db(setting, seed, "spectral")
            if not step("a52", setting, seed, "slvr_spectral_db", "clean_dls"):
                return False
            if v == "spectral":
                return step("a52", setting, seed, "slvr_spectral_erm", "train")
            return (step("a52", setting, seed, "slvr_spectral_then_spatial_db", "train") and
                    step("a52", setting, seed, "slvr_spectral_then_spatial_db", "clean_dls") and
                    step("a52", setting, seed, "slvr_spectral_then_spatial_erm", "train"))
        if not variant_db("a49", setting, seed, "spatial"):
            return False
        copy_db(setting, seed, "spatial")
        return step("a52", setting, seed, "slvr_spatial_db", "clean_dls") and step("a52", setting, seed, "slvr_spatial_erm", "train")
    if v == "spectral_then_spatial" and not (variant_db(cfg, setting, seed, "spectral") and
                                              step(cfg, setting, seed, "slvr_spectral_db", "clean_dls")):
        return False
    return (variant_db(cfg, setting, seed, v) and step(cfg, setting, seed, f"slvr_{v}_db", "clean_dls") and
            step(cfg, setting, seed, f"slvr_{v}_erm", "train"))


def variant_db(cfg, setting, seed, v):
    return step(cfg, setting, seed, f"slvr_{v}_db", "train")


def run_dir(cfg, setting, seed, v):
    pat = f"{CFG[cfg]['root']}/s{seed}/{setting}_{'erm' if v == 'erm' else f'slvr_{v}_erm'}_{seed}" + ("" if v == "erm" else "_k*")
    d = glob.glob(pat)
    return Path(d[0]) if len(d) == 1 else None


def counter_auc(cfg, setting, seed, v):
    from sklearn.metrics import roc_auc_score
    d = run_dir(cfg, setting, seed, v)
    if d is None or not (d / "test_counter.npz").exists():
        return None
    z = np.load(d / "test_counter.npz", allow_pickle=True)
    s = z["op"][:, 1].astype(float) - z["op"][:, 0].astype(float); y, b = z["y_r"].astype(int), z["y_b"].astype(int)
    return float(roc_auc_score(y[b != 0], s[b != 0]))


def steps_seconds(prefix_cfg, v):
    """Measured seconds of one full variant run of a configuration (sum of its finished steps for one seed), or None."""
    rows = [json.loads(x) for x in open(L / "steps.jsonl")] if (L / "steps.jsonl").exists() else []
    by = {}
    for r in rows:
        if r["cfg"] == prefix_cfg and r["status"] == "done":
            by.setdefault((r["setting"], r["seed"]), {})[r["algo"] + "/" + r["task"]] = r["seconds"]
    need = {"spatial": ["slvr_spatial_db/train", "slvr_spatial_db/clean_dls", "slvr_spatial_erm/train"],
            "spectral": ["slvr_spectral_db/train", "slvr_spectral_db/clean_dls", "slvr_spectral_erm/train"],
            "spectral_then_spatial": ["slvr_spectral_db/train", "slvr_spectral_db/clean_dls", "slvr_spectral_then_spatial_db/train",
                                      "slvr_spectral_then_spatial_db/clean_dls", "slvr_spectral_then_spatial_erm/train"]}[v]
    best = [sum(d[k] for k in need) for d in by.values() if all(k in d for k in need)]
    return float(np.mean(best)) if best else None


def reserve():
    """Projected cost (US$) of the protected work not yet done (A60): written by hand into reserve.json and updated in STATUS."""
    try:
        return float(json.loads((L / "reserve.json").read_text())["usd"])
    except Exception:
        return 3.0


def affordable(label, est_s):
    est = (est_s or 0) / 3600 * RATE
    ok = spend() + est + reserve() <= CAP
    if not ok:
        decide(event="skipped (budget, A60)", run=label, spend=round(spend(), 3), projected=round(est, 3), reserve=reserve())
    return ok


def item(cfg, settings, variants_after, gated_only=False):
    """A59 order inside one configuration: seed 10 of the gated variant per setting, futility; then seeds 11, 12 of the gated
    variant of surviving settings; then the other variants (seeds 10-12) of surviving settings."""
    survive = []
    for st in settings:
        v = GATED[st]; est = steps_seconds(cfg, v)
        if not affordable(f"{cfg} {st} {v} seed 10", est):
            continue
        ok = variant(cfg, st, 10, v); a = counter_auc(cfg, st, 10, v)
        if not ok or a is None:
            decide(event="no score", cfg=cfg, setting=st, variant=v, seed=10); continue
        fut = a < PUBLISHED[st] - 0.25
        decide(event="futility check", cfg=cfg, setting=st, variant=v, seed=10, counter_auc=round(a, 4), published=PUBLISHED[st],
               threshold=PUBLISHED[st] - 0.25, result="failed by futility after 1 seed" if fut else "continues")
        if not fut:
            survive.append(st)
    for st in survive:
        v = GATED[st]
        for seed in (11, 12):
            if affordable(f"{cfg} {st} {v} seed {seed}", steps_seconds(cfg, v)):
                variant(cfg, st, seed, v)
    if not gated_only:
        for st in survive:
            for v in [x for x in ("spatial", "spectral", "spectral_then_spatial") if x != GATED[st]]:
                for seed in (10, 11, 12):
                    if affordable(f"{cfg} {st} {v} seed {seed}", steps_seconds(cfg, v) or steps_seconds(cfg, GATED[st])):
                        variant(cfg, st, seed, v)
    decide(event="item finished", cfg=cfg, survivors=survive)
    return survive


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "item6":       # released defaults, all three settings
        item("rd", ["pnu_spatial", "pnu_spectral", "pnu_both"], True)
    elif what == "item8":     # A52 paper version: pnu_spatial not run (A59)
        item("a52", ["pnu_spectral", "pnu_both"], True)
    elif what == "item9":     # A49 pnu_both seed 10 only (gated variant Both), futility; no further A49 seeds unless it survives
        item("a49", ["pnu_both"], True, gated_only=False)
    elif what == "step":      # one step by hand: step <cfg> <setting> <seed> <algo> <task>
        step(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif what == "variant":   # variant <cfg> <setting> <seed> <v>
        variant(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    log("QUEUE_END", what)

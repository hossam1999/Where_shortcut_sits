"""Addendum A1-d to MILK-T4-20261220-v1: transfer of T4-9-Z (T4Z-20261220-v1 passed) to the registered T4-11 design.
Only the input changes: the four PanDerm-L whole-image blocks + the PanDerm-L ring-zoom view (CLS || mean of the last four blocks,
D4 mean; armv7.ring_zoom crop from the MILK masks224 lesion mask), as two more blocks; disc renders zoomed with the same crop rule.
Everything else is milk.py / milk_a1.py (grid, folds, LEACE, flags, selection, lesion averaging, encoding, bootstrap, report).
    featz | dev --fold f | select | report | final | predict --seal S          (outputs in milk10k_v1/route_z/)
"""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/milk10k_v1"); import milk_a1 as A1; M = A1.M
END_Z = None                                     # set only after the author authorizes a later deadline (dated amendment)
if END_Z: M.END = END_Z
BASE = M.OUT; OUT_Z = BASE / "route_z"; PD = BASE / "pd"
M.STAGE_H.update({"featz": 1.0})


def featz():
    M.guard("featz", 2.5); OUT_Z.mkdir(exist_ok=True, mode=0o700)
    with open(OUT_Z / "featz.started.json", "x") as fh: json.dump({"t": time.strftime("%F %T", time.gmtime())}, fh)
    import torch
    sys.path[:0] = [str(M.ROOT / "scripts/replication/arm_v3"), str(M.ROOT / "scripts/replication/p27_padufes"), str(M.ROOT / "src")]
    import armv3, armv7, evaluate as P27
    from PIL import Image
    d = pd.read_csv(BASE / "table.csv"); place = pd.read_pickle(BASE / "place.pkl"); fm = dict(zip(d.key, d.file))
    z = np.load(BASE / "masks224.npz"); Mk = dict(zip(z["keys"].astype(str), range(len(z["keys"])))); MM = z["M"]
    need = d[(d.part == "train") & d.feasible].key.tolist()
    class DS(torch.utils.data.Dataset):
        def __init__(s, keys, v, tf): s.k, s.v, s.tf = keys, v, tf
        def __len__(s): return len(s.k)
        def __getitem__(s, i):
            n = s.k[i]; a = np.asarray(Image.open(fm[n]).convert("RGB"))
            if s.v: a = P27.render(a, place[n][s.v])
            return s.tf(armv7.ring_zoom(a, MM[Mk[n]]))
    m, tf = armv3._encoder()
    for name, keys, v in (("milk_zoom_clean", d.key.tolist(), None), ("milk_zoom_inside", need, "inside"), ("milk_zoom_outside", need, "outside")):
        if (PD / f"{name}.npz").exists(): print("exists", name); continue
        dl = torch.utils.data.DataLoader(DS(keys, v, tf), batch_size=64, num_workers=5, pin_memory=True, prefetch_factor=4); F = []; t0 = time.time()
        with torch.inference_mode():
            for b, x in enumerate(dl):
                x = x.cuda(non_blocking=True); F.append((sum(armv3._clsmean4(m, T(x)) for T in armv3.D4) / 8).float().cpu().numpy())
                if b % 20 == 0: print(name, b * 64, "/", len(keys), f"{time.time() - t0:.0f}s", flush=True)
        F = np.concatenate(F); assert F.shape == (len(keys), 2048) and np.isfinite(F).all()
        np.savez(PD / f"{name}.npz", keys=np.array(keys, dtype=str), F=F.astype(np.float16))
    M.log({"event": "A1-d zoom features complete", **{s: M.sha(PD / f"{s}.npz") for s in ("milk_zoom_clean", "milk_zoom_inside", "milk_zoom_outside")}})


def _load(path, keys):
    z = np.load(path, allow_pickle=False); pos = {k: i for i, k in enumerate(z["keys"])}; return z["F"][[pos[k] for k in keys]].astype(np.float64)


def W6(set_, keys):
    """milk.W (four whole-image blocks, read from the base pd folder) + the two ring-zoom blocks."""
    F = _load(PD / f"{set_}.npz", keys); Z = _load(PD / f"{set_.replace('milk_', 'milk_zoom_')}.npz", keys)
    return [F[:, j] for j in range(4)] + [Z[:, :1024], Z[:, 1024:]]


def patch():
    """Route Z: six-block input; adapters.transform generalised to the number of blocks in the state (identical maths)."""
    core, Bm, Ad, common = M.cpu_ctx()
    def transform(blocks, state, core_, train=False):
        z = np.concatenate(blocks, axis=1).astype(float, copy=False); cuts = np.cumsum([0] + [b.shape[1] for b in blocks])
        assert len(blocks) == 6 and np.array_equal(cuts, state["cuts"]), "block mismatch"
        z = z - ((z - state["mu"]) @ state["L"]) @ state["R"]; out = [z[:, i:j] for i, j in zip(cuts, cuts[1:])]; h = core_.PairHead(1.)
        if train:
            h.fit_stats(out)
            for j, (mu, sd) in enumerate(h.stats): state[f"mean{j}"] = mu; state[f"std{j}"] = sd
        else: h.stats = [(state[f"mean{j}"], state[f"std{j}"]) for j in range(6)]
        return h.features(out)
    Ad.transform = transform; M.W = W6; M.cpu_ctx = lambda: (core, Bm, Ad, common)
    OUT_Z.mkdir(exist_ok=True, mode=0o700)
    if not (OUT_Z / "table.csv").exists(): os.symlink(BASE / "table.csv", OUT_Z / "table.csv")
    M.OUT = OUT_Z


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["featz", "dev", "select", "report", "final", "predict"]); ap.add_argument("--fold", type=int); ap.add_argument("--seal")
    a = ap.parse_args(); sys.argv = [sys.argv[0]]
    if a.stage == "featz": featz()
    else:
        patch()
        if a.stage == "dev": M.dev(a.fold)
        if a.stage == "select": M.select()
        if a.stage == "report": A1._out = lambda r: OUT_Z; A1.report("Z")
        if a.stage == "final": M.final()
        if a.stage == "predict": M.predict(a.seal)

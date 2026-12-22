"""A75 training.  Validation AUROC only; this file never reads a test table.
    python cp_train.py run 5 P 0           split, variant, seed -> PRIV/runs/P_split5_seed0 (resumes at the last finished epoch; a finished run is never repeated)
    python cp_train.py time 100            real-size steps on random images (no real data)"""
import os, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import json, time
from collections import Counter
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); import cp_core as C


def precision():
    """Single precision with TF32 matrix products (group gradients within about 0.1 % of double precision) and deterministic kernels, for training and scoring alike."""
    torch.set_float32_matmul_precision("high"); torch.backends.cudnn.allow_tf32 = True; torch.use_deterministic_algorithms(True)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def val_batch(data, dev): return torch.stack([C.eval_tensor(data.image(i)) for i in data.va.image]).to(dev), data.va.label.to_numpy().astype(int)


@torch.no_grad()
def scores(model, X, bs=77): z = torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)]).double(); return (z[:, 1] - z[:, 0]).cpu().numpy()          # logit difference: same order as the probability, no saturation


def step(model, opt, variant, x, y, g, gen, cfg):
    """One update.  Returns (event, group losses)."""
    keep = 1 - cfg["prompt_dropout"]; drop = (torch.rand(len(x), C.DEPTH, C.L_PROMPT, C.WIDTH, generator=gen, device=x.device) < keep).to(x.dtype) / keep if cfg["prompt_dropout"] else None
    l, G, z = C.group_grads(model, x, y, g, drop)
    if not (torch.isfinite(z).all() and torch.isfinite(G).all()): raise FloatingPointError("non-finite loss or gradient")
    Gd = G.double(); w, ev = C.weight_step(variant, l.cpu().numpy(), (Gd @ Gd.T).cpu().numpy()); C.assign(model, torch.as_tensor(w, dtype=G.dtype, device=G.device) @ G)
    torch.nn.utils.clip_grad_norm_(model.trainable(), cfg["clip"]); opt.step(); return ev, l.cpu().numpy()


def new(seed, dev, backbone=True):
    m = C.PromptedViT(seed); m = C.load_backbone(m) if backbone else m; C.check_model(m); m = m.to(dev).eval()
    return m, torch.optim.SGD(m.trainable(), lr=C.CFG["lr"], momentum=C.CFG["momentum"], weight_decay=C.CFG["weight_decay"])


def atomic(obj, p): t = Path(str(p) + ".tmp"); torch.save(obj, t); os.replace(t, p)


def train(data, variant, seed, out, dev="cuda", cfg=None, backbone=True, workers=3, stop_after=None):
    """Checkpoint = highest validation AUROC, checked every 30 batches and at each epoch end; ties keep the earlier one; the best within the first 50 epochs is kept as well."""
    cfg = cfg or C.CFG; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists(): raise SystemExit(f"{out} is finished; a finished run is never repeated")
    precision(); model, opt = new(seed, dev, backbone); frozen = {k: v for k, v in model.state_dict().items() if k not in ("prompts", "weight", "bias")}; h0 = float(sum(v.double().sum() for v in frozen.values()))
    gen = torch.Generator(dev).manual_seed(75_000 + seed); st = {"epoch": 0, "step": 0, "log": [], "events": Counter(), "best": None, "best_early": None, "seconds": 0.0, "status": "ok"}
    if (out / "last.pt").exists():
        k = torch.load(out / "last.pt", map_location="cpu", weights_only=False); st = k["state"]; opt.load_state_dict(k["opt"]); gen.set_state(k["gen"])
        with torch.no_grad(): [p.copy_(q.to(dev)) for p, q in zip(model.trainable(), k["params"])]
    Xv, yv = val_batch(data, dev); snap = lambda: [p.detach().cpu().clone() for p in model.trainable()]
    def evaluate(ep):
        a = auroc(yv, scores(model, Xv)); st["log"].append({"epoch": ep, "step": st["step"], "val_auroc": a})
        for name, on in (("best", True), ("best_early", ep <= cfg["early_epochs"])):
            if on and (st[name] is None or a > st[name]["val_auroc"]): st[name] = {"val_auroc": a, "epoch": ep, "step": st["step"], "params": snap()}
    for ep in range(st["epoch"] + 1, cfg["epochs"] + 1):
        t0 = time.time(); D = C.EpochDraws(data, seed, ep); dl = torch.utils.data.DataLoader(D, batch_size=cfg["batch"], shuffle=False, num_workers=workers, pin_memory=dev != "cpu"); tot = []
        try:
            for j, (x, y, g) in enumerate(dl, 1):
                ev, l = step(model, opt, variant, x.to(dev), y.to(dev), g.to(dev), gen, cfg); st["events"][ev] += 1; st["step"] += 1; tot.append(np.nanmean(l))
                if j % cfg["eval_every"] == 0: evaluate(ep)
            if j % cfg["eval_every"]: evaluate(ep)
        except FloatingPointError as e: st["status"] = f"diverged in epoch {ep}: {e}"; break
        st["epoch"] = ep; st["seconds"] += time.time() - t0; atomic({"state": st, "opt": opt.state_dict(), "gen": gen.get_state(), "params": snap()}, out / "last.pt")
        if ep == 1 or ep % 5 == 0: print(f"epoch {ep} loss {np.mean(tot):.4f} val {st['log'][-1]['val_auroc']:.4f} best {st['best']['val_auroc']:.4f}@{st['best']['epoch']} {dict(st['events'])} {st['seconds']:.0f}s", flush=True)
        if stop_after and ep >= stop_after: return st
    assert float(sum(v.double().sum() for v in frozen.values())) == h0, "the frozen backbone changed"
    for n in ("best", "best_early"):
        if st[n]: atomic({q: v for q, v in st[n].items()}, out / f"{n}.pt")
    d = {k: st[k] for k in ("epoch", "step", "status", "seconds", "log")}; d.update(variant=variant, seed=seed, config=cfg, events=dict(st["events"]), **{n: {q: st[n][q] for q in ("val_auroc", "epoch", "step")} | {"sha256": C.sha_file(out / f"{n}.pt")} for n in ("best", "best_early") if st[n]})
    (out / "done.json").write_text(json.dumps(d, indent=1)); return st


class FakeData:
    """Random images of the cached size with random labels, for timing and tests."""
    def __init__(self, n=1822, nv=154, seed=0, hw=(512, 683)):
        import pandas as pd
        r = np.random.default_rng(seed); self.im = [r.integers(0, 255, (*hw, 3), dtype=np.uint8) for _ in range(8)]; f = lambda m, p: pd.DataFrame({"image": [f"{p}{i}" for i in range(m)], "label": (r.random(m) < .3).astype(int), "hair": (r.random(m) < .6).astype(int)})
        self.tr, self.va = f(n, "t"), f(nv, "v"); self.g = C.group_of(self.tr.label, self.tr.hair)
    def image(self, i):
        from PIL import Image
        return Image.fromarray(self.im[int(i[1:]) % 8])


def timing(n):
    dev = "cuda"; precision(); D = FakeData(); m, opt = new(0, dev); gen = torch.Generator(dev).manual_seed(0); out = {}
    dl = torch.utils.data.DataLoader(C.EpochDraws(D, 0, 1), batch_size=16, num_workers=3, pin_memory=True); X, y = val_batch(D, dev)
    for v in ("P", "C"):
        t = []
        for j, (x, yy, g) in enumerate(dl):
            if j == 5: torch.cuda.synchronize(); t0 = time.time()
            step(m, opt, v, x.to(dev), yy.to(dev), g.to(dev), gen, C.CFG)
            if j == n + 4: break
        torch.cuda.synchronize(); out[v] = (time.time() - t0) / n
    t0 = time.time(); [auroc(y, scores(m, X)) for _ in range(5)]; e = (time.time() - t0) / 5
    print("TIMING", json.dumps({"s_per_step": out, "s_per_eval": e, "h_per_run": {v: (s * 11400 + e * 400) / 3600 for v, s in out.items()}, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "time": timing(int(sys.argv[2]))
    else:
        s, v, r = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]); assert s in C.SPLITS and v in ("P", "C") and r in C.SEEDS
        st = train(C.TrainingData(s).preload(), v, r, C.PRIV / "runs" / f"{v}_split{s}_seed{r}"); print("RUN_DONE", s, v, r, st["status"], "best val", round(st["best"]["val_auroc"], 4), "epoch", st["best"]["epoch"], dict(st["events"]), f"{st['seconds']:.0f}s", flush=True)

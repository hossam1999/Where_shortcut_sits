"""v9 (docs/PREREGISTRATION_V9.md): LoRA fine-tuning of PanDerm-Large on v7's two views [lesion-masked || ring_zoom], v7 pooling,
linear head; early stopping on validation W-F1. Commands:
  dev     2 configurations (lr 1e-4, 3e-4) x BCN rs0-rs4, training / validation folds only -> results/v9/dev_log.csv; adapters kept
  select  -> results/v9/selection.json (freezing = frozen.json written and pushed by hand with the commit hash)
  score   (after freezing) T1-T5, scored once        loc   (after freezing) BCN E2 protocol and PAD E5 location re-run, scored once"""
import copy, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import torch.nn.utils.parametrize as PZ
from PIL import Image
import torchvision.transforms as T
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "v7l_p1"), str(HERE)]
import common as C, boot
import armv3, armv7
from sklearn.metrics import f1_score

RES = C.ROOT / "results/v9"; RES.mkdir(parents=True, exist_ok=True); AD = Path("/workspace/data/v9/adapters"); AD.mkdir(parents=True, exist_ok=True)
LRS = (1e-4, 3e-4); RANK, ALPHA = 8, 16; EPOCHS, PATIENCE, BS = 10, 3, 32; NW = 6


class LoRA(nn.Module):
    def __init__(self, out_f, in_f, r=RANK, alpha=ALPHA):
        super().__init__(); self.A = nn.Parameter(torch.zeros(r, in_f)); self.B = nn.Parameter(torch.zeros(out_f, r)); self.s = alpha / r

    def reset(self, g):
        with torch.no_grad():
            self.A.copy_(torch.empty(self.A.shape).uniform_(-1, 1, generator=g) / math.sqrt(self.A.shape[1])); self.B.zero_()

    def forward(self, W): return W + self.s * (self.B @ self.A).to(W.dtype)


class Net(nn.Module):
    """PanDerm-Large (frozen base) + LoRA on attn.qkv / attn.proj weights of every block + linear head on [view1 || view2] pooled."""
    def __init__(self, K):
        super().__init__(); m, self.tf = armv3._encoder(); self.m = m
        for p in m.parameters(): p.requires_grad_(False)
        self.lora = []
        for blk in m.blocks:
            for lin in (blk.attn.qkv, blk.attn.proj):
                if not PZ.is_parametrized(lin, "weight"): PZ.register_parametrization(lin, "weight", LoRA(*lin.weight.shape).cuda())
                self.lora.append(lin.parametrizations.weight[0])
        self.head = nn.Linear(4096, K).cuda()

    def reset(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        for l in self.lora: l.reset(g)
        with torch.no_grad():
            w = torch.empty_like(self.head.weight, device="cpu"); b = torch.empty_like(self.head.bias, device="cpu")
            nn.init.kaiming_uniform_(w, a=math.sqrt(5), generator=g)
            bound = 1 / math.sqrt(4096); b.uniform_(-bound, bound, generator=g); self.head.weight.copy_(w); self.head.bias.copy_(b)

    def pool(self, x):
        m = self.m; x = m.patch_embed(x); x = torch.cat((m.cls_token.expand(x.shape[0], -1, -1), x), 1)
        if m.pos_embed is not None: x = x + m.pos_embed.expand(x.shape[0], -1, -1).type_as(x)
        rpb = m.rel_pos_bias() if m.rel_pos_bias is not None else None; hs = []
        for i, blk in enumerate(m.blocks):
            x = blk(x, rel_pos_bias=rpb)
            if i >= len(m.blocks) - 4: hs.append(m.norm(x))
        a = torch.stack(hs).mean(0); return torch.cat([a[:, 0], a[:, 1:].mean(1)], 1)

    def forward(self, x):                                                     # x: B x 2 x 3 x 224 x 224
        return self.head(torch.cat([self.pool(x[:, 0]), self.pool(x[:, 1])], 1).float())

    def trainable(self):
        return {"lora": [p for l in self.lora for p in (l.A, l.B)], "head": list(self.head.parameters())}

    def state(self):
        return {"lora": [(l.A.detach().cpu().clone(), l.B.detach().cpu().clone()) for l in self.lora], "head": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}}

    def load(self, s):
        with torch.no_grad():
            for l, (a, b) in zip(self.lora, s["lora"]): l.A.copy_(a); l.B.copy_(b)
            self.head.load_state_dict({k: v.cuda() for k, v in s["head"].items()})


_NET = {}


def net(K):
    if K not in _NET:
        for k in list(_NET): del _NET[k]
        torch.cuda.empty_cache(); _NET[K] = Net(K)
    return _NET[K]


class DS(torch.utils.data.Dataset):
    """items: list of (loader-key, mask); loader(key) -> HxWx3 uint8; train: colour jitter + one random dihedral transform."""
    def __init__(self, keys, loader, masks, tf, train, seed=0):
        self.k, self.load, self.M, self.tf, self.train, self.seed = list(keys), loader, masks, tf, train, seed
        self.jit = T.ColorJitter(0.1, 0.1, 0.1, 0.02); self.ep = 0

    def __len__(self): return len(self.k)

    def __getitem__(self, i):
        a = self.load(self.k[i]); m = self.M[i]
        if self.train:
            torch.manual_seed(self.seed * 10**7 + self.ep * 10**5 + i); a = np.asarray(self.jit(Image.fromarray(a)))
        x = torch.stack([self.tf(Image.fromarray(armv3.mask_image(a, m))), self.tf(armv7.ring_zoom(a, m))])
        if self.train:
            r = np.random.default_rng([self.seed, self.ep, i, 4]); x = armv3.D4[int(r.integers(8))](x)
        return x


def _loader(ds, train):
    return torch.utils.data.DataLoader(ds, batch_size=BS, shuffle=train, num_workers=NW, pin_memory=True, drop_last=train, prefetch_factor=4,
                                       persistent_workers=False, generator=torch.Generator().manual_seed(ds.seed + ds.ep) if train else None)


@torch.no_grad()
def predict(N, ds):
    N.eval(); out = []
    for x in _loader(ds, False):
        with torch.autocast("cuda", dtype=torch.float16): out.append(torch.softmax(N(x.cuda(non_blocking=True)), 1).float().cpu().numpy())
    return np.concatenate(out)


def fit(sets, y, lr, tag, seed=0):
    """sets: {name: (keys, loader, masks)} incl. 'train', 'val'; y: {name: labels}. Returns ({set: probs}, choice) with the best epoch."""
    K = int(y["train"].max()) + 1; N = net(K); N.reset(seed); torch.manual_seed(seed)
    mk = lambda s, tr: DS(*sets[s], N.tf, tr, seed)
    dtr = mk("train", True); dva = mk("val", False); yt = torch.as_tensor(y["train"])
    P = N.trainable(); opt = torch.optim.AdamW([{"params": P["lora"], "lr": lr}, {"params": P["head"], "lr": 10 * lr}], weight_decay=0.01)
    steps = EPOCHS * (len(dtr) // BS); warm = len(dtr) // BS
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda"); best = (-1, 0, None); bad = 0; t0 = time.time(); hist = []
    for ep in range(EPOCHS):
        dtr.ep = ep; N.train()
        perm = torch.randperm(len(dtr), generator=torch.Generator().manual_seed(seed * 1000 + ep))[: (len(dtr) // BS) * BS].view(-1, BS)
        dl = torch.utils.data.DataLoader(dtr, batch_sampler=perm.tolist(), num_workers=NW, pin_memory=True, prefetch_factor=4)
        tl = 0.0
        for b, x in zip(perm, dl):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nn.functional.cross_entropy(N(x.cuda(non_blocking=True)), yt[b].cuda())
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); tl += float(loss)
        pv = predict(N, dva); s = float(f1_score(y["val"], pv.argmax(1), average="weighted")); hist.append((ep + 1, round(tl / len(perm), 4), round(s, 4)))
        print(tag, f"lr={lr}", "epoch", ep + 1, "loss", round(tl / len(perm), 4), "val_wf1", round(s, 4), f"{time.time() - t0:.0f}s", flush=True)
        if s > best[0]: best = (s, ep + 1, N.state()); bad = 0
        else:
            bad += 1
            if bad >= PATIENCE: break
    N.load(best[2]); torch.save(best[2], AD / f"{tag}.pt")
    out = {s: predict(N, mk(s, False)) for s in sets if s != "train"}
    return out, {"lr": lr, "best_epoch": best[1], "val_wf1": best[0], "history": hist, "seconds": round(time.time() - t0)}


def predict_saved(tag, sets, K):
    N = net(K); N.load(torch.load(AD / f"{tag}.pt")); return {s: predict(N, DS(*v, N.tf, False)) for s, v in sets.items()}


# ------------------------------------------------------------------ BCN development
def bcn():
    df = C.load_df(); M = dict(np.load(C.W / "masks224.npz")); load = lambda n: np.asarray(Image.open(C.IMG / n).convert("RGB"))
    return df, M, load


def dev():
    df, M, load = bcn(); fo = C.fold_ids(df); Y = df.label.to_numpy(); names = df.image.to_numpy(); LOG = RES / "dev_log.csv"
    done = set(pd.read_csv(LOG).config + "|" + pd.read_csv(LOG).split) if LOG.exists() else set()
    for lr in LRS:
        for k in range(5):
            sp = f"rs{k}"; cfg = f"lr{lr:g}"
            if f"{cfg}|{sp}" in done: continue
            ix = C.split_idx(df, fo, sp)                                                     # ix['test'] is not used here
            sets = {s: (names[ix[s]], load, [M[n] for n in names[ix[s]]]) for s in ("train", "val")}
            _, ch = fit(sets, {s: Y[ix[s]] for s in ("train", "val")}, lr, f"dev_{cfg}_{sp}")
            pd.DataFrame([{"config": cfg, "split": sp, "val_wf1": round(ch["val_wf1"], 6), "best_epoch": ch["best_epoch"], "seconds": ch["seconds"],
                           "history": json.dumps(ch["history"]), "logged_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def select():
    d = pd.read_csv(RES / "dev_log.csv"); m = d.groupby("config").val_wf1.agg(["mean", "count"]); assert (m["count"] == 5).all(), m
    top = m["mean"].max(); tie = m[m["mean"] >= top - 0.002]; pick = min(tie.index, key=lambda c: float(c[2:]))
    json.dump({"selected": pick, "lr": float(pick[2:]), "mean_val_wf1": m.to_dict(), "ties_within_0.002": list(tie.index)}, open(RES / "selection.json", "w"), indent=1)
    print("V9_SELECTED", pick, m.to_dict(), flush=True)


if __name__ == "__main__":
    {"dev": dev, "select": select}[sys.argv[1]]()

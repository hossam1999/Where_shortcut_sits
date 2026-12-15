"""v10 (docs/PREREGISTRATION_V10.md): lesion-gated attentive probe (EP-style multi-query cross-attention, no key / value projections)
on frozen PanDerm-Large tokens of v7's two views [lesion-masked || ring_zoom]; tokens = last-4-block average after the final norm.
  tokens <tag>   extract tokens (N x 2 x 197 x 1024, fp16) + token lesion indicators (N x 2 x 197) -> /workspace/data/v10/<tag>_*.npy
  dev            M in {4, 16} x gating {off, on} on BCN rs0-rs4, training / validation folds only -> results/v10/dev_log.csv
  select         -> results/v10/selection.json
Engineering details (not choices): the 4096-d v7 vector entering the head is standardised with training-set mean / sd (a
reparametrisation of the linear layer); tokens are kept in host memory and moved to the GPU per batch."""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
import torchvision.transforms as T
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "v7l_p1"), str(HERE)]
import common as C
import armv3, armv7
import v8feats as VF
from sklearn.metrics import f1_score

TOK = Path("/workspace/data/v10"); TOK.mkdir(parents=True, exist_ok=True); RES = C.ROOT / "results/v10"; RES.mkdir(parents=True, exist_ok=True)
AD = TOK / "probes"; AD.mkdir(exist_ok=True)
GRID = [(4, 0), (4, 1), (16, 0), (16, 1)]; BS = 256; EPOCHS = 100; PATIENCE = 10; WARM = 3
GEO = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224)])


def mask_zoom(mf, m, f=1.3):
    """The ring_zoom crop (armv7.ring_zoom geometry, side f x bbox) applied to the full-resolution lesion mask mf; padding = outside."""
    H, Wd = mf.shape; mm = np.asarray(m) > 0; h, w = mm.shape; ys, xs = np.nonzero(mm)
    if len(ys) == 0: return mf
    y0, y1, x0, x1 = ys.min() / h, (ys.max() + 1) / h, xs.min() / w, (xs.max() + 1) / w
    cy, cx = (y0 + y1) / 2 * H, (x0 + x1) / 2 * Wd; s = max(max(y1 - y0, x1 - x0) * f, 0.25) * max(H, Wd)
    t, l = int(round(cy - s / 2)), int(round(cx - s / 2)); s = int(round(s))
    c = np.zeros((s, s), bool); ty, tx, by, bx = max(t, 0), max(l, 0), min(t + s, H), min(l + s, Wd)
    c[ty - t:by - t, tx - l:bx - l] = mf[ty:by, tx:bx]; return c


def grid(mk):
    g = np.asarray(GEO(Image.fromarray(mk.astype(np.uint8) * 255))) > 127
    return np.r_[0, g.reshape(14, 16, 14, 16).mean((1, 3)).reshape(-1) >= 0.5].astype(np.uint8)    # CLS = outside


class DS(torch.utils.data.Dataset):
    def __init__(self, names, loader, M, tf): self.n, self.load, self.M, self.tf = list(names), loader, M, tf

    def __len__(self): return len(self.n)

    def __getitem__(self, i):
        n = self.n[i]; a = self.load(n); m = self.M[n]; mf = VF._full_mask(a, m)
        x = torch.stack([self.tf(Image.fromarray(armv3.mask_image(a, m))), self.tf(armv7.ring_zoom(a, m))])
        return x, torch.as_tensor(np.stack([grid(mf), grid(mask_zoom(mf, m))]))


@torch.inference_mode()
def _tokens4(m, x):
    x = m.patch_embed(x); x = torch.cat((m.cls_token.expand(x.shape[0], -1, -1), x), 1)
    if m.pos_embed is not None: x = x + m.pos_embed.expand(x.shape[0], -1, -1).type_as(x)
    rpb = m.rel_pos_bias() if m.rel_pos_bias is not None else None; hs = []
    for i, blk in enumerate(m.blocks):
        x = blk(x, rel_pos_bias=rpb)
        if i >= len(m.blocks) - 4: hs.append(m.norm(x))
    return torch.stack(hs).mean(0)


def tokens(tag, names=None, loader=None, M=None):
    if (TOK / f"{tag}_tok.npy").exists(): print("exists", tag, flush=True); return
    if names is None: names, loader, M = VF.dataset(tag)
    m, tf = armv3._encoder(); N = len(names)
    out = np.lib.format.open_memmap(TOK / f"{tag}_tok.tmp.npy", mode="w+", dtype=np.float16, shape=(N, 2, 197, 1024)); les = np.zeros((N, 2, 197), np.uint8)
    dl = torch.utils.data.DataLoader(DS(names, loader, M, tf), batch_size=32, num_workers=6, pin_memory=True, prefetch_factor=4); j = 0; t0 = time.time()
    for b, (x, l) in enumerate(dl):
        x = x.cuda(non_blocking=True); B = x.shape[0]
        for v in (0, 1): out[j:j + B, v] = _tokens4(m, x[:, v]).half().cpu().numpy()
        les[j:j + B] = l.numpy(); j += B
        if b % 40 == 0: print(tag, j, "/", N, f"{time.time() - t0:.0f}s", flush=True)
    out.flush(); del out; (TOK / f"{tag}_tok.tmp.npy").rename(TOK / f"{tag}_tok.npy"); np.save(TOK / f"{tag}_les.npy", les)
    pd.DataFrame({"name": names}).to_csv(TOK / f"{tag}_names.csv", index=False)
    print("V10_TOKENS_DONE", tag, N, f"{time.time() - t0:.0f}s", "lesion tokens per view", les[:, :, 1:].mean((0, 2)), flush=True)


class Probe(nn.Module):
    def __init__(self, M, K, gate, mu, sd):
        super().__init__(); g = torch.Generator().manual_seed(0)
        self.ln = nn.LayerNorm(1024); self.q = nn.Parameter(torch.randn(M, 1024, generator=g) * 0.02); self.ev = nn.Parameter(torch.zeros(2))
        self.beta = nn.Parameter(torch.zeros(M)); self.gate = gate; self.drop = nn.Dropout(0.1); self.fc = nn.Linear(M * 1024 + 4096, K)
        self.register_buffer("mu", torch.as_tensor(mu)); self.register_buffer("sd", torch.as_tensor(sd))

    def forward(self, tok, les):                                   # tok B x 2 x 197 x 1024; les B x 2 x 197
        B = tok.shape[0]; x = self.ln(tok.reshape(B, 394, 1024))
        lg = torch.einsum("md,btd->bmt", self.q, x) / 32 + self.ev.repeat_interleave(197)[None, None, :]
        if self.gate: lg = lg + self.beta[None, :, None] * les.reshape(B, 1, 394)
        o = torch.einsum("bmt,btd->bmd", lg.softmax(-1), x).reshape(B, -1)
        v7 = torch.cat([tok[:, 0, 0], tok[:, 0, 1:].mean(1), tok[:, 1, 0], tok[:, 1, 1:].mean(1)], 1)
        return self.fc(self.drop(torch.cat([o, (v7 - self.mu) / self.sd], 1)))


def v7vec(tok):
    return np.concatenate([tok[:, 0, 0], tok[:, 0, 1:].mean(1, dtype=np.float32), tok[:, 1, 0], tok[:, 1, 1:].mean(1, dtype=np.float32)], 1).astype(np.float32)


def _batches(tok, les, idx, shuffle, g=None):
    o = torch.randperm(len(idx), generator=g).numpy() if shuffle else np.arange(len(idx))
    for s in range(0, len(idx), BS):
        b = np.sort(idx[o[s:s + BS]]) if shuffle else idx[o[s:s + BS]]
        yield b, torch.as_tensor(np.asarray(tok[b], np.float32)).cuda(non_blocking=True), torch.as_tensor(les[b].astype(np.float32)).cuda()


@torch.no_grad()
def predict(P, tok, les, idx):
    P.eval(); out = []
    for b, x, l in _batches(tok, les, idx, False): out.append(torch.softmax(P(x, l), 1).cpu().numpy())
    return np.concatenate(out)


def fit(tok, les, idx, y, M, gate, tag, seed=0):
    """idx / y: {set: row indices / labels} with 'train', 'val'. Returns ({set: probs}, choice)."""
    torch.manual_seed(seed); K = int(y["train"].max()) + 1
    V = v7vec(tok[np.sort(idx["train"])]); P = Probe(M, K, gate, V.mean(0), V.std(0) + 1e-6).cuda(); del V
    ytr = dict(zip(idx["train"], y["train"])); opt = torch.optim.AdamW(P.parameters(), lr=1e-3, weight_decay=0.05)
    nb = math.ceil(len(idx["train"]) / BS); steps = EPOCHS * nb; warm = WARM * nb
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    g = torch.Generator().manual_seed(seed); best = (-1, 0, None); bad = 0; t0 = time.time(); hist = []
    for ep in range(EPOCHS):
        P.train(); tl = 0.0
        for b, x, l in _batches(tok, les, idx["train"], True, g):
            loss = nn.functional.cross_entropy(P(x, l), torch.as_tensor([ytr[i] for i in b]).cuda())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); tl += float(loss.detach())
        s = float(f1_score(y["val"], predict(P, tok, les, idx["val"]).argmax(1), average="weighted")); hist.append((ep + 1, round(tl / nb, 4), round(s, 4)))
        if s > best[0]: best = (s, ep + 1, {k: v.detach().clone() for k, v in P.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= PATIENCE: break
    P.load_state_dict(best[2]); torch.save(best[2], AD / f"{tag}.pt")
    print(tag, "best epoch", best[1], "val_wf1", round(best[0], 4), f"{time.time() - t0:.0f}s", flush=True)
    return {s: predict(P, tok, les, i) for s, i in idx.items() if s != "train"}, {"M": M, "gate": gate, "best_epoch": best[1], "val_wf1": best[0], "history": hist}


def load_tokens(tag):
    return np.load(TOK / f"{tag}_tok.npy", mmap_mode="r"), np.load(TOK / f"{tag}_les.npy")


def dev():
    df = C.load_df(); fo = C.fold_ids(df); Y = df.label.to_numpy(); LOG = RES / "dev_log.csv"
    tok, les = load_tokens("bcn"); tok = np.ascontiguousarray(tok)                   # ~10 GB in host memory
    done = set(pd.read_csv(LOG).config + "|" + pd.read_csv(LOG).split) if LOG.exists() else set()
    for M, gate in GRID:
        cfg = f"M{M}_gate{gate}"
        for k in range(5):
            sp = f"rs{k}"
            if f"{cfg}|{sp}" in done: continue
            ix = C.split_idx(df, fo, sp); idx = {s: ix[s] for s in ("train", "val")}             # ix['test'] is not used here
            _, ch = fit(tok, les, idx, {s: Y[i] for s, i in idx.items()}, M, gate, f"dev_{cfg}_{sp}")
            pd.DataFrame([{"config": cfg, "split": sp, "val_wf1": round(ch["val_wf1"], 6), "best_epoch": ch["best_epoch"], "history": json.dumps(ch["history"]),
                           "logged_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def select():
    d = pd.read_csv(RES / "dev_log.csv"); m = d.groupby("config").val_wf1.agg(["mean", "count"]); assert (m["count"] == 5).all(), m
    top = m["mean"].max(); tie = m[m["mean"] >= top - 0.002]
    pick = min(tie.index, key=lambda c: (int(c.split("_")[0][1:]), int(c[-1])))
    json.dump({"selected": pick, "mean_val_wf1": m["mean"].to_dict(), "ties_within_0.002": list(tie.index)}, open(RES / "selection.json", "w"), indent=1)
    print("V10_SELECTED", pick, m["mean"].to_dict(), flush=True)


if __name__ == "__main__":
    {"tokens": lambda: tokens(sys.argv[2]), "dev": dev, "select": select}[sys.argv[1]]()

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


# ------------------------------------------------------------------ confirmation (after freezing; each test set scored once)
def frozen_cfg():
    c = json.load(open(RES / "frozen.json"))["config"]["config_id"]; return c, int(c.split("_")[0][1:]), int(c[-1])


def _once(name):
    m = RES / "scored"; m.mkdir(exist_ok=True); f = m / f"{name}.done"
    if f.exists(): print("REFUSED: already scored", name, flush=True); sys.exit(2)
    f.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


def _p27():
    sys.path.insert(0, str(C.ROOT / "scripts/replication/p27_padufes")); import evaluate as P27; return P27


def ext():
    """Tokens for HAM10000, PAD-UFES-20 (P27 masks) and the disc renders of both location tests (images carrying the disc in any role)."""
    import v8conf as V8, location as LOC
    P27 = _p27(); tokens("ham")
    md = pd.read_csv(P27.W / "table.csv"); Mall = np.load(P27.W / "masks224.npy"); Mp = {n: Mall[j] for j, n in enumerate(md.img_id)}
    tokens("pad", list(md.img_id), P27.load, Mp)
    f, _ = V8.bcn_loc_needed(); Mb = dict(np.load(C.W / "masks224.npz"))
    for pos, (cx, cy) in (("outside", ("ox", "oy")), ("inside", ("ix", "iy"))):
        place = {n: (x, y) for n, x, y in zip(f.image, f[cx], f[cy])}
        tokens(f"bcnloc_{pos}", list(f.image), (lambda n, p=place: LOC.render(n, p[n])), Mb)
    need, _ = V8.pad_loc_needed(); place = pd.read_pickle(P27.W / "place.pkl")
    for pos in ("outside", "inside"):
        tokens(f"padloc_{pos}", list(need.img_id), (lambda n, p=pos: P27.render(P27.load(n), place[n][p])), Mp)
    print("V10_EXT_DONE", flush=True)


def _rows(tag):
    tok, les = load_tokens(tag); return tok, les, {n: i for i, n in enumerate(pd.read_csv(TOK / f"{tag}_names.csv").name)}


def stack(parts):
    """parts: {set: list of (tag, name)} -> (tok, les, idx) with the sets' rows stacked in host memory."""
    src = {}; T, Lz, idx, j = [], [], {}, 0
    for s, items in parts.items():
        rows = []
        for tag, n in items:
            if tag not in src: src[tag] = _rows(tag)
            rows.append((tag, src[tag][2][n]))
        tk = np.stack([np.asarray(src[t][0][i]) for t, i in rows]); lz = np.stack([src[t][1][i] for t, i in rows])
        T.append(tk); Lz.append(lz); idx[s] = np.arange(j, j + len(rows)); j += len(rows)
    return np.concatenate(T), np.concatenate(Lz), idx


def score():
    import v8conf as V8, e6, e7, boot
    _once("T1-T5"); cfg, M, gate = frozen_cfg(); P27 = _p27(); rows, sc, log = [], [], []
    def run(tag, parts, y):
        tok, les, idx = stack(parts); P, ch = fit(tok, les, {s: i for s, i in idx.items()}, y, M, gate, f"conf_{tag}")
        log.append({"test": tag, "best_epoch": ch["best_epoch"], "val_wf1": ch["val_wf1"]}); return P
    h = pd.read_csv(e6.CSV); Y = h.label.to_numpy(); les = h.lesion_id.to_numpy(); hn = h.image.to_numpy()
    i = {s: np.flatnonzero((h.split == s).to_numpy()) for s in ("train", "val", "test")}
    P = run("T1", {s: [("ham", n) for n in hn[v]] for s, v in i.items()}, {s: Y[v] for s, v in i.items()})
    gp = [p for p in sorted(e6.OUT.rglob("*.csv")) if "probability_class_0" in open(p).readline()]; assert len(gp) == 1, gp
    g = pd.read_csv(gp[0]); g["image"] = g.filename.astype(str).str.split("/").str[-1]; g = g.set_index("image").loc[hn[i["test"]]]
    Pg = g[[f"probability_class_{c}" for c in range(7)]].to_numpy(); yt = Y[i["test"]]; assert (g.true_label.to_numpy() == yt).all()
    r = boot.FoldBoot([(yt, les[i["test"]])]).contrast([P["test"]], [Pg], alpha=0.05); g6 = json.load(open(C.RES / "e6_gate.json"))
    rows.append({"test": "T1", "dataset": "HAM10000", "comparator": "PanDerm-L linear probe (their code)", "arm": "v10", "metric": "wf1", "gate_reproduced": bool(g6["reproduced_0.05"]), **r["wf1"]})
    sc.append(pd.DataFrame({"test": "T1", "arm": "v10", "image": hn[i["test"]], "label": yt, **{f"p{c}": P["test"][:, c] for c in range(7)}}))
    G = pd.read_csv(C.RES / "e7_gate.csv")
    for test, ds in (("T2", "HAM"), ("T3", "PAD")):
        if ds == "HAM": d, _ = e7.ham_frame(); tag = "ham"; clus = d.lesion_id.to_numpy()
        else: d = pd.read_csv(e7.DATA["PAD"]); d["image"] = d.image_path.str.split("/").str[-1]; tag = "pad"; clus = d.image.str.split("_").str[1].to_numpy()
        i = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; dn = d.image.to_numpy(); yl = d.label.to_numpy()
        P = run(test, {s: [(tag, n) for n in dn[v]] for s, v in i.items()}, {s: yl[v] for s, v in i.items()})
        names = dn[i["test"]]; yt = yl[i["test"]]; FB = boot.FoldBoot([(yt, clus[i["test"]])])
        for mo in e7.MODELS:
            Pd = e7.probs_of(pd.read_csv(e7.OUT / f"gate_{ds}_{mo}_pred.csv"), names); rep = bool(G[(G.dataset == ds) & (G.model == mo)]["reproduced_0.05"].iloc[0])
            r = FB.contrast([P["test"]], [Pd], alpha=0.05)["err"]
            rows.append({"test": test, "dataset": ds, "comparator": f"{mo} linear probe (their code)", "arm": "v10", "metric": "accuracy", "gate_reproduced": rep,
                         "val_a": 1 - r["val_a"], "val_b": 1 - r["val_b"], "diff": -r["diff"], "lo": -r["hi"], "hi": -r["lo"], "lo95": -r["hi95"], "hi95": -r["lo95"], "p": r["p"]})
        sc.append(pd.DataFrame({"test": test, "arm": "v10", "image": names, "label": yt, **{f"p{c}": P["test"][:, c] for c in range(P["test"].shape[1])}}))
    R = pd.DataFrame(rows); fam = R.gate_reproduced.astype(bool); R["p_holm"] = np.nan
    if fam.any(): R.loc[fam, "p_holm"] = V8.holm(R.loc[fam, "p"])
    R["verdict"] = np.where(~fam, "descriptive (gate not reproduced)", np.where((R["diff"] > 0) & (R.p_holm < 0.05), "beaten", "not beaten"))
    out = [R]
    # T5: development probes of the frozen configuration on the BCN test folds vs R0 (E1)
    df = C.load_df(); fo = C.fold_ids(df); Yb = df.label.to_numpy(); bn = df.image.to_numpy(); E1 = pd.read_csv(C.ROOT / "results/v7l_p1/e1_scores.csv.gz")
    tok, lz = load_tokens("bcn"); K = int(Yb.max()) + 1; pa, pb, folds = [], [], []
    for k in range(5):
        t = C.split_idx(df, fo, f"rs{k}")["test"]; Pm = Probe(M, K, gate, np.zeros(4096, np.float32), np.ones(4096, np.float32)).cuda()
        Pm.load_state_dict(torch.load(AD / f"dev_{cfg}_rs{k}.pt")); p = predict(Pm, tok, lz, t)
        e = E1[(E1.arm == "R0") & (E1.split == f"rs{k}")].set_index("image").loc[bn[t]]; pa.append(p); pb.append(e[[f"p{c}" for c in range(K)]].to_numpy()); folds.append((Yb[t], df.lesion_id.to_numpy()[t]))
        sc.append(pd.DataFrame({"test": "T5", "split": f"rs{k}", "arm": "v10", "image": bn[t], "label": Yb[t], **{f"p{c}": p[:, c] for c in range(K)}}))
    r = boot.FoldBoot(folds).contrast(pa, pb, alpha=0.05)
    out.append(pd.DataFrame([{"test": "T5", "dataset": "BCN20000", "comparator": "R0 (E1)", "arm": "v10", "metric": "wf1", **r["wf1"], "verdict": "reported"}]))
    # T4: HAM re-splits vs PanDerm's probe refitted
    from sklearn.model_selection import StratifiedGroupKFold
    fo = np.empty(len(h), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(h)), Y, les)): fo[te] = f
    Lp = np.load(C.FE / "e6_lp.npy").astype(np.float32); pa, pb, folds = [], [], []
    for k in range(5):
        i = {"train": np.flatnonzero((fo != k) & (fo != (k + 1) % 10)), "val": np.flatnonzero(fo == (k + 1) % 10), "test": np.flatnonzero(fo == k)}
        P = run(f"T4_rs{k}", {s: [("ham", n) for n in hn[v]] for s, v in i.items()}, {s: Y[v] for s, v in i.items()})
        pa.append(P["test"]); pb.append(C.probe(Lp[i["train"]], Y[i["train"]], {"test": Lp[i["test"]]})["test"]); folds.append((Y[i["test"]], les[i["test"]]))
        sc.append(pd.DataFrame({"test": "T4", "split": f"rs{k}", "arm": "v10", "image": hn[i["test"]], "label": Y[i["test"]], **{f"p{c}": P["test"][:, c] for c in range(7)}}))
    r = boot.FoldBoot(folds).contrast(pa, pb, alpha=0.05)
    out.append(pd.DataFrame([{"test": "T4", "dataset": "HAM10000", "comparator": "PanDerm probe refitted (R0)", "arm": "v10", "metric": "wf1", **r["wf1"], "verdict": "reported"}]))
    pd.concat(out).to_csv(RES / "confirmation.csv", index=False); pd.concat(sc).to_csv(RES / "confirmation_scores.csv.gz", index=False)
    pd.DataFrame(log).to_csv(RES / "confirmation_choices.csv", index=False); print(pd.concat(out).to_string(), flush=True); print("V10_SCORE_DONE", flush=True)


def loc():
    import v8conf as V8, boot
    from wtss.synthetic import presence_vector
    _once("location"); cfg, M, gate = frozen_cfg(); P27 = _p27(); rows, sc, log = [], [], []
    def run(tag, parts, y):
        tok, les, idx = stack(parts); P, ch = fit(tok, les, idx, y, M, gate, f"conf_{tag}"); log.append({"test": tag, "best_epoch": ch["best_epoch"], "val_wf1": ch["val_wf1"]}); return P
    # PAD, E5 protocol (training-environment validation) vs PanDerm's probe refitted
    need, d = V8.pad_loc_needed(); md = pd.read_csv(P27.W / "table.csv"); gi = {n: i for i, n in enumerate(md.img_id)}
    pi = np.load(P27.W / "present_idx.npy"); ppos = {md.img_id[i]: j for j, i in enumerate(pi)}; L0 = np.load(P27.W / "lp.npy").astype(np.float32)
    idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.mal.to_numpy()[i] for s, i in idx.items()}
    nm = d.img_id.to_numpy(); pres = {s: (d.present_e5 if s == "val" else d.present).to_numpy()[idx[s]] for s in idx}; pt = d.patient_id.to_numpy(); out = {}
    for v in ("outside", "inside"):
        parts = {s: [(f"padloc_{v}" if p else "pad", n) for n, p in zip(nm[idx[s]], pres[s])] for s in idx}; parts["clean"] = [("pad", n) for n in nm[idx["test"]]]
        P = run(f"PAD_E5_{v}", parts, {**y, "clean": y["test"]}); Ld = np.load(P27.W / f"loc_lp_{v}.npy").astype(np.float32)
        lp = lambda s, disc=True: np.stack([Ld[ppos[n]] if disc and p else L0[gi[n]] for n, p in zip(nm[idx[s]], pres[s])]).astype(np.float32)
        Q = C.probe(lp("train"), y["train"], {"test": lp("test"), "clean": lp("test", False)}); out[(v, "v10")] = P; out[(v, "probe")] = Q
        sc.append(pd.DataFrame({"test": "PAD_E5", "position": v, "arm": "v10", "image": nm[idx["test"]], "label": y["test"], "present": pres["test"], "p_reversed": P["test"][:, 1], "p_clean": P["clean"][:, 1]}))
    FB = boot.FoldBoot([(y["test"], pt[idx["test"]])])
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            r = FB.contrast([out[(v, "v10")][w]], [out[(v, "probe")][w]], alpha=0.05)
            for m in ("auroc", "bacc", "wf1"):
                pr = v == "inside" and w == "test" and m == "auroc"
                rows.append({"test": "PAD-UFES-20 E5 location (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": "v10",
                             "comparator": "PanDerm probe refitted", "metric": m, **r[m], "primary": pr,
                             "verdict": ("beaten" if r[m]["lo"] > 0 and r[m]["diff"] > 0 else "not beaten") if pr else "reported"})
    # BCN, E2 protocol (training-environment validation), reported
    df = C.load_df(); fo = C.fold_ids(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    feas = pd.read_csv(C.FE / "disc_table.csv").feasible.to_numpy(); E2 = pd.read_csv(C.ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[E2.validation == "train_env"]; pr_ = {}; folds = []
    for k in range(5):
        sp = f"rs{k}"; ix = {s: i[feas[i]] for s, i in C.split_idx(df, fo, sp).items()}; yy = {s: Yb[i] for s, i in ix.items()}
        ps = {"train": presence_vector(names[ix["train"]], yy["train"], 0, "train_corr"), "val": presence_vector(names[ix["val"]], yy["val"], 0, "train_corr"),
              "test": presence_vector(names[ix["test"]], yy["test"], 0, "test_rev")}; folds.append((yy["test"], les[ix["test"]]))
        for v in ("outside", "inside"):
            parts = {s: [(f"bcnloc_{v}" if p else "bcn", n) for n, p in zip(names[ix[s]], ps[s])] for s in ix}; parts["clean"] = [("bcn", n) for n in names[ix["test"]]]
            P = run(f"BCN_E2_{sp}_{v}", parts, {**yy, "clean": yy["test"]}); e = E2[(E2.split == sp) & (E2.position == v)]
            for a in ("R0", "R7_df"):
                ea = e[e.arm == a].set_index("image").loc[names[ix["test"]]]
                pr_.setdefault((v, a, "test"), []).append(np.c_[1 - ea.p_reversed, ea.p_reversed]); pr_.setdefault((v, a, "clean"), []).append(np.c_[1 - ea.p_clean, ea.p_clean])
            for w in ("test", "clean"): pr_.setdefault((v, "v10", w), []).append(P[w])
            sc.append(pd.DataFrame({"test": "BCN_E2", "split": sp, "position": v, "arm": "v10", "image": names[ix["test"]], "label": yy["test"], "present": ps["test"], "p_reversed": P["test"][:, 1], "p_clean": P["clean"][:, 1]}))
    FB = boot.FoldBoot(folds)
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            for b in ("R0", "R7_df"):
                r = FB.contrast(pr_[(v, "v10", w)], pr_[(v, b, w)], alpha=0.05)
                for m in ("auroc", "bacc", "wf1"):
                    rows.append({"test": "BCN E2 protocol (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": "v10", "comparator": b,
                                 "metric": m, **r[m], "primary": False, "verdict": "reported"})
    pd.DataFrame(rows).to_csv(RES / "location.csv", index=False); pd.concat(sc).to_csv(RES / "location_scores.csv.gz", index=False)
    pd.DataFrame(log).to_csv(RES / "location_choices.csv", index=False); print("V10_LOC_DONE", flush=True)


if __name__ == "__main__":
    {"tokens": lambda: tokens(sys.argv[2]), "dev": dev, "select": select, "ext": ext, "score": score, "loc": loc}[sys.argv[1]]()

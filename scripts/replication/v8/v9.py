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


# ------------------------------------------------------------------ confirmation (after freezing; each test set scored once)
def _conf_common():
    import v8conf as V8, e6, e7
    sys.path.insert(0, str(C.ROOT / "scripts/replication/p27_padufes")); import evaluate as P27
    return V8, e6, e7, P27


def frozen_lr():
    return float(json.load(open(RES / "frozen.json"))["config"]["lr"])


def _once(name):
    m = RES / "scored"; m.mkdir(exist_ok=True); f = m / f"{name}.done"
    if f.exists(): print("REFUSED: already scored", name, flush=True); sys.exit(2)
    f.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


def _append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def ham_io():
    V8, e6, e7, P27 = _conf_common()
    h = pd.read_csv(e6.CSV); Mh = e6.masks(h); Mh = {n: (m if m.sum() else np.ones_like(m)) for n, m in Mh.items()}
    return h, Mh, (lambda n: np.asarray(Image.open(e6.IMG / n).convert("RGB")))


def score():
    """T1, T2, T3 (primary, own Holm family), then T5 (dev adapters on the BCN test folds) and T4 (HAM re-splits)."""
    _once("T1-T5"); V8, e6, e7, P27 = _conf_common(); lr = frozen_lr(); rows, sc, log = [], [], []
    h, Mh, loadh = ham_io(); Y = h.label.to_numpy(); les = h.lesion_id.to_numpy()
    def run(tag, names, load, M, y, idx):
        sets = {s: (names[i], load, [M[n] for n in names[i]]) for s, i in idx.items()}
        P, ch = fit(sets, {s: y[i] for s, i in idx.items()}, lr, f"conf_{tag}"); log.append({"test": tag, **{k: v for k, v in ch.items() if k != "history"}, "history": json.dumps(ch["history"])}); return P
    # T1
    i = {s: np.flatnonzero((h.split == s).to_numpy()) for s in ("train", "val", "test")}; P = run("T1", h.image.to_numpy(), loadh, Mh, Y, i)
    gp = [p for p in sorted(e6.OUT.rglob("*.csv")) if "probability_class_0" in open(p).readline()]; assert len(gp) == 1, gp
    g = pd.read_csv(gp[0]); g["image"] = g.filename.astype(str).str.split("/").str[-1]; g = g.set_index("image").loc[h.image.to_numpy()[i["test"]]]
    Pg = g[[f"probability_class_{c}" for c in range(7)]].to_numpy(); yt = Y[i["test"]]; assert (g.true_label.to_numpy() == yt).all()
    r = boot.FoldBoot([(yt, les[i["test"]])]).contrast([P["test"]], [Pg], alpha=0.05)
    g6 = json.load(open(C.RES / "e6_gate.json"))
    rows.append({"test": "T1", "dataset": "HAM10000", "comparator": "PanDerm-L linear probe (their code)", "arm": "v9", "metric": "wf1", "gate_reproduced": bool(g6["reproduced_0.05"]), **r["wf1"]})
    sc.append(pd.DataFrame({"test": "T1", "arm": "v9", "image": h.image.to_numpy()[i["test"]], "label": yt, **{f"p{c}": P["test"][:, c] for c in range(7)}}))
    # T2 / T3
    G = pd.read_csv(C.RES / "e7_gate.csv"); md = pd.read_csv(P27.W / "table.csv"); Mp_all = np.load(P27.W / "masks224.npy"); Mp = {n: Mp_all[j] for j, n in enumerate(md.img_id)}
    for test, ds in (("T2", "HAM"), ("T3", "PAD")):
        if ds == "HAM": d, _ = e7.ham_frame(); load, M = loadh, Mh; clus = d.lesion_id.to_numpy()
        else:
            d = pd.read_csv(e7.DATA["PAD"]); d["image"] = d.image_path.str.split("/").str[-1]; load, M = P27.load, Mp; clus = d.image.str.split("_").str[1].to_numpy()
        i = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; P = run(test, d.image.to_numpy(), load, M, d.label.to_numpy(), i)
        names = d.image.to_numpy()[i["test"]]; yt = d.label.to_numpy()[i["test"]]; FB = boot.FoldBoot([(yt, clus[i["test"]])])
        for mo in e7.MODELS:
            Pd = e7.probs_of(pd.read_csv(e7.OUT / f"gate_{ds}_{mo}_pred.csv"), names); rep = bool(G[(G.dataset == ds) & (G.model == mo)]["reproduced_0.05"].iloc[0])
            r = FB.contrast([P["test"]], [Pd], alpha=0.05)["err"]
            rows.append({"test": test, "dataset": ds, "comparator": f"{mo} linear probe (their code)", "arm": "v9", "metric": "accuracy", "gate_reproduced": rep,
                         "val_a": 1 - r["val_a"], "val_b": 1 - r["val_b"], "diff": -r["diff"], "lo": -r["hi"], "hi": -r["lo"], "lo95": -r["hi95"], "hi95": -r["lo95"], "p": r["p"]})
        sc.append(pd.DataFrame({"test": test, "arm": "v9", "image": names, "label": yt, **{f"p{c}": P["test"][:, c] for c in range(P["test"].shape[1])}}))
    R = pd.DataFrame(rows); fam = R.gate_reproduced.astype(bool); R["p_holm"] = np.nan
    if fam.any(): R.loc[fam, "p_holm"] = V8.holm(R.loc[fam, "p"])
    R["verdict"] = np.where(~fam, "descriptive (gate not reproduced)", np.where((R["diff"] > 0) & (R.p_holm < 0.05), "beaten", "not beaten"))
    R.to_csv(RES / "confirmation_T1-T3.csv", index=False); pd.concat(sc).to_csv(RES / "confirmation_T1-T3_scores.csv.gz", index=False)
    pd.DataFrame(log).to_csv(RES / "confirmation_choices.csv", index=False); print(R.to_string(), flush=True); print("V9_T123_DONE", flush=True)
    # T5: development adapters of the frozen lr on the BCN test folds (never read before) vs R0 (E1)
    df, M, load = bcn(); fo = C.fold_ids(df); Yb = df.label.to_numpy(); names = df.image.to_numpy(); E1 = pd.read_csv(C.ROOT / "results/v7l_p1/e1_scores.csv.gz")
    pa, pb, folds, sc5 = [], [], [], []; K = int(Yb.max()) + 1
    for k in range(5):
        ix = C.split_idx(df, fo, f"rs{k}"); t = ix["test"]
        p = predict_saved(f"dev_lr{lr:g}_rs{k}", {"test": (names[t], load, [M[n] for n in names[t]])}, K)["test"]
        e = E1[(E1.arm == "R0") & (E1.split == f"rs{k}")].set_index("image").loc[names[t]]; pa.append(p); pb.append(e[[f"p{c}" for c in range(K)]].to_numpy()); folds.append((Yb[t], df.lesion_id.to_numpy()[t]))
        sc5.append(pd.DataFrame({"test": "T5", "split": f"rs{k}", "arm": "v9", "image": names[t], "label": Yb[t], **{f"p{c}": p[:, c] for c in range(K)}}))
    r = boot.FoldBoot(folds).contrast(pa, pb, alpha=0.05)
    _append(RES / "confirmation_T4-T5.csv", [{"test": "T5", "dataset": "BCN20000", "comparator": "R0 (E1)", "arm": "v9", "metric": "wf1", **r["wf1"], "verdict": "reported"}])
    pd.concat(sc5).to_csv(RES / "confirmation_T5_scores.csv.gz", index=False); print("V9_T5_DONE", r["wf1"], flush=True)
    # T4: HAM re-splits vs PanDerm's probe refitted
    from sklearn.model_selection import StratifiedGroupKFold
    fo = np.empty(len(h), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(h)), Y, les)): fo[te] = f
    Lp = np.load(C.FE / "e6_lp.npy").astype(np.float32); pa, pb, folds, sc4 = [], [], [], []
    for k in range(5):
        i = {"test": np.flatnonzero(fo == k), "val": np.flatnonzero(fo == (k + 1) % 10), "train": np.flatnonzero((fo != k) & (fo != (k + 1) % 10))}
        P = run(f"T4_rs{k}", h.image.to_numpy(), loadh, Mh, Y, i); pa.append(P["test"]); pb.append(C.probe(Lp[i["train"]], Y[i["train"]], {"test": Lp[i["test"]]})["test"])
        folds.append((Y[i["test"]], les[i["test"]])); sc4.append(pd.DataFrame({"test": "T4", "split": f"rs{k}", "arm": "v9", "image": h.image.to_numpy()[i["test"]], "label": Y[i["test"]], **{f"p{c}": P["test"][:, c] for c in range(7)}}))
    r = boot.FoldBoot(folds).contrast(pa, pb, alpha=0.05)
    _append(RES / "confirmation_T4-T5.csv", [{"test": "T4", "dataset": "HAM10000", "comparator": "PanDerm probe refitted (R0)", "arm": "v9", "metric": "wf1", **r["wf1"], "verdict": "reported"}])
    pd.concat(sc4).to_csv(RES / "confirmation_T4_scores.csv.gz", index=False); pd.DataFrame(log).to_csv(RES / "confirmation_choices.csv", index=False); print("V9_T4_DONE", r["wf1"], flush=True)


def loc():
    """PAD E5 location re-run (beaten rule), then the BCN E2 protocol (reported)."""
    _once("location"); V8, e6, e7, P27 = _conf_common(); lr = frozen_lr(); rows, sc, log = [], [], []
    need, d = V8.pad_loc_needed(); md = pd.read_csv(P27.W / "table.csv"); Mp_all = np.load(P27.W / "masks224.npy"); Mp = {n: Mp_all[j] for j, n in enumerate(md.img_id)}
    place = pd.read_pickle(P27.W / "place.pkl"); gi = {n: i for i, n in enumerate(md.img_id)}; pi = np.load(P27.W / "present_idx.npy"); ppos = {md.img_id[i]: j for j, i in enumerate(pi)}
    L0 = np.load(P27.W / "lp.npy").astype(np.float32); idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.mal.to_numpy()[i] for s, i in idx.items()}
    nm = d.img_id.to_numpy(); pres = {s: (d.present_e5 if s == "val" else d.present).to_numpy()[idx[s]] for s in idx}; pt = d.patient_id.to_numpy(); out = {}
    for v in ("outside", "inside"):
        load = lambda key, v=v: (P27.render(P27.load(key[:-2]), place[key[:-2]][v]) if key.endswith("|1") else P27.load(key[:-2]))
        keys = lambda s, disc=True: np.array([f"{n}|{int(bool(p) and disc)}" for n, p in zip(nm[idx[s]], pres[s])])
        sets = {s: (keys(s), load, [Mp[n] for n in nm[idx[s]]]) for s in idx}; sets["clean"] = (keys("test", False), load, [Mp[n] for n in nm[idx["test"]]])
        P, ch = fit(sets, {**y, "clean": y["test"]}, lr, f"conf_PAD_E5_{v}"); log.append({"test": f"PAD_E5_{v}", **{k: v_ for k, v_ in ch.items() if k != "history"}})
        Ld = np.load(P27.W / f"loc_lp_{v}.npy").astype(np.float32)
        lp = lambda s, disc=True: np.stack([Ld[ppos[n]] if disc and p else L0[gi[n]] for n, p in zip(nm[idx[s]], pres[s])]).astype(np.float32)
        Q = C.probe(lp("train"), y["train"], {"test": lp("test"), "clean": lp("test", False)}); out[(v, "v9")] = P; out[(v, "probe")] = Q
        for a, X in (("v9", P), ("probe", Q)):
            sc.append(pd.DataFrame({"test": "PAD_E5", "position": v, "arm": a, "image": nm[idx["test"]], "label": y["test"], "present": pres["test"], "p_reversed": X["test"][:, 1], "p_clean": X["clean"][:, 1]}))
    FB = boot.FoldBoot([(y["test"], pt[idx["test"]])])
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            r = FB.contrast([out[(v, "v9")][w]], [out[(v, "probe")][w]], alpha=0.05)
            for m in ("auroc", "bacc", "wf1"):
                pr = v == "inside" and w == "test" and m == "auroc"
                rows.append({"test": "PAD-UFES-20 E5 location (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": "v9",
                             "comparator": "PanDerm probe refitted", "metric": m, **r[m], "primary": pr,
                             "verdict": ("beaten" if r[m]["lo"] > 0 and r[m]["diff"] > 0 else "not beaten") if pr else "reported"})
    _append(RES / "location.csv", rows); pd.concat(sc).to_csv(RES / "location_PAD_scores.csv.gz", index=False); print("V9_PAD_LOC_DONE", flush=True); rows = []; sc = []
    # BCN, E2 protocol (training-environment validation), reported
    import location as LOC
    from wtss.synthetic import presence_vector
    df, M, _ = bcn(); fo = C.fold_ids(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv").set_index("image"); feas = pd.read_csv(C.FE / "disc_table.csv").feasible.to_numpy()
    E2 = pd.read_csv(C.ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[E2.validation == "train_env"]; pr = {}; folds = []
    for k in range(5):
        sp = f"rs{k}"; idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, sp).items()}; yy = {s: Yb[i] for s, i in idx.items()}
        pres = {"train": presence_vector(names[idx["train"]], yy["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], yy["val"], 0, "train_corr"),
                "test": presence_vector(names[idx["test"]], yy["test"], 0, "test_rev")}; folds.append((yy["test"], les[idx["test"]]))
        for v, (cx, cy) in (("outside", ("ox", "oy")), ("inside", ("ix", "iy"))):
            load = lambda key, cx=cx, cy=cy: (LOC.render(key[:-2], (int(tab.at[key[:-2], cx]), int(tab.at[key[:-2], cy]))) if key.endswith("|1") else np.asarray(Image.open(C.IMG / key[:-2]).convert("RGB")))
            keys = lambda s, disc=True: np.array([f"{n}|{int(bool(p) and disc)}" for n, p in zip(names[idx[s]], pres[s])])
            sets = {s: (keys(s), load, [M[n] for n in names[idx[s]]]) for s in idx}; sets["clean"] = (keys("test", False), load, [M[n] for n in names[idx["test"]]])
            P, ch = fit(sets, {**yy, "clean": yy["test"]}, lr, f"conf_BCN_E2_{sp}_{v}"); log.append({"test": f"BCN_E2_{sp}_{v}", **{k_: v_ for k_, v_ in ch.items() if k_ != "history"}})
            e = E2[(E2.split == sp) & (E2.position == v)]
            for a in ("R0", "R7_df"):
                ea = e[e.arm == a].set_index("image").loc[names[idx["test"]]]; pr.setdefault((v, a, "test"), []).append(np.c_[1 - ea.p_reversed, ea.p_reversed]); pr.setdefault((v, a, "clean"), []).append(np.c_[1 - ea.p_clean, ea.p_clean])
            for w in ("test", "clean"): pr.setdefault((v, "v9", w), []).append(P[w])
            sc.append(pd.DataFrame({"test": "BCN_E2", "split": sp, "position": v, "arm": "v9", "image": names[idx["test"]], "label": yy["test"], "present": pres["test"], "p_reversed": P["test"][:, 1], "p_clean": P["clean"][:, 1]}))
    FB = boot.FoldBoot(folds)
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            for b in ("R0", "R7_df"):
                r = FB.contrast(pr[(v, "v9", w)], pr[(v, b, w)], alpha=0.05)
                for m in ("auroc", "bacc", "wf1"):
                    rows.append({"test": "BCN E2 protocol (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": "v9", "comparator": b,
                                 "metric": m, **r[m], "primary": False, "verdict": "reported"})
    _append(RES / "location.csv", rows); pd.concat(sc).to_csv(RES / "location_BCN_scores.csv.gz", index=False); pd.DataFrame(log).to_csv(RES / "location_choices.csv", index=False)
    print("V9_LOC_DONE", flush=True)


if __name__ == "__main__":
    {"dev": dev, "select": select, "score": score, "loc": loc}[sys.argv[1]]()

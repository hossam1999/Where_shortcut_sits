"""Pewton et al. (CMPB 2024) classifier, PyTorch port (their training code is not released; paper Sec. 3.3 + Keras defaults):
InceptionResNetV2 (timm, 54.3 M params = Keras), NO pre-trained weights, Keras-style init (glorot-uniform kernels, zero bias,
BN momentum 0.99 -> torch 0.01, eps 1e-3); input = RGB / 255 (their ImageDataGenerator(rescale=1/255)), 224 x 224, no
augmentation; SGD (Keras default lr 0.01, momentum 0), batch 64, shuffled; categorical cross-entropy on 2 softmax outputs
(class_mode='categorical': classes in alphabetical folder order mel=0, oth=1); max 200 epochs, early stopping patience 10 on
val accuracy, best-val-accuracy weights kept. Scores every test set once with the best weights.

    python scripts/replication/p23_pewton/train.py <clean|binary|realistic> <seed>
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image
from sklearn.metrics import roc_auc_score
W = Path("/workspace/data/p23_pewton"); RES = Path(__file__).resolve().parents[3] / "results/replication/pewton"


class DS(torch.utils.data.Dataset):
    def __init__(self, df, root): self.n, self.y, self.root = df.img_name.tolist(), df.y.tolist(), root
    def __len__(self): return len(self.n)
    def __getitem__(self, k):
        x = torch.from_numpy(np.asarray(Image.open(self.root / self.n[k]).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)
        return x, self.y[k]


def keras_init(m):
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None: nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.BatchNorm2d):
            mod.momentum, mod.eps = 0.01, 1e-3


@torch.no_grad()
def predict(model, df, root):
    model.eval(); out = []
    for x, _ in torch.utils.data.DataLoader(DS(df, root), batch_size=128, num_workers=4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.softmax(model(x.cuda()).float(), 1)[:, 0].cpu())   # P(mel)
    return torch.cat(out).numpy()


def metrics(y_mel, p):
    pred = p >= 0.5; t = y_mel.astype(bool)
    tp, tn = (pred & t).sum(), (~pred & ~t).sum(); fp, fn = (pred & ~t).sum(), (~pred & t).sum()
    prec = tp / max(tp + fp, 1); tpr = tp / max(tp + fn, 1)
    return {"acc": float((pred == t).mean()), "tpr": float(tpr), "tnr": float(tn / max(tn + fp, 1)), "precision": float(prec),
            "f1": float(2 * prec * tpr / max(prec + tpr, 1e-12)), "auc": float(roc_auc_score(t, p)), "n": int(len(t))}


if __name__ == "__main__":
    kind, seed = sys.argv[1], int(sys.argv[2]); torch.manual_seed(seed); np.random.seed(seed)
    D = pd.read_csv(W / "all_splits.csv"); have = {p.name for p in (W / "img224").iterdir()}
    D = D[D.img_name.isin(have)].copy(); D["y"] = D.csv.str.endswith("_oth").astype(int)      # mel = 0, oth = 1
    root_tr = W / "img224" if kind == "clean" else W / "sets" / kind
    tr, va = D[D.csv.str.startswith("train")], D[D.csv.str.startswith("val")]
    model = timm.create_model("inception_resnet_v2", pretrained=False, num_classes=2); keras_init(model); model = model.cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.0)
    g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(DS(tr, root_tr), batch_size=64, shuffle=True, num_workers=6, generator=g, persistent_workers=True)
    best, best_ep, wait, log, t = -1, -1, 0, [], time.time()
    for ep in range(200):
        model.train(); tot = n = 0
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item() * len(y); n += len(y)
        pv = predict(model, va, root_tr); m = metrics((va.y == 0).to_numpy(), pv)
        log.append({"epoch": ep, "loss": tot / n, "val_acc": m["acc"], "val_auc": m["auc"]})
        print(f"{kind} s{seed} ep {ep} loss {tot / n:.4f} val_acc {m['acc']:.4f} val_auc {m['auc']:.4f} {time.time() - t:.0f}s", flush=True)
        if m["acc"] > best:
            best, best_ep, wait = m["acc"], ep, 0; state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 10: break
    model.load_state_dict(state)
    if folder := os.environ.get("WTSS_P23_REBUILT"):
        from same_encoder import store_checkpoint
        RES = Path(folder)
        store_checkpoint(model, RES, f"{kind}_seed{seed}")
    out = {"kind": kind, "seed": seed, "best_epoch": best_ep + 1, "best_val_acc": best, "tests": {}}; rows = []
    te = D[D.csv.str.startswith("test")]
    p = predict(model, te, W / "img224"); te = te.assign(p_mel=p)
    out["tests"]["all"] = metrics((te.y == 0).to_numpy(), p)
    for size in ("small", "medium", "large", "oth"):
        s = te[te.csv.str.contains(f"test_{size}_")]; out["tests"][size] = metrics((s.y == 0).to_numpy(), s.p_mel.to_numpy())
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / f"{kind}_seed{seed}.json", "w"), indent=1); pd.DataFrame(log).to_csv(RES / f"{kind}_seed{seed}_log.csv", index=False)
    te[["img_name", "csv", "y", "p_mel"]].assign(kind=kind, seed=seed).to_csv(RES / f"{kind}_seed{seed}_test.csv.gz", index=False)
    print("TEST", kind, seed, json.dumps({k: round(v, 4) for k, v in out["tests"]["all"].items()}), flush=True)

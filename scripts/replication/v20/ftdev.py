"""v20 development (image only): partial fine-tuning of DermFM-Zero-Open (last K blocks + final norm + linear head).
Non-test rows only: trains on E7 PAD 'train', evaluates on E7 PAD 'val' (test rows are dropped at load).  Run in the pinned fork:
    cd /workspace/third_party/DermFM-Zero && PYTHONPATH=src:linear_probe HF_HUB_OFFLINE=1 python <this> <K> <epochs> <lr> [seed]
Prints val accuracy (8-view TTA) every 2 epochs; appends to /workspace/data/v20/ft_dev.csv."""
import os, sys, time, json, math
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import transforms as T
sys.path.insert(0, "/workspace/Where_shortcut_sits/scripts/replication/v13"); sys.path.insert(0, "/workspace/Where_shortcut_sits/scripts/replication/v17")
sys.path.insert(0, os.getcwd())
import v13gr as R
from v17feat import views
W = Path("/workspace/data/v20"); W.mkdir(parents=True, exist_ok=True)
DS_NAME = os.environ.get("V20_DS", "pad-lp")


class DS(torch.utils.data.Dataset):
    def __init__(self, files, y, tf): self.f, self.y, self.tf = files, y, tf
    def __len__(self): return len(self.f)
    def __getitem__(self, i): return self.tf(Image.open(self.f[i]).convert("RGB")), int(self.y[i])


class Dihedral:
    def __call__(self, x):
        k = int(torch.randint(4, (1,))); x = torch.rot90(x, k, dims=[-2, -1])
        return torch.flip(x, dims=[-1]) if torch.rand(1) < 0.5 else x


class Net(nn.Module):
    def __init__(self, m, k):
        super().__init__(); self.v = m.visual; self.head = nn.Linear(1024, k)
    def forward(self, x): p, _ = self.v(x); return self.head(p)


def main(K, epochs, lr, seed=0, bs=32):
    torch.manual_seed(seed); np.random.seed(seed)
    os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ["HF_HUB_OFFLINE"] = "1"
    m, tf_eval = R.model(); d = R.e7_meta(DS_NAME); d = d[d.split != "test"].reset_index(drop=True)
    y = d.label.to_numpy(); ncls = int(y.max()) + 1; tr = d.split.to_numpy() == "train"; va = d.split.to_numpy() == "val"
    tf_train = T.Compose([T.Resize(256, antialias=True), T.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True), T.ColorJitter(0.1, 0.1, 0.1, 0.02),
                          T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3), Dihedral()])
    net = Net(m, ncls).cuda()
    for p_ in net.v.parameters(): p_.requires_grad = False
    blocks = net.v.trunk.blocks; nb = len(blocks); groups = [{"params": net.head.parameters(), "lr": lr * 50}]
    for i in range(nb - K, nb):
        for p_ in blocks[i].parameters(): p_.requires_grad = True
        groups.append({"params": blocks[i].parameters(), "lr": lr * (0.8 ** (nb - 1 - i))})
    for p_ in net.v.trunk.norm.parameters(): p_.requires_grad = True
    groups.append({"params": net.v.trunk.norm.parameters(), "lr": lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.05); base = [g["lr"] for g in groups]
    dl = torch.utils.data.DataLoader(DS(d.file[tr].tolist(), y[tr], tf_train), batch_size=bs, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    dv = torch.utils.data.DataLoader(DS(d.file[va].tolist(), y[va], tf_eval), batch_size=16, num_workers=3, pin_memory=True)
    steps = epochs * len(dl); warm = len(dl); scaler = torch.cuda.amp.GradScaler(); lossf = nn.CrossEntropyLoss(label_smoothing=0.1); st = 0; t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train(); net.v.trunk.blocks[:nb - K].eval()
        for x, t in dl:
            f = min(1.0, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, st / steps)))
            for g, b in zip(opt.param_groups, base): g["lr"] = b * f
            with torch.autocast("cuda", dtype=torch.float16): loss = lossf(net(x.cuda(non_blocking=True)), t.cuda())
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); st += 1
        if ep % 2 == 0 or ep == epochs:
            net.eval(); P = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                for x, t in dv:
                    v = views(x.cuda()); b = v.shape[0]; P.append(torch.softmax(net(v.flatten(0, 1)).float(), -1).view(b, 8, -1).mean(1).cpu())
            P = torch.cat(P).numpy(); acc = int((P.argmax(1) == y[va]).sum())
            r = {"ds": DS_NAME, "K": K, "epochs": epochs, "lr": lr, "seed": seed, "epoch": ep, "val_correct": acc, "val_n": int(va.sum()), "loss": float(loss), "sec": round(time.time() - t0)}
            if ep == epochs: np.save(W / f"valprob_{DS_NAME}_K{K}_e{epochs}_lr{lr}_s{seed}.npy", P)
            print(r, flush=True); pd.DataFrame([r]).to_csv(W / "ft_dev.csv", mode="a", header=not (W / "ft_dev.csv").exists(), index=False)


if __name__ == "__main__":
    a = sys.argv[1:]; main(int(a[0]), int(a[1]), float(a[2]), int(a[3]) if len(a) > 3 else 0)

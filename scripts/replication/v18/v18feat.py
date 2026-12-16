"""v18 multi-scale features (v17 extractor with a different input scale; view-averaged output).  Usage: python <this> {pad|ham} <resize> <crop>
Based on: v17 features (label-free): DermFM-Zero-Open, official eval transform (Resize 256 / CenterCrop 224 / mean = sd = 0.5, fp32), 8 dihedral
views of the 224 input (4 rotations x horizontal flip).  Per view: mean patch token after blocks 6, 9, 12, 15, 18, 21 (pre-norm) and G
(= the official pooled pre-head feature: norm(mean patch token after block 24)).  Run in the pinned fork:
    cd /workspace/third_party/DermFM-Zero && PYTHONPATH=src:linear_probe HF_HUB_OFFLINE=1 python <this> {pad|ham}
Output /workspace/data/v17/{set}.npz: keys, F (n, 8 views, 7 blocks, 1024) float16 [blocks 6..21, G], plus {set}.json checks."""
import json, os, sys, time, hashlib
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "/workspace/Where_shortcut_sits/scripts/replication/v13"); sys.path.insert(0, os.getcwd())
import v13gr as R
W = Path("/workspace/data/v18"); W.mkdir(parents=True, exist_ok=True)
LAYERS = (6, 9, 12, 15, 18, 21)


def views(x):
    out = []
    for f in (False, True):
        y = torch.flip(x, dims=[-1]) if f else x
        for k in range(4): out.append(torch.rot90(y, k, dims=[-2, -1]))
    return torch.stack(out, 1)                              # (b, 8, 3, 224, 224); view 0 = identity


class DS(torch.utils.data.Dataset):
    def __init__(self, files, tf): self.f, self.tf = files, tf
    def __len__(self): return len(self.f)
    def __getitem__(self, i): return self.tf(Image.open(self.f[i]).convert("RGB")), i


def run(name, rs, cr):
    os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ["HF_HUB_OFFLINE"] = "1"
    m, tf0 = R.model(); keys, files, _ = R.sources(name)
    from torchvision import transforms as T
    tf = T.Compose([T.Resize(rs, interpolation=T.InterpolationMode.BILINEAR, antialias=True), T.CenterCrop(cr), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    if os.environ.get("V17_SMOKE"): keys, files = keys[:48], files[:48]
    cap = {}
    hooks = [m.visual.trunk.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].mean(1))) for l in LAYERS]
    n = len(keys); F = np.zeros((n, len(LAYERS) + 1, 1024), np.float16)
    dl = torch.utils.data.DataLoader(DS(files, tf), batch_size=int(os.environ.get("V18_BS", "16")), num_workers=3, pin_memory=True); t0 = time.time()
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            v = views(x.cuda(non_blocking=True)); bs = v.shape[0]; g, _ = m.visual(v.flatten(0, 1))
            out = torch.stack([cap[l] for l in LAYERS] + [g], 1).float().view(bs, 8, len(LAYERS) + 1, 1024)
            assert torch.isfinite(out).all(); F[ix.numpy()] = out.mean(1).cpu().numpy().astype(np.float16)
            if b % 25 == 0: print(name, b * 16, "/", n, f"{time.time() - t0:.0f}s", flush=True)
    for h in hooks: h.remove()
    np.savez(W / f"{name}_{rs}_{cr}.npz", keys=np.array(keys), F=F)
    info = {"set": name, "n": n, "layers": list(LAYERS) + ["G"], "resize": rs, "crop": cr,
            "seconds": round(time.time() - t0), "keys_sha1": hashlib.sha1("\n".join(keys).encode()).hexdigest(),
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30, "utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    json.dump(info, open(W / f"{name}_{rs}_{cr}.json", "w")); print("V17FEAT_DONE", info, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

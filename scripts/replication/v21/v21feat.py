"""v21 development features (label-free): DermFM-Zero-Open tokens pooled by lesion mask.  Official transform, 8 dihedral views (the
14 x 14 mask-coverage grid is rotated / flipped with the image).  For blocks 15, 18, 21 and 24: coverage-weighted mean patch token
(lesion) and (1 - coverage)-weighted mean (surroundings); block 24 also passed through the final norm (as G).  Averaged over views.
Images whose crop holds < 1 patch of lesion coverage fall back to the whole-image mean for the lesion vectors (flagged).
    cd /workspace/third_party/DermFM-Zero && PYTHONPATH=src:linear_probe HF_HUB_OFFLINE=1 python <this> {pad|ham}
Output /workspace/data/v21/{set}.npz: keys, F (n, 2 regions, 4 blocks, 1024) float16, fallback, cov_sum."""
import os, sys, time, hashlib, json
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "/workspace/Where_shortcut_sits/scripts/replication/v13"); sys.path.insert(0, "/workspace/Where_shortcut_sits/scripts/replication/v17")
sys.path.insert(0, os.getcwd())
import v13gr as R, contrast as K
from v17feat import views
W = Path("/workspace/data/v21"); W.mkdir(parents=True, exist_ok=True); LAYERS = (15, 18, 21)


class DS(torch.utils.data.Dataset):
    def __init__(self, keys, files, ml, tf): self.k, self.f, self.ml, self.tf, self.mt = keys, files, ml, tf, K.mask_transform()
    def __len__(self): return len(self.k)
    def __getitem__(self, i):
        m, fb = self.ml(self.k[i]); cov = torch.as_tensor(K.mask_coverage(m, self.mt), dtype=torch.float32).view(1, 14, 14)
        return self.tf(Image.open(self.f[i]).convert("RGB")), cov, i


def run(name):
    os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ["HF_HUB_OFFLINE"] = "1"
    m, tf = R.model(); keys, files, ml = R.sources(name)
    if os.environ.get("V21_SMOKE"): keys, files = keys[:48], files[:48]
    cap = {}
    hooks = [m.visual.trunk.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :])) for l in LAYERS]
    n = len(keys); F = np.zeros((n, 2, 4, 1024), np.float16); fbk = np.zeros(n, bool); cs = np.zeros(n)
    dl = torch.utils.data.DataLoader(DS(keys, files, ml, tf), batch_size=16, num_workers=3, pin_memory=True); t0 = time.time()
    with torch.inference_mode():
        for b, (x, cov, ix) in enumerate(dl):
            v = views(x.cuda(non_blocking=True)); bs = v.shape[0]; cv = views(cov.cuda()).view(bs * 8, 196)   # same dihedral ops on the grid
            _, tok = m.visual(v.flatten(0, 1)); toks = [cap[l] for l in LAYERS] + [tok]
            s = cv.sum(1, keepdim=True); fb = (s < 1.0).view(bs, 8)[:, 0]
            wl = torch.where(s < 1.0, torch.full_like(cv, 1 / 196), cv / s.clamp_min(1e-6)); wb = (1 - cv) / (1 - cv).sum(1, keepdim=True).clamp_min(1e-6)
            out = []
            for j, t in enumerate(toks):
                les = torch.einsum("np,npd->nd", wl, t.float()); bg = torch.einsum("np,npd->nd", wb, t.float())
                if j == len(toks) - 1: les, bg = m.visual.trunk.norm(les), m.visual.trunk.norm(bg)
                out.append(torch.stack([les, bg], 1))
            out = torch.stack(out, 2).view(bs, 8, 2, 4, 1024).mean(1); assert torch.isfinite(out).all()
            F[ix.numpy()] = out.cpu().numpy().astype(np.float16); fbk[ix.numpy()] = fb.cpu().numpy(); cs[ix.numpy()] = s.view(bs, 8)[:, 0].cpu().numpy()
            if b % 25 == 0: print(name, b * 16, "/", n, f"{time.time() - t0:.0f}s", flush=True)
    for h in hooks: h.remove()
    np.savez(W / f"{name}.npz", keys=np.array(keys), F=F, fallback=fbk, cov_sum=cs)
    info = {"set": name, "n": n, "fallback": int(fbk.sum()), "seconds": round(time.time() - t0), "keys_sha1": hashlib.sha1("\n".join(keys).encode()).hexdigest()}
    json.dump(info, open(W / f"{name}.json", "w")); print("V21FEAT_DONE", info, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

"""A73 Amendments 4 / 5 — vF-img-PD whole-image features (label-free), PanDerm-L only (PanDerm's released checkpoint, their eval
transform via their get_encoder('PanDerm_Large_LP')).  Per image, 8 dihedral views of the 224 input (4 rotations x horizontal flip, as
v17); per view: mean patch token after blocks 15, 18, 21 of 24 (pre-norm, as v17) and the final pooled feature = PanDerm's
forward_features(x, is_train=False) (exactly the feature their linear_eval.py probes).  Stored: the 8-view mean, float16.
    python pdfeat.py <set> [<set> ...]
Sets: s3_HIBA, s3_MSKCC, s3_PATCH16, s3_Dermnet (Step 3 tables); ham (HAM_clean, all 10,015); pad (PAD-UFES-20, T3 / PanDerm archive
images); padloc_clean / padloc_inside / padloc_outside (Step 1b E5 PNGs); and every a3feat.py set (bcn, cbdebug, epvt, bcnloc_*,
cbd224, cbdloc_*, hamloc_*).  Output /workspace/data/final/pd/<set>.npz: keys, F (n, 4, 1024) = [L15, L18, L21, G]."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "arm_v3"), str(REP / "v7l_p1"), str(REP / "v13"), str(REP / "v17")]
OUT = Path("/workspace/data/final/pd"); OUT.mkdir(parents=True, exist_ok=True)
LAYERS = (15, 18, 21)


def loaders(name):
    if name.startswith("s3_"):
        import s3prep as P
        t = P.load_table(name[3:]); fm = dict(zip(t.image, t.file)); return list(t.image), (lambda n: np.asarray(Image.open(fm[n]).convert("RGB")))
    if name == "ham":
        import e6
        h = pd.read_csv(e6.CSV); return list(h.image), (lambda n: np.asarray(Image.open(e6.IMG / n).convert("RGB")))
    if name == "pad":
        root = Path("/workspace/data/p1_dermfmzero/lp/linear_probe/pad-lp/images")
        d = pd.read_csv("/workspace/data/p1_dermfmzero/lp/linear_probe/pad-lp/meta.csv"); keys = list(d.image_path.str.split("/").str[-1])
        return keys, (lambda n: np.asarray(Image.open(root / n).convert("RGB")))
    if name.startswith("padloc_"):
        L = Path("/workspace/data/final/loc") / name.split("_")[1]; fl = sorted(L.glob("*.png"))
        return [f.name for f in fl], (lambda n: np.asarray(Image.open(L / n).convert("RGB")))
    import a3feat
    return a3feat.loaders(name)


class DS(torch.utils.data.Dataset):
    def __init__(self, keys, load, tf): self.k, self.load, self.tf = keys, load, tf
    def __len__(self): return len(self.k)
    def __getitem__(self, i): return self.tf(Image.fromarray(np.ascontiguousarray(self.load(self.k[i])))), i


def run(name):
    import armv3, v17feat as F17
    if (OUT / f"{name}.npz").exists(): print("exists", name, flush=True); return
    m, tf = armv3._encoder(); assert len(m.blocks) == 24; keys, load = loaders(name); cap = {}
    hooks = [m.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1))) for l in LAYERS]
    F = np.zeros((len(keys), 4, 1024), np.float16); t0 = time.time()
    dl = torch.utils.data.DataLoader(DS(keys, load, tf), batch_size=12, num_workers=4, pin_memory=True, prefetch_factor=4)
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            v = F17.views(x.cuda(non_blocking=True)); bs = v.shape[0]; g = m.forward_features(v.flatten(0, 1), is_train=False).float()
            out = torch.stack([cap[l] for l in LAYERS] + [g], 1).view(bs, 8, 4, -1).mean(1)
            assert out.shape[-1] == 1024 and torch.isfinite(out).all(); F[ix.numpy()] = out.cpu().numpy().astype(np.float16)
            if b % 200 == 0: print(name, b * 12, "/", len(keys), f"{time.time() - t0:.0f}s", flush=True)
    for h in hooks: h.remove()
    np.savez(OUT / f"{name}.npz", keys=np.array(keys, dtype=str), F=F); print("PDFEAT_DONE", name, F.shape, f"{(time.time() - t0) / len(keys):.3f} s/img", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]: run(s)

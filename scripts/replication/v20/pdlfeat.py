"""Image-only development: frozen PanDerm-Large features for E7 PAD / HAM images, D4 (8-view) averaged.  Per image 4 vectors (as
p26_panderm/feats5.py): [CLS last, mean patch last, CLS avg last-4, mean patch avg last-4], each through the final norm.
Output /workspace/data/v20/{set}_pdl.npz (keys, F (n, 4, 1024) float16).  Label-free."""
import os, sys, types, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
PD = "/workspace/third_party/PanDerm/classification"; sys.path.insert(0, PD); os.chdir(PD)
from models.builder import get_encoder
E7 = Path("/workspace/data/p1_dermfmzero/lp"); W = Path("/workspace/data/v20"); W.mkdir(parents=True, exist_ok=True)
name = sys.argv[1]; d = pd.read_csv(E7 / f"linear_probe/{'pad-lp' if name == 'pad' else 'HAM-official-7-lp'}/meta.csv")
keys = [Path(p).name for p in d.image_path]; files = [str(E7 / p.replace("data/", "", 1)) for p in d.image_path]
model, tf = get_encoder(types.SimpleNamespace(pretrained_checkpoint="/workspace/data/p26_panderm/ckpt/panderm_ll_data6_checkpoint-499.pth"), "PanDerm_Large_LP")
model = model.cuda().eval()


@torch.inference_mode()
def enc(x):
    x = model.patch_embed(x); x = torch.cat((model.cls_token.expand(x.shape[0], -1, -1), x), 1)
    if model.pos_embed is not None: x = x + model.pos_embed.expand(x.shape[0], -1, -1).type_as(x)
    rpb = model.rel_pos_bias() if model.rel_pos_bias is not None else None; hs = []
    for i, blk in enumerate(model.blocks):
        x = blk(x, rel_pos_bias=rpb)
        if i >= len(model.blocks) - 4: hs.append(model.norm(x))
    a = torch.stack(hs).mean(0); h = hs[-1]
    return torch.stack([h[:, 0], h[:, 1:].mean(1), a[:, 0], a[:, 1:].mean(1)], 1)


D4 = [lambda t, k=k, f=f: torch.rot90(t.flip(-1) if f else t, k, (-2, -1)) for f in (0, 1) for k in range(4)]
F = np.zeros((len(keys), 4, 1024), np.float16); t0 = time.time()
for i in range(0, len(keys), 32):
    x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i:i + 32]]).cuda(); acc = 0
    for T in D4: acc = acc + enc(T(x)).float()
    F[i:i + 32] = (acc / 8).cpu().numpy().astype(np.float16)
    if i % 640 == 0: print(name, i, f"{time.time() - t0:.0f}s", flush=True)
np.savez(W / f"{name}_pdl.npz", keys=np.array(keys), F=F); print("PDL_DONE", name, len(keys), f"{time.time() - t0:.0f}s", flush=True)

"""Round 5 features (README): frozen PanDerm-Large, original and lesion-masked view, TTA off / D4-averaged; per image 4 vectors:
[CLS last, mean patch last, CLS avg last-4, mean patch avg last-4] (each block output through the final norm). The LP feature
(their forward_features) = CLS last; checked against feats.npz."""
import os, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "src"))
from arms import apply_mask
PD = "/workspace/third_party/PanDerm/classification"; sys.path.insert(0, PD); os.chdir(PD)
from models.builder import get_encoder
W = Path("/workspace/data/p26_panderm"); IMG = W / "bcn/BCN20000/images"
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); M = dict(np.load(W / "masks224.npz")); N = len(df)
model, tf = get_encoder(types.SimpleNamespace(pretrained_checkpoint=str(W / "ckpt/panderm_ll_data6_checkpoint-499.pth")), "PanDerm_Large_LP")
model = model.cuda().eval()
out = np.lib.format.open_memmap(W / "feats5.npy", mode="w+", dtype=np.float16, shape=(2, 2, N, 4, 1024))  # tta, view, image, comp, dim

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
for v, view in enumerate(("plain", "masked")):
    for i in range(0, N, 32):
        names = df.image.iloc[i:i + 32]; ims = [Image.open(IMG / n).convert("RGB") for n in names]
        if view == "masked": ims = [apply_mask(im, M[n]) for im, n in zip(ims, names)]
        x = torch.stack([tf(im) for im in ims]).cuda()
        f0 = enc(x); acc = f0.clone()
        for T in D4[1:]: acc += enc(T(x))
        out[0, v, i:i + len(names)] = f0.cpu().numpy(); out[1, v, i:i + len(names)] = (acc / 8).cpu().numpy()
        if i == 0 and view == "plain":
            ref = np.load(W / "feats.npz")["panderm_plain"][:32]; print("max|cls_last - LP feature|", np.abs(f0[:, 0].cpu().numpy() - ref).max(), flush=True)
        if i % 3200 == 0: print(view, i, flush=True)
out.flush(); print("FEATS5_DONE", flush=True)

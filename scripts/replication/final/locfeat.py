"""A73 Step 1b features (label-free) on the E5 location images (/workspace/data/final/loc/{clean,outside,inside}/*.png):
  dfz  - DermFM-Zero, v17's extraction exactly (official eval transform, 8 dihedral views, blocks 6..21 + G; view 0 G = Open's feature)
  dl:<model> - DermLIP encode_image features through Derm1M's own dataloader / extractor (as dlfeat.py)
Run dfz from /workspace/third_party/DermFM-Zero (PYTHONPATH=src), dl from /workspace/third_party/Derm1M/linear_probe (PYTHONPATH=../src).
Output /workspace/data/final/loc/feat_{kind}_{set}.npz (keys = image file names, F or X)."""
import os, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch
L = Path("/workspace/data/final/loc")


def files(s): return sorted(str(p) for p in (L / s).glob("*.png"))


def dfz(s):
    sys.path.insert(0, "/workspace/Where_shortcut_sits/scripts/replication/v17"); import v17feat as F17
    m, tf = F17.R.model(); fl = files(s); cap = {}
    hooks = [m.visual.trunk.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].mean(1))) for l in F17.LAYERS]
    F = np.zeros((len(fl), 8, len(F17.LAYERS) + 1, 1024), np.float16)
    dl = torch.utils.data.DataLoader(F17.DS(fl, tf), batch_size=16, num_workers=3, pin_memory=True)
    with torch.inference_mode():
        for x, ix in dl:
            v = F17.views(x.cuda(non_blocking=True)); bs = v.shape[0]; g, _ = m.visual(v.flatten(0, 1))
            out = torch.stack([cap[l] for l in F17.LAYERS] + [g], 1).float().view(bs, 8, len(F17.LAYERS) + 1, 1024)
            assert torch.isfinite(out).all(); F[ix.numpy()] = out.cpu().numpy().astype(np.float16)
    for h in hooks: h.remove()
    keys = [Path(f).stem + ".png" for f in fl]; np.savez(L / f"feat_dfz_{s}.npz", keys=np.array(keys), F=F); print("LOCFEAT_DONE dfz", s, F.shape, flush=True)


def dl(model, s):
    sys.path.insert(0, os.getcwd())
    from models.builder import get_encoder
    from datasets.derm_data import Derm_Dataset
    from panderm_model.downstream.extract_features import extract_features_from_dataloader
    MODELS = {"DermLIP_ViT-B-16": "open_clip_hf-hub:redlessone/DermLIP_ViT-B-16", "DermLIP_PanDerm-B": "open_clip_hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256"}
    fl = files(s); df = pd.DataFrame({"image_path": fl, "label": 0, "split": "test"})
    m, tf = get_encoder(MODELS[model]); m = m.eval().cuda()
    d = torch.utils.data.DataLoader(Derm_Dataset(df=df, root="", image_key="image_path", test=True, transforms=tf), batch_size=200, shuffle=False, num_workers=3)
    out = extract_features_from_dataloader(types.SimpleNamespace(model=MODELS[model], batch_size=200), m, d)
    X = np.asarray(out["embeddings"], np.float32); assert len(X) == len(fl) and np.isfinite(X).all()
    keys = [Path(f).stem + ".png" for f in fl]; np.savez(L / f"feat_{model}_{s}.npz", keys=np.array(keys), X=X); print("LOCFEAT_DONE", model, s, X.shape, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "dfz": dfz(sys.argv[2])
    else: dl(sys.argv[2], sys.argv[3])

"""A73 Step 1a: frozen DermLIP ViT-B/16 and PanDerm-B image features for every E7 HAM / PAD image, extracted with Derm1M's own code
path (get_encoder + extract_features_from_dataloader = model.encode_image on their eval transform), exactly as linear_eval.py does.
Run from /workspace/third_party/Derm1M/linear_probe (PYTHONPATH=../src).  Output /workspace/data/final/{model}_{set}.npz (keys, X)."""
import sys, os, types
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.getcwd())
from models.builder import get_encoder
from datasets.derm_data import Derm_Dataset
from panderm_model.downstream.extract_features import extract_features_from_dataloader
MODELS = {"DermLIP_ViT-B-16": "open_clip_hf-hub:redlessone/DermLIP_ViT-B-16", "DermLIP_PanDerm-B": "open_clip_hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256"}
CSV = {"pad": "../data/linear_probe/pad-lp/meta.csv", "ham": "../data/linear_probe/HAM-official-7-lp/meta.csv"}
W = Path("/workspace/data/final")
name, ds = sys.argv[1], sys.argv[2]
df = pd.read_csv(CSV[ds]).assign(split="test")
model, tf = get_encoder(MODELS[name]); model = model.eval().cuda()
dl = torch.utils.data.DataLoader(Derm_Dataset(df=df, root="../", image_key="image_path", test=True, transforms=tf), batch_size=200, shuffle=False, num_workers=3)
out = extract_features_from_dataloader(types.SimpleNamespace(model=MODELS[name], batch_size=200), model, dl)
X = np.asarray(out["embeddings"], np.float32); fn = [Path(str(f)).name for f in out["filenames"]]; keys = [Path(p).name for p in df.image_path]
assert fn == keys and len(X) == len(df) and np.isfinite(X).all(), (len(fn), len(keys))
np.savez(W / f"{name}_{ds}.npz", keys=np.array(keys), X=X); print("DLFEAT_DONE", name, ds, X.shape, flush=True)

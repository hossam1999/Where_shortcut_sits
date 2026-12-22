"""A74 Step 0: one PanDerm-L batch (pdfeat's batch: 12 images x 8 dihedral views) on the GPU and on the CPU, through pdfeat's W path and
armv3's [CLS || mean patch] path (the pooling of the masked view).  Label-free.   python gpu_cpu_check.py <image folder> <out.json>"""
import copy, glob, json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(ROOT / "scripts/replication/final"), str(ROOT / "src")]
import pdfeat, armv3, v17feat as F17
torch.set_num_threads(12)
m, tf = armv3._encoder(); files = sorted(f for f in glob.glob(sys.argv[1] + "/*") if f.lower().endswith((".jpg", ".png")))[:12]
x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files]); assert len(x) == 12


def feats(model, x):
    cap = {}; hooks = [model.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1))) for l in pdfeat.LAYERS]
    with torch.inference_mode():
        v = F17.views(x); g = model.forward_features(v.flatten(0, 1), is_train=False).float()
        w = torch.stack([cap[l] for l in pdfeat.LAYERS] + [g], 1).view(len(x), 8, 4, -1).mean(1)
        for h in hooks: h.remove()
        c = sum(armv3._clsmean4(model, T(x)) for T in armv3.D4) / 8
    return w.cpu().numpy().astype(np.float64), c.float().cpu().numpy().astype(np.float64)


wg, cg = feats(m, x.cuda()); mc = copy.deepcopy(m).cpu().float(); wc, cc = feats(mc, x)
r = {"images": len(files), "forward_passes": 2 * 8 * len(files), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
for k, a, b in (("W", wg, wc), ("cls_mean", cg, cc)):
    d = np.abs(a - b); cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    r[k] = {"max_abs_diff": float(d.max()), "max_abs_value": float(np.abs(b).max()), "relative": float(d.max() / np.abs(b).max()), "min_cosine": float(cos.min()),
            "float16_step_at_max_value": float(np.spacing(np.float16(np.abs(b).max())))}
Path(sys.argv[2]).write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))

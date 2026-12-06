"""Run PanDerm's run_class_finetuning.py unchanged, except (README round 4): best checkpoint kept in RAM instead of on disk,
wandb disabled; with ARM=roi, the thesis ROI component (train: masked view with p = 0.5; eval: logits averaged over the
original and lesion-masked view)."""
import os, sys, runpy, random
import numpy as np, torch
from PIL import Image
os.environ["WANDB_MODE"] = "disabled"
PD = "/workspace/third_party/PanDerm/classification"; sys.path.insert(0, PD); os.chdir(PD)
import timm.optim.nadam, timm.optim.radam  # timm 1.x renamed these legacy optimisers; unused (opt = adamw), import-only shim
timm.optim.nadam.Nadam = timm.optim.nadam.NAdamLegacy; timm.optim.radam.RAdam = timm.optim.radam.RAdamLegacy
import furnace.utils as U
import furnace.engine_for_finetuning as E
import datasets.derm_data as D

BEST = {}
def save_model(**kw):
    BEST["model"] = {k: v.detach().to("cpu", copy=True) for k, v in kw["model_without_ddp"].state_dict().items()}
U.save_model = save_model
_load = torch.load
def load(f, *a, **k):
    return {"model": BEST["model"]} if str(f).endswith("checkpoint-best.pth") else _load(f, *a, **k)
torch.load = load

if os.environ.get("ARM") == "roi":
    sys.path.insert(0, "/workspace/Where_shortcut_sits/src")
    from wtss.utils import MEAN_RGB; MEAN = np.asarray(MEAN_RGB, np.uint8)
    MASKS = dict(np.load("/workspace/data/p26_panderm/masks224.npz"))

    def masked(im, name):
        a = np.array(im); m = np.asarray(Image.fromarray(MASKS[name] * 255).resize(im.size, Image.NEAREST)) > 127
        a[~m] = MEAN; return Image.fromarray(a)

    class RoiDataset(D.Uni_Dataset):
        def __init__(self, *a, train=False, **k):
            super().__init__(*a, train=train, **k); self.is_train = train
        def __getitem__(self, i):
            r = self.df.iloc[i]; name = r[self.image_key]
            x = Image.open(str(self.root) + str(name)).convert("RGB")
            y = r["label"]
            if self.is_train:
                if random.random() < 0.5: x = masked(x, name)
                return self.transforms(x), name, y
            if len(self.transforms.transforms) == 1:  # their TTA test path (ToTensor only): ship uint8, /255 in apply_transforms
                f = lambda im: torch.from_numpy(np.array(im)).permute(2, 0, 1)
                return torch.cat([f(x), f(masked(x, name))]), name, y
            return torch.cat([self.transforms(x), self.transforms(masked(x, name))]), name, y
    D.Uni_Dataset = RoiDataset

    class TwoView(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): return (self.m(x[:, :3]) + self.m(x[:, 3:])) / 2 if x.shape[1] == 6 else self.m(x)
    _apply = E.TTAHandler.apply_transforms
    def apply_transforms(self, b):  # their TTA transforms are 3-channel: apply them to each view separately
        if b.shape[1] != 6: return _apply(self, b)
        if b.dtype == torch.uint8: b = b.float() / 255  # == ToTensor
        return torch.cat([_apply(self, b[:, :3]), _apply(self, b[:, 3:])], dim=2)
    E.TTAHandler.apply_transforms = apply_transforms
    for fn in ("evaluate", "evaluate_tta"):
        f0 = getattr(E, fn)
        setattr(E, fn, (lambda f0: lambda loader, model, *a, **k: f0(loader, TwoView(model), *a, **k))(f0))

sys.argv = ["run_class_finetuning.py"] + sys.argv[1:]
runpy.run_path("run_class_finetuning.py", run_name="__main__")

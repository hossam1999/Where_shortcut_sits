"""v8 features (docs/PREREGISTRATION_V8.md). Frozen encoders, v7 pooling for every encoder: [CLS || mean patch token] averaged over
the last 4 blocks (final norm), averaged over the 8 dihedral transforms (armv3._clsmean4 / D4), per view.
  views    masked   lesion-masked full frame (armv3.mask_image)            ring  ring_zoom, side 1.3 x bbox (armv7.ring_zoom)
           whole    the unmasked image                                     wide  ring_zoom with side 1.5 x bbox (margin 50 %)
  encoders pd    PanDerm-Large (released weights, their LP transform)  -> 2 x 1024 per view
           dl    DermLIP PanDerm-B image encoder (redlessone/DermLIP_PanDerm-base-w-PubMed-256; the same CAE ViT class as
                 PanDerm, pooled with the same armv3._clsmean4; DermLIP's own transform)   -> 2 x 768 per view
           dino  DINOv2-L/14 (torch hub, pretrained; get_intermediate_layers(n=4, norm=True); PanDerm's LP transform =
                 Resize 256 / CenterCrop 224 / ImageNet mean-std)        -> 2 x 1024 per view
  aug      v8-aug copies: one procedural overlay from the U-MtE generic overlay library (wtss.synthetic.draw_generic_artifact, its
           code with every element centred inside the lesion; no disc in the library), key = image name, then the same views.
Engineering only: fp32 as P26, DataLoader workers. Output: /workspace/data/v8/feats/<ds>[_aug]_<enc>_<view>.npy (float16, N x 2D)."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "v7l_p1"))
import common as C
import armv3, armv7
from wtss.utils import MEAN_RGB

OUT = Path("/workspace/data/v8/feats"); OUT.mkdir(parents=True, exist_ok=True)
NW = min(6, os.cpu_count() or 1); BS = 32
DLSRC = "/workspace/third_party/Derm1M/src"; DLCWD = "/workspace/third_party/Derm1M/linear_probe"


def zoom(a, m, f):
    """armv7.ring_zoom with the side factor f (1.3 = ring_zoom)."""
    H, Wd = a.shape[:2]; m = np.asarray(m) > 0; h, w = m.shape
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return Image.fromarray(a)
    y0, y1, x0, x1 = ys.min() / h, (ys.max() + 1) / h, xs.min() / w, (xs.max() + 1) / w
    cy, cx = (y0 + y1) / 2 * H, (x0 + x1) / 2 * Wd; s = max(max(y1 - y0, x1 - x0) * f, 0.25) * max(H, Wd)
    t, l = int(round(cy - s / 2)), int(round(cx - s / 2)); s = int(round(s))
    c = np.empty((s, s, 3), np.uint8); c[:] = np.asarray(MEAN_RGB, np.uint8)
    ty, tx, by, bx = max(t, 0), max(l, 0), min(t + s, H), min(l + s, Wd)
    c[ty - t:by - t, tx - l:bx - l] = a[ty:by, tx:bx]; return Image.fromarray(c)


VIEWS = {"masked": lambda a, m: Image.fromarray(armv3.mask_image(a, m)), "ring": lambda a, m: armv7.ring_zoom(a, m),
         "whole": lambda a, m: Image.fromarray(a), "wide": lambda a, m: zoom(a, m, 1.5)}


def overlay_inside(img, roi, key, n_max=3):
    """wtss.synthetic.draw_generic_artifact, line for line, except that every element is centred inside the lesion (A72:
    'pasted inside the lesion at a random position'). roi at the image's resolution."""
    from wtss.utils import stable_int
    rng = np.random.default_rng(stable_int("generic_artifact_v1", key))
    W, H = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(overlay)
    ys, xs = np.nonzero(roi) if roi is not None and roi.any() else (np.array([]), np.array([]))

    def centre():
        if len(ys):
            j = int(rng.integers(0, len(ys))); return float(xs[j]), float(ys[j])
        return float(rng.uniform(0, W)), float(rng.uniform(0, H))

    def colour():
        if rng.random() < 0.5:
            g = int(rng.choice([rng.integers(0, 60), rng.integers(190, 256)])); c = (g, g, g)
        else:
            c = tuple(int(v) for v in rng.integers(0, 256, 3))
        return c + (int(255 * rng.uniform(0.35, 1.0)),)

    s = min(W, H)
    for _ in range(int(rng.integers(1, n_max + 1))):
        kind = rng.choice(["stroke", "band", "patch", "blob", "dashed", "glyph"])
        cx, cy = centre(); col = colour()
        if kind in ("stroke", "band", "dashed"):
            L = rng.uniform(0.08, 0.45) * s; ang = rng.uniform(0, np.pi); bend = rng.uniform(-0.3, 0.3) * L
            t = np.linspace(-0.5, 0.5, 40)
            px = cx + t * L * np.cos(ang) - bend * (1 - 4 * t ** 2) * np.sin(ang)
            py = cy + t * L * np.sin(ang) + bend * (1 - 4 * t ** 2) * np.cos(ang)
            wdt = int(max(1, rng.uniform(0.002, 0.006) * s)) if kind != "band" else int(max(2, rng.uniform(0.01, 0.03) * s))
            pts = list(zip(px, py))
            if kind == "dashed":
                for k in range(0, len(pts) - 1, 4): d.line(pts[k:k + 2], fill=col, width=wdt)
            else:
                d.line(pts, fill=col, width=wdt, joint="curve")
        elif kind == "patch":
            w_, h_ = rng.uniform(0.02, 0.12, 2) * s
            d.rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], fill=col)
        elif kind == "blob":
            r = rng.uniform(0.01, 0.06) * s; k = int(rng.integers(6, 12))
            ang = np.sort(rng.uniform(0, 2 * np.pi, k)); rr = r * rng.uniform(0.6, 1.4, k)
            d.polygon(list(zip(cx + rr * np.cos(ang), cy + rr * np.sin(ang))), fill=col)
        else:
            r = rng.uniform(0.01, 0.03) * s
            for _k in range(int(rng.integers(2, 5))):
                a1, a2 = rng.uniform(0, 2 * np.pi, 2)
                d.line([(cx + r * np.cos(a1), cy + r * np.sin(a1)), (cx + r * np.cos(a2), cy + r * np.sin(a2))], fill=col, width=max(1, int(0.004 * s)))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _full_mask(a, m):
    return np.asarray(Image.fromarray((np.asarray(m) > 0).astype(np.uint8) * 255).resize((a.shape[1], a.shape[0]), Image.NEAREST)) > 127


class DS(torch.utils.data.Dataset):
    def __init__(self, names, loader, M, views, tf, aug):
        self.n, self.load, self.M, self.views, self.tf, self.aug = list(names), loader, M, views, tf, aug

    def __len__(self): return len(self.n)

    def __getitem__(self, i):
        n = self.n[i]; a = self.load(n); m = self.M[n]
        if self.aug: a = np.asarray(overlay_inside(Image.fromarray(a), _full_mask(a, m), n))
        return torch.stack([self.tf(VIEWS[v](a, m)) for v in self.views])


def encoder(name):
    if name == "pd":
        m, tf = armv3._encoder(); return (lambda x: armv3._clsmean4(m, x)), tf
    if name == "dl":
        os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ["HF_HUB_OFFLINE"] = "1"
        for k in [k for k in sys.modules if k == "open_clip" or k.startswith("open_clip.")]: del sys.modules[k]
        sys.path.insert(0, DLSRC); cwd = os.getcwd(); os.chdir(DLCWD)
        import open_clip
        m, _, tf = open_clip.create_model_and_transforms("hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256"); os.chdir(cwd)
        v = m.visual.cuda().eval(); return (lambda x: armv3._clsmean4(v, x)), tf
    if name == "dlv":
        os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ["HF_HUB_OFFLINE"] = "1"
        for k in [k for k in sys.modules if k == "open_clip" or k.startswith("open_clip.")]: del sys.modules[k]
        sys.path.insert(0, DLSRC); cwd = os.getcwd(); os.chdir(DLCWD)
        import open_clip
        m, _, tf = open_clip.create_model_and_transforms("hf-hub:redlessone/DermLIP_ViT-B-16"); os.chdir(cwd)
        v = m.visual.cuda().eval()
        def pool(x):
            """v12: last-4 resblocks through ln_post, averaged, [CLS || mean patch] (1536-d)."""
            x = v.conv1(x); x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            x = torch.cat([v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], 1)
            x = v.ln_pre(v.patch_dropout(x + v.positional_embedding.to(x.dtype)))
            bf = getattr(v.transformer, "batch_first", True); hs = []
            if not bf: x = x.permute(1, 0, 2)
            n = len(v.transformer.resblocks)
            for i, b in enumerate(v.transformer.resblocks):
                x = b(x)
                if i >= n - 4: hs.append(v.ln_post(x if bf else x.permute(1, 0, 2)))
            a = torch.stack(hs).mean(0); return torch.cat([a[:, 0], a[:, 1:].mean(1)], 1)
        pool.visual = v
        return pool, tf
    if name == "dino":
        import torchvision.transforms as T
        torch.hub.set_dir("/workspace/data/torch_hub")
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True).cuda().eval()
        tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        def pool(x):
            o = m.get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
            return torch.cat([torch.stack([c for _, c in o]).mean(0), torch.stack([p.mean(1) for p, _ in o]).mean(0)], 1)
        return pool, tf
    raise ValueError(name)


def dataset(ds):
    """(names, image loader, masks{name: mask}) for a dataset key."""
    if ds == "bcn":
        df = C.load_df(); M = dict(np.load(C.W / "masks224.npz"))
        return list(df.image), (lambda n: np.asarray(Image.open(C.IMG / n).convert("RGB"))), M
    if ds == "ham":
        import e6
        df = pd.read_csv(e6.CSV); M = e6.masks(df); M = {n: (m if m.sum() else np.ones_like(m)) for n, m in M.items()}
        return list(df.image), (lambda n: np.asarray(Image.open(e6.IMG / n).convert("RGB"))), M
    raise ValueError(ds)


def run(ds, enc, views, aug=False, names=None, loader=None, M=None, tag=None):
    if names is None: names, loader, M = dataset(ds)
    pool, tf = encoder(enc); views = list(views); tag = tag or (ds + ("_aug" if aug else ""))
    todo = [v for v in views if not (OUT / f"{tag}_{enc}_{v}.npy").exists()]
    if not todo: print("exists", tag, enc, views, flush=True); return
    dl = torch.utils.data.DataLoader(DS(names, loader, M, todo, tf, aug), batch_size=BS, num_workers=NW, pin_memory=True, prefetch_factor=4)
    F = {v: [] for v in todo}; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for b, x in enumerate(dl):
            x = x.cuda(non_blocking=True)
            for j, v in enumerate(todo):
                F[v].append((sum(pool(T(x[:, j])) for T in armv3.D4) / 8).float().cpu().numpy())
            if b % 40 == 0: print(tag, enc, b * BS, "/", len(names), f"{time.time() - t0:.0f}s", flush=True)
    for v in todo: np.save(OUT / f"{tag}_{enc}_{v}.npy", np.concatenate(F[v]).astype(np.float16))
    dt = time.time() - t0
    log = {"tag": tag, "enc": enc, "views": todo, "n": len(names), "seconds": dt, "sec_per_image": dt / len(names),
           "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(OUT / "timing.jsonl", "a") as f: f.write(json.dumps(log) + "\n")
    print("V8FEATS_DONE", log, flush=True)


if __name__ == "__main__":
    ds, enc, views = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    run(ds, enc, views, aug="--aug" in sys.argv)

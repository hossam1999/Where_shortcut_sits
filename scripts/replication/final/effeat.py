"""A73 amendment 9 (efficiency study) and A71 amendment 3 (E9 cost): single-view (identity) and horizontal-flip PanDerm-L features of the
whole-image block W and the lesion block L, saved separately; and per-component / per-variant cost on this machine.
Same encoder, transform, images, masks and view functions as the 8-view features (pdfeat.py for W; v8feats / P1 feats for L); the
8-view mean is the mean over armv3.D4 = [rot0, rot90, rot180, rot270, flip, flip+rot90, ...]: identity = D4[0], horizontal flip = D4[4].
Check before saving: for the first 32 images the D4 mean computed here must match the stored 8-view feature (float16 storage tolerance).
    python effeat.py W <set> | L <tag> | cost
Output /workspace/data/final/eff/W_<set>.npz (keys, F (n, 2 views, 4 blocks, 1024)) and L_<tag>.npz (keys, F (n, 2 [masked, ring],
2 views, 2048)); cost -> results/final/efficiency_cost.json."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "arm_v3"), str(REP / "v7l_p1"), str(REP / "v13"), str(REP / "v17"), str(REP / "v8"), str(REP / "v11"), str(REP / "v19")]
OUT = Path("/workspace/data/final/eff"); OUT.mkdir(parents=True, exist_ok=True); LAYERS = (15, 18, 21); NW = 5; BS = 24


def lesion_src(tag):
    """(names, loader, masks dict) exactly as the stored lesion features of this tag were built."""
    if "common" in sys.modules and not str(getattr(sys.modules["common"], "__file__", "")).endswith("v7l_p1/common.py"):
        del sys.modules["common"]                                 # engineering fix: armv3 puts scripts/round8 (own common.py) first on sys.path
    sys.path.insert(0, str(ROOT / "scripts/replication/v7l_p1")); import common as C
    assert C.__file__.endswith("v7l_p1/common.py"), C.__file__
    if tag.startswith("s3_"):
        import s3prep as P
        ds = tag[3:]; t = P.load_table(ds); Mk = np.load(P.S3 / ds / "masks224.npy"); fm = dict(zip(t.image, t.file))
        return list(t.image), (lambda n: np.asarray(Image.open(fm[n]).convert("RGB"))), {n: Mk[i] for i, n in enumerate(t.image)}
    if tag == "bcn" or tag.startswith("bcnloc_"):
        M = dict(np.load(C.W / "masks224.npz"))
        if tag == "bcn":
            df = C.load_df(); return list(df.image), (lambda n: np.asarray(Image.open(C.IMG / n).convert("RGB"))), M
        sys.path.insert(0, str(ROOT / "scripts/replication/p26_panderm")); import location as LOC
        tab = pd.read_csv(C.FE / "disc_table.csv"); f = tab[tab.feasible]; v = tag.split("_")[1]; cx, cy = {"outside": ("ox", "oy"), "inside": ("ix", "iy")}[v]
        place = {n: (x, y) for n, x, y in zip(f.image, f[cx], f[cy])}; return list(f.image), (lambda n: LOC.render(n, place[n])), M
    import v8conf
    P27 = v8conf.P27; md = pd.read_csv(P27.W / "table.csv"); Mk = np.load(P27.W / "masks224.npy"); Mp = {n: Mk[i] for i, n in enumerate(md.img_id)}
    if tag == "pad": return list(md.img_id), P27.load, Mp
    v = tag.split("_")[1]; need, _ = v8conf.pad_loc_needed(); place = pd.read_pickle(P27.W / "place.pkl")
    return list(need.img_id), (lambda n: P27.render(P27.load(n), place[n][v])), Mp


def stored_lesion(tag, keys):
    import vfpd
    return vfpd.lesion(tag, keys)


class LDS(torch.utils.data.Dataset):
    def __init__(self, names, load, M, tf): self.n, self.load, self.M, self.tf = list(names), load, M, tf
    def __len__(self): return len(self.n)
    def __getitem__(self, i):
        import v8feats as VF
        n = self.n[i]; a = self.load(n); m = self.M[n]; return torch.stack([self.tf(VF.VIEWS[v](a, m)) for v in ("masked", "ring")]), i


def W(name):
    import armv3, pdfeat
    if (OUT / f"W_{name}.npz").exists(): print("exists", name, flush=True); return
    m, tf = armv3._encoder(); keys, load = pdfeat.loaders(name); cap = {}
    hooks = [m.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1))) for l in LAYERS]
    def feats(x):                                  # x (b, 3, 224, 224) -> (b, 4, 1024)
        g = m.forward_features(x, is_train=False).float(); return torch.stack([cap[l] for l in LAYERS] + [g], 1)
    F = np.zeros((len(keys), 2, 4, 1024), np.float16); t0 = time.time(); chk = None
    dl = torch.utils.data.DataLoader(pdfeat.DS(keys, load, tf), batch_size=BS, num_workers=NW, pin_memory=True, prefetch_factor=4)
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            x = x.cuda(non_blocking=True); f0 = feats(armv3.D4[0](x)); f4 = feats(armv3.D4[4](x))
            F[ix.numpy()] = torch.stack([f0, f4], 1).cpu().numpy().astype(np.float16)
            if b == 0:                              # check: D4 mean here == stored 8-view feature
                full = sum(feats(T(x)) for T in armv3.D4) / 8; z = np.load(Path("/workspace/data/final/pd") / f"{name}.npz", allow_pickle=True)
                pos = {str(k): i for i, k in enumerate(z["keys"])}; ref = z["F"][[pos[str(keys[i])] for i in ix.numpy()]].astype(np.float32)
                chk = float(np.abs(full.cpu().numpy() - ref).max() / np.abs(ref).max()); assert chk < 2e-2, ("W check failed", name, chk)
            if b % 200 == 0: print("W", name, b * BS, "/", len(keys), f"{time.time() - t0:.0f}s", flush=True)
    for h in hooks: h.remove()
    np.savez(OUT / f"W_{name}.npz", keys=np.array(keys, dtype=str), F=F)
    print("EFFEAT_DONE W", name, F.shape, f"check {chk:.2e}", f"{(time.time() - t0) / len(keys):.4f} s/img", flush=True)


def L(tag):
    import armv3
    if (OUT / f"L_{tag}.npz").exists(): print("exists", tag, flush=True); return
    m, tf = armv3._encoder(); keys, load, M = lesion_src(tag); pool = lambda x: armv3._clsmean4(m, x)
    F = np.zeros((len(keys), 2, 2, 2048), np.float16); t0 = time.time(); chk = None
    dl = torch.utils.data.DataLoader(LDS(keys, load, M, tf), batch_size=BS, num_workers=NW, pin_memory=True, prefetch_factor=4)
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            x = x.cuda(non_blocking=True)
            out = torch.stack([torch.stack([pool(armv3.D4[0](x[:, j])), pool(armv3.D4[4](x[:, j]))], 1) for j in (0, 1)], 1)   # (b, 2 views, 2 transforms, 2048)
            F[ix.numpy()] = out.float().cpu().numpy().astype(np.float16)
            if b == 0:
                full = torch.cat([sum(pool(T(x[:, j])) for T in armv3.D4) / 8 for j in (0, 1)], 1).float().cpu().numpy()
                ref = stored_lesion(tag, [keys[i] for i in ix.numpy()]); chk = float(np.abs(full - ref).max() / np.abs(ref).max()); assert chk < 2e-2, ("L check failed", tag, chk)
            if b % 200 == 0: print("L", tag, b * BS, "/", len(keys), f"{time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / f"L_{tag}.npz", keys=np.array(keys, dtype=str), F=F)
    print("EFFEAT_DONE L", tag, F.shape, f"check {chk:.2e}", f"{(time.time() - t0) / len(keys):.4f} s/img", flush=True)


def _wait_fix():
    """Keep the cost timing alone: wait while the BCN lesion-feature re-extraction (engineering fix, 2026-12-17) runs."""
    lg = Path("/workspace/logs/final.log")
    while ("EFF_BCN_FIX_START" in lg.read_text() and "EFF_BCN_FIX_DONE" not in lg.read_text()) or ("AM12B_START" in lg.read_text() and "AM12B_DONE" not in lg.read_text()): time.sleep(60)


def cost(n=480, bs=16):
    _wait_fix()
    """Per component and per variant, on n BCN20000 images, batch bs, GPU alone (run when no other GPU job runs): PanDerm-L pass (one view,
    with the W hooks), lesion segmenter (shared U-Net, flip TTA, as the masks were made), lesion view preparation (mask / ring crop, CPU),
    LEACE + head (CPU, measured in effic.py).  Variant time = what the variant runs end to end per image (segmenter + view prep only when it
    has lesion views).  Peak GPU memory per variant = max allocated while running its passes for one batch."""
    import armv3, v8feats as VF, cv2, torch.nn.functional as Fn, segmentation_models_pytorch as smp
    if "common" in sys.modules and not str(getattr(sys.modules["common"], "__file__", "")).endswith("v7l_p1/common.py"):
        del sys.modules["common"]                                 # engineering fix (as lesion_src): armv3 puts scripts/round8 (own common.py) first
    sys.path.insert(0, str(ROOT / "scripts/replication/v7l_p1")); import common as C
    assert C.__file__.endswith("v7l_p1/common.py"), C.__file__
    df = C.load_df(); names = list(df.image[:n]); M = dict(np.load(C.W / "masks224.npz")); m, tf = armv3._encoder(); cap = {}
    hooks = [m.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1))) for l in LAYERS]
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda(); net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    imgs = [np.asarray(Image.open(C.IMG / x).convert("RGB")) for x in names]
    X = torch.stack([tf(Image.fromarray(a)) for a in imgs])
    t0 = time.perf_counter(); Lv = torch.stack([torch.stack([tf(VF.VIEWS[v](a, M[k])) for v in ("masked", "ring")]) for a, k in zip(imgs, names)]); prep = (time.perf_counter() - t0) / n
    S = torch.stack([torch.from_numpy(np.asarray(Image.fromarray(a).resize((224, 224), Image.BILINEAR)).copy()) for a in imgs])
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    def seg(x):
        x = (Fn.interpolate(x.cuda().permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
        with torch.autocast("cuda", dtype=torch.float16): p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
        return Fn.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5
    def enc(x, views):
        for T in views: g = m.forward_features(T(x), is_train=False); _ = [cap[l] for l in LAYERS]
    def timed(fn, data):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, n, bs): fn(data[i:i + bs].cuda(non_blocking=True) if data.dtype != torch.uint8 else data[i:i + bs])
        torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1000, torch.cuda.max_memory_allocated() / 2**30
    with torch.inference_mode(): enc(X[:bs].cuda(), armv3.D4[:1]); seg(S[:bs])          # warm-up
    comp = {"panderm_pass_1view": timed(lambda x: enc(x, armv3.D4[:1]), X), "segmenter": timed(seg, S), "lesion_view_prep_cpu_ms": prep * 1000}
    D = {1: armv3.D4[:1], 2: [armv3.D4[0], armv3.D4[4]], 8: armv3.D4}
    var = {"Full": (8, 8), "P1": (1, 1), "P2": (2, 2), "P3": (8, 0), "P4": (1, 0), "P5": (2, 0), "probe (A0)": (1, 0)}
    out = {"components": {k: (v if not isinstance(v, tuple) else {"ms_per_image": v[0], "peak_gpu_gb": v[1]}) for k, v in comp.items()}, "variants": {}}
    for name, (wv, lv) in var.items():
        def run(x, wv=wv, lv=lv):
            enc(x, D[wv])
            if lv:
                for j in (0, 1): enc(Lb[j], D[lv])
        Lb = None; ms = []; peak = 0
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, n, bs):
                x = X[i:i + bs].cuda(non_blocking=True)
                if lv: seg(S[i:i + bs]); Lb = [Lv[i:i + bs, j].cuda(non_blocking=True) for j in (0, 1)]
                run(x)
        torch.cuda.synchronize(); gpu_ms = (time.perf_counter() - t) / n * 1000
        out["variants"][name] = {"panderm_passes": wv + 2 * lv, "segmenter": bool(lv), "gpu_ms_per_image": gpu_ms, "cpu_view_prep_ms_per_image": prep * 1000 if lv else 0.0,
                                 "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
        print(name, out["variants"][name], flush=True)
    for h in hooks: h.remove()
    out.update({"n_images": n, "batch": bs, "gpu": torch.cuda.get_device_name(0), "precision": "fp32 encoder (as the features), fp16 autocast segmenter (as the masks)"})
    json.dump(out, open(ROOT / "results/final/efficiency_cost.json", "w"), indent=1); print("EFFCOST_DONE", flush=True)


if __name__ == "__main__":
    {"W": lambda: W(sys.argv[2]), "L": lambda: L(sys.argv[2]), "cost": cost}[sys.argv[1]]()

"""P1 features, extracted once (PREREGISTRATION_V7L_P1.md, E1 / E2). PanDerm-Large frozen, released weights, their LP transform.
  lp     their LP feature (forward_features = last-block CLS) of the whole image, every BCN20000 image -> lp.npy (float32, as P26's feats.npz)
  masks  masks224 for BCN20000 with P26's unchanged arms.masks (shared lesion U-Net) -> /workspace/data/p26_panderm/masks224.npz
  v7     v7 features [lesion-masked || ring_zoom], last-4-block CLS+mean, D4 (armv3 / armv7 functions) -> v7.npy (float16, as P26's feats5 / feats7)
  disc   E2: placements (P26 location.setup rule, disc 0.12 x width) on masks224; for every image feasible for both positions,
         the LP and v7 features of the image with the disc outside and inside -> disc_{outside,inside}_{lp,v7}.npy + disc_table.csv
Engineering only: images are decoded / masked / cropped / transformed in DataLoader workers, the encoder runs in fp32 (as P26) with
larger batches; the arithmetic per image is the frozen code's. Timing and peak GPU memory are logged for E9."""
import json, os, sys, time, types
import numpy as np, pandas as pd, torch
from PIL import Image
import common as C
import armv3, armv7

NW = min(6, os.cpu_count() or 1); BS = 64


def encoder():
    return armv3._encoder()


class DS(torch.utils.data.Dataset):
    def __init__(self, names, kind, tf, M=None, place=None, root=None):
        self.n, self.kind, self.tf, self.M, self.place, self.root = list(names), kind, tf, M, place, root or C.IMG

    def __len__(self): return len(self.n)

    def __getitem__(self, i):
        n = self.n[i]
        if self.place is not None and self.place.get(n) is not None:
            import location as LOC
            a = LOC.render(n, self.place[n])
        else:
            a = np.asarray(Image.open(self.root / n).convert("RGB"))
        if self.kind == "lp": return self.tf(Image.fromarray(a))
        m = self.M[n]
        out = [self.tf(Image.fromarray(armv3.mask_image(a, m))), self.tf(armv7.ring_zoom(a, m))]
        if self.kind == "both": out.append(self.tf(Image.fromarray(a)))
        return torch.stack(out)


def run(names, kind, M=None, place=None, tag="", root=None):
    """Returns (lp (N x 1024) or None, v7 (N x 4096) or None)."""
    m, tf = encoder(); dl = torch.utils.data.DataLoader(DS(names, kind, tf, M, place, root), batch_size=BS, num_workers=NW, pin_memory=True, prefetch_factor=4)
    LP, V7 = [], []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for b, x in enumerate(dl):
            x = x.cuda(non_blocking=True)
            if kind == "lp":
                LP.append(m.forward_features(x, is_train=False).float().cpu().numpy()); continue
            v = [(sum(armv3._clsmean4(m, T(x[:, j])) for T in armv3.D4) / 8).float().cpu().numpy() for j in (0, 1)]
            V7.append(np.concatenate(v, 1))
            if kind == "both": LP.append(m.forward_features(x[:, 2], is_train=False).float().cpu().numpy())
            if b % 20 == 0: print(tag, kind, b * BS, "/", len(names), f"{time.time() - t0:.0f}s", flush=True)
    dt = time.time() - t0
    log = {"kind": kind, "tag": tag, "n": len(names), "seconds": dt, "sec_per_image": dt / len(names), "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(C.FE / "timing.jsonl", "a") as f: f.write(json.dumps(log) + "\n")
    print(log, flush=True)
    return (np.concatenate(LP) if LP else None), (np.concatenate(V7) if V7 else None)


def lp():
    df = C.load_df(); L, _ = run(df.image, "lp", tag="clean"); np.save(C.FE / "lp.npy", L.astype(np.float32)); print("LP_DONE", L.shape, flush=True)


def masks():
    sys.path.insert(0, str(C.ROOT / "scripts/replication/p26_panderm")); import arms
    df = C.load_df(); M = arms.masks(df); np.savez_compressed(C.W / "masks224.npz", **M)
    a = np.array([M[n].mean() for n in df.image]); print("MASKS_DONE", len(M), "mean area", a.mean(), "whole-image (empty)", int((a == 1).sum()), flush=True)


def v7():
    df = C.load_df(); M = dict(np.load(C.W / "masks224.npz"))
    _, V = run(df.image, "v7", M=M, tag="clean"); np.save(C.FE / "v7.npy", V.astype(np.float16)); print("V7_DONE", V.shape, flush=True)


def disc():
    sys.path.insert(0, str(C.ROOT / "scripts/replication/p26_panderm")); import location as LOC
    from wtss.synthetic import find_best_placements_for_mask
    from concurrent.futures import ProcessPoolExecutor
    df = C.load_df(); M = dict(np.load(C.W / "masks224.npz"))
    with ProcessPoolExecutor(NW) as ex:
        P = list(ex.map(_place, [(n, M[n]) for n in df.image], chunksize=64))
    tab = pd.DataFrame({"image": df.image, "gi": np.arange(len(df)), "ox": [p[0][0] for p in P], "oy": [p[0][1] for p in P], "ix": [p[1][0] for p in P],
                        "iy": [p[1][1] for p in P], "out_achieved": [p[2] for p in P], "in_achieved": [p[3] for p in P]})
    tab["feasible"] = (tab.out_achieved <= 0.02) & (tab.in_achieved >= 0.95); tab.to_csv(C.FE / "disc_table.csv", index=False)
    f = tab[tab.feasible]; print("feasible", len(f), "of", len(tab), flush=True)
    for v, (cx, cy) in (("outside", ("ox", "oy")), ("inside", ("ix", "iy"))):
        place = {n: (x, y) for n, x, y in zip(f.image, f[cx], f[cy])}
        L, V = run(f.image, "both", M=M, place=place, tag=v)
        np.save(C.FE / f"disc_{v}_lp.npy", L.astype(np.float32)); np.save(C.FE / f"disc_{v}_v7.npy", V.astype(np.float16))
    print("DISC_DONE", flush=True)


def _place(a):
    from wtss.synthetic import find_best_placements_for_mask
    import location as LOC
    n, m = a; p = find_best_placements_for_mask(m, n, [0.0, 1.0], LOC.D224, LOC.D224)
    return (p["0.00"]["x"], p["0.00"]["y"]), (p["1.00"]["x"], p["1.00"]["y"]), p["0.00"]["achieved"], p["1.00"]["achieved"]


if __name__ == "__main__":
    {"lp": lp, "masks": masks, "v7": v7, "disc": disc}[sys.argv[1]]()

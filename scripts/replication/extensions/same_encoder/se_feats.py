"""A78 step 2: label-free features (GPU).
    python se_feats.py cbd      B21k: P16's 224 px images and disc renders of A75 step 4
    python se_feats.py n19      B1k: A77's arrays; every clean array and every render is checked against its recorded hash
    python se_feats.py check    input and feature hashes (CPU)"""
import os, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import se as S; N, C, lc = S.N, S.C, S.lc
WORKERS = int(os.environ.get("SE_WORKERS", 8))


def dataset(keys, load):
    import torch
    from PIL import Image
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(keys)
        def __getitem__(self, i): return C.eval_tensor(Image.fromarray(np.ascontiguousarray(load(keys[i])))), i        # whole array to 224 x 224 (nothing to do at 224), ImageNet normalisation
    return DS()


def extract(enc, name, keys, load, batch=32, dev="cuda"):
    import torch
    o = S.PRIV / f"pd/{name}.npz"; o.parent.mkdir(parents=True, exist_ok=True); keys = list(keys); assert len(set(keys)) == len(keys)
    if o.exists(): print("exists", name, flush=True); return
    F = np.zeros((len(keys), 4, S.WIDTH), np.float16); seen = np.zeros(len(keys), int); t0 = time.time(); dl = torch.utils.data.DataLoader(dataset(keys, load), batch_size=batch, num_workers=WORKERS, pin_memory=dev == "cuda")
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            f = S.view_features(enc, x.to(dev, non_blocking=True)).mean(1); assert torch.isfinite(f).all(); F[ix.numpy()] = f.cpu().numpy().astype(np.float16); seen[ix.numpy()] += 1
            if b % 100 == 0: print(name, b * batch, "/", len(keys), f"{time.time() - t0:.0f}s", flush=True)
    assert (seen == 1).all() and np.isfinite(F).all(); t = o.with_name("tmp_" + o.name); np.savez(t, keys=np.array(keys, dtype=str), F=F); os.replace(t, o); print("SEFEAT_DONE", name, F.shape, f"{time.time() - t0:.0f}s", flush=True)


def model(name): import torch; e = S.encoder(name); e[0].cuda(); assert not any(p.requires_grad for p in e[0].parameters()); return e


def cbd():
    e = model("B21k"); sys.path[:0] = [str(lc.REP / "final"), str(lc.REP / "arm_v3"), str(lc.REP), str(lc.ROOT / "src")]; import a3feat; assert Path(a3feat.__file__).resolve() == lc.REP / "final/a3feat.py"
    for s, v in S.VERSION.items(): keys, load = a3feat.loaders(s); extract(e, f"B21k_cbd_{v}", keys, load)
    print("CBD_DONE", flush=True)


def n19_tables():
    D = N.split_set("1", 1); d = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); d = d[d.feasible]; f = set(d.image); tv = [i for p in ("train", "val") for i in D[p].image if i in f]; return d, tv, tv + list(D["test"].image)


def n19():
    e = model("B1k"); sys.path[:0] = [str(lc.REP / "p27_padufes"), str(lc.ROOT / "src")]; import n19_prep as Q, evaluate as P27; lc.check_modules("evaluate"); d, tv, names = n19_tables(); R = {q.image: q for q in d.itertuples()}
    sha = dict(l.split() for f in (N.PRIV / "clean_sha").glob("*.txt") for l in open(f))
    def clean(i):
        a = Q.read(i)
        if lc.sha_array(a) != sha[i]: raise RuntimeError(f"{i}: input differs from A77's array")
        return a
    def disc(v):
        def load(i):
            b = P27.render(Q.read(i), lc.xy_of(R[i], v))
            if lc.sha_array(b) != getattr(R[i], "sha_" + v): raise RuntimeError(f"{i} {v}: input differs from the audited array")
            return b
        return load
    extract(e, "B1k_n19_clean", names, clean)
    for v in lc.POS: extract(e, f"B1k_n19_{v}", tv, disc(v))
    print("N19_DONE", flush=True)


def check():
    out = {"features": {}, "inputs": {f: C.sha_file(S.P16W / f) for f in ("images224.npz", "location/disc_images.npz", "location/presence.pkl")}, "n19_table": C.sha_file(N.PRIV / "table.csv"), "encoders": {"B21k": C.sha_file(C.NPZ), "B1k": C.sha_file(S.PTH)}}
    for b, e in S.ENC.items():
        for v in ("clean",) + lc.POS: p = S.PRIV / f"pd/{e}_{b}_{v}.npz"; q = np.load(p); out["features"][p.name] = {"images": int(len(q["keys"])), "shape": list(q["F"].shape), "sha256": C.sha_file(p)}
    (S.PRIV / "prep_feats.json").write_text(json.dumps(out, indent=1)); print("CHECK_DONE", json.dumps(out), flush=True)


if __name__ == "__main__": {"cbd": cbd, "n19": n19, "check": check}[sys.argv[1]]()

"""A78 (docs/extensions/same_encoder_20261222/PROTOCOL.md): shared code.  T4's four feature blocks on two frozen ViT-B/16 encoders, and the originals of T4 in A75 / A77.
Reuses A75's cp_core (ViT, .npz loader, eval_tensor), A77's n19 (split tables, raw_split, selection, packing) and stages (a8_raw_splits, a8_sets, fit8)."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path[:0] = [str(EXT / "natural19"), str(EXT / "cpt")]; import cp_core as C, n19 as N
assert Path(C.__file__).resolve() == EXT / "cpt/cp_core.py" and Path(N.__file__).resolve() == EXT / "natural19/n19.py"
lc = N.lc; ROOT = lc.ROOT; DOC = ROOT / "docs/extensions/same_encoder_20261222"; RES = ROOT / "results/extensions/same_encoder_20261222"; BRANCH = lc.BRANCH
PRIV = Path(os.environ.get("SE_PRIV", "/workspace/data/same_encoder")); PTH = PRIV / "vit_b_16-c867db91.pth"; P16W = Path("/workspace/data/p16_cbdebug")
LAYERS, WIDTH, ARMS = (8, 9, 11), 768, ("T4", "T3", "N0"); TASKS = [("cbd", k) for k in range(1, 6)] + [("n19", 1)]; ENC = {"cbd": "B21k", "n19": "B1k"}
VERSION = {"cbd224": "clean", "cbdloc_inside": "inside", "cbdloc_outside": "outside"}; task = lambda b, k: f"{b}_split{k}"


# ------------------------------------------------------------------ encoders (frozen)
def encoder(name):
    """(module, blocks, cls) with cls(x) = the class token after the final normalisation, the encoder's own classification feature."""
    import torch
    if name == "B21k":                                                           # A75's file and loader; the prompts and the classifier of the module are not used
        m = C.load_backbone(C.PromptedViT(0)); m.requires_grad_(False).eval()
        def cls(x):
            t = torch.cat([m.cls.expand(len(x), -1, -1), m.patch(x).flatten(2).transpose(1, 2)], 1) + m.pos
            for b in m.blocks: t = b(t)
            return m.norm(t)[:, 0]
        return m, m.blocks, cls
    if name == "B1k":
        import torchvision; assert C.sha_file(PTH).startswith("c867db91") and str(torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1.url).endswith(PTH.name)
        m = torchvision.models.vit_b_16(weights=None); m.load_state_dict(torch.load(PTH, map_location="cpu", weights_only=True)); m.heads = torch.nn.Identity(); m.requires_grad_(False).eval()
        return m, m.encoder.layers, m
    raise KeyError(name)


def view_features(enc, x):
    """(b, 8, 4, 768): mean patch token after blocks 8, 9, 11 (before the final normalisation, as pdfeat) and the class token, for each of the 8 views."""
    import torch; sys.path.insert(0, str(lc.REP / "v17")); import v17feat as F17; assert Path(F17.__file__).resolve() == lc.REP / "v17/v17feat.py"
    _, blocks, cls = enc; cap = {}; assert len(blocks) == 12; hooks = [blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1))) for l in LAYERS]
    try: v = F17.views(x); g = cls(v.flatten(0, 1)).float(); return torch.stack([cap[l] for l in LAYERS] + [g], 1).view(len(x), 8, 4, WIDTH)
    finally:
        for h in hooks: h.remove()


# ------------------------------------------------------------------ features -> the a8_raw_splits format, with the originals of T4 on PanDerm-L
def store(bench, only=None, versions=("clean",) + lc.POS):
    """Features by version and image.  only: the images that may be read; asking for any other image is a KeyError."""
    z = {}
    for v in versions:
        q = np.load(PRIV / f"pd/{ENC[bench]}_{bench}_{v}.npz", allow_pickle=False); k, F = q["keys"].astype(str), q["F"]
        if only is not None: s = np.isin(k, sorted(only)); k, F = k[s], F[s]
        z[v] = (k, F)
    return N.Store(z)


def raw(m, bench, k, st=None):
    """Training and validation originals of T4 in A75 (cbd) or A77 (n19); the test rows are removed before any feature is loaded."""
    if bench == "n19":
        D = N.split_set("1", k); T = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); f = set(T.image[T.feasible]); tv = (set(D["train"].image) | set(D["val"].image)) & f; st = st or store("n19", tv); R = N.raw_split(D, st, f, task(bench, k)); test = set(D["test"].image)
    else:
        S = m.St.a8_raw_splits("cbd")[k - 1]; assert S["split"] == f"split{k}"; ids = np.asarray(S["ids"]).astype(str); test = set(test_table("cbd", k).image); tv = set(ids[S["tr"]]) | set(ids[S["va"]]); st = st or store("cbd", tv)
        m.St._w = lambda s, keys, root=None: st.w(VERSION[s], [str(q) for q in keys])          # the split's own closures now read this study's features
        e = np.zeros(0, int); R = {**S, "te": e, "pres_te": e.astype(bool), "split": task(bench, k)}
    assert not (set(np.asarray(R["ids"]).astype(str)[np.r_[R["tr"], R["va"]]]) & test) and len(R["te"]) == 0; return R


def test_table(bench, k):
    if bench == "n19": return N.split_table("test", "1", k)[["image", "label"]]
    t = pd.read_csv(P16W / f"split{k}_test.csv"); return pd.DataFrame({"image": [Path(n).stem for n in t.image], "label": t.label.astype(int)})

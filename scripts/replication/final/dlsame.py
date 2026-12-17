"""A73 Amendment 14 (EXPLORATORY; every row labelled 'exploratory', no verdict): same-encoder comparison with DermLIP.
vF-img-DL = vF-img-PD with DermLIP PanDerm-B's image encoder (redlessone/DermLIP_PanDerm-base-w-PubMed-256, released weights, loaded and
transformed by Derm1M's own get_encoder, exactly as their linear_eval.py) as the only encoder:
  whole-image block: mean patch token after blocks 8, 9, 11 of 12 (round-half-up of l x 12 / 24, l = 15, 18, 21; as vF-img-PD, the
  block output before the final norm) + the final image embedding their linear probe uses (model.encode_image, 768-d), each the mean
  over the 8 dihedral views of the 224 input (v17 views);
  lesion block: DermLIP PanDerm-B masked + ring views (v8 'dl' pooling, 8 views; /workspace/data/v8/feats/s3_<ds>_dl_*.npy, made by
  s3prep.L before any of this);
  within-class LEACE on eligible flags: none on these datasets (inactive); head / grid / tie rule = vf.VF / vf.grid unchanged.
alpha / C on each dataset's validation split by its headline metric -> results/final/dlsame_choices.json (pushed before any score).
Scored once: vF-img-DL vs the DermLIP PanDerm-B probe (saved predictions of a3.newds_run, Derm1M's code) and vs vF-img-PD (saved Step 3
predictions), Step 3 bootstrap (patient HIBA / MSKCC, image Dermnet; 10,000, seed 20261215; 95 %).  MSKCC rows are labelled 'encoder may
have seen these images' (am. 13) and go to the supplementary table only.  -> results/final/complete_rows/dermlip_sameenc.csv
    python dlsame.py smoke | feat <HIBA|MSKCC|Dermnet> | choose | score"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
RES = ROOT / "results/final"; OUT = Path("/workspace/data/final/dl"); OUT.mkdir(parents=True, exist_ok=True)
DS = {"HIBA": ("auroc", 2, "patient"), "MSKCC": ("auroc", 2, "patient"), "Dermnet": ("wf1", 23, "image")}
BLOCKS = tuple(int(np.floor(l * 12 / 24 + 0.5)) for l in (15, 18, 21)); assert BLOCKS == (8, 9, 11)
MODEL = "open_clip_hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256"
DLSRC = "/workspace/third_party/Derm1M/src"; DLCWD = "/workspace/third_party/Derm1M/linear_probe"
SEEN = "encoder may have seen these images"


def _encoder(dev):
    """Their get_encoder (weights + transform) and forward hooks capturing the mean patch token after BLOCKS into cap."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    for p in (DLCWD, DLSRC):
        if p not in sys.path: sys.path.insert(0, p)
    cwd = os.getcwd(); os.chdir(DLCWD)
    from models.builder import get_encoder
    m, tf = get_encoder(MODEL); m = m.eval().to(dev); os.chdir(cwd); v = m.visual; assert len(v.blocks) == 12
    cap = {}; hooks = [v.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1))) for l in BLOCKS]
    return m, tf, cap, hooks


def _batch(m, cap, x, check=False):
    """x (b, 3, 224, 224) -> (b, 4, 768): [block 8, 9, 11 mean patch token, encode_image], each the mean over the 8 dihedral views.
    The hook captures are copied right after the 8-view pass, before any other forward (the identity check re-fires the hooks)."""
    import v17feat as F17
    vw = F17.views(x); bs = x.shape[0]; g = m.encode_image(vw.flatten(0, 1)).float()
    hs = [cap[l].clone() for l in BLOCKS]
    assert g.shape[0] == 8 * bs and all(h.shape[0] == 8 * bs for h in hs), ([h.shape for h in hs], g.shape, bs)
    if check:                                                 # view 0 is the identity: its embedding is exactly their probe's feature
        g0 = m.encode_image(x).float(); assert torch.allclose(g.view(bs, 8, -1)[:, 0], g0, rtol=1e-3, atol=1e-3)
    return torch.stack(hs + [g], 1).view(bs, 8, 4, -1).mean(1)


def _reference(m, cap, x):
    """Per view, one forward and an immediate read of the captures (no other pass in between); mean over the 8 views."""
    import v17feat as F17
    vw = F17.views(x); out = []
    for k in range(8):
        g = m.encode_image(vw[:, k]).float(); out.append(torch.stack([cap[l].clone() for l in BLOCKS] + [g], 1))
    return torch.stack(out, 0).mean(0)


def smoke():
    """Engineering check (CPU, 4 HIBA images): batch 1 with the identity check, batch 2 without; both must equal the reference."""
    import s3prep as P
    from PIL import Image
    t = P.load_table("HIBA"); m, tf, cap, hooks = _encoder("cpu"); files = list(t.file[:4]); res = []
    with torch.inference_mode():
        for j, chk in ((0, True), (2, False)):
            x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[j:j + 2]])
            a = _batch(m, cap, x, check=chk); r = _reference(m, cap, x); assert a.shape == r.shape == (2, 4, 768)
            d = float((a - r).abs().max() / r.abs().max()); res.append(d); assert d < 1e-4, ("smoke failed", chk, d)
    for h in hooks: h.remove()
    print("DLSAME_SMOKE_OK", ["%.2e" % d for d in res], flush=True)


def feat(ds):
    import s3prep as P
    from PIL import Image
    if (OUT / f"s3_{ds}.npz").exists(): print("exists", ds, flush=True); return
    t = P.load_table(ds); keys = list(t.image); files = list(t.file); m, tf, cap, hooks = _encoder("cuda")

    class D(torch.utils.data.Dataset):
        def __len__(self): return len(files)
        def __getitem__(self, i): return tf(Image.open(files[i]).convert("RGB")), i
    F = np.zeros((len(keys), 4, 768), np.float16); t0 = time.time()
    dl = torch.utils.data.DataLoader(D(), batch_size=32, num_workers=4, pin_memory=True, prefetch_factor=4)
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            out = _batch(m, cap, x.cuda(non_blocking=True), check=(b == 0))
            assert out.shape == (len(ix), 4, 768) and torch.isfinite(out).all(); F[ix.numpy()] = out.cpu().numpy().astype(np.float16)
            if b % 50 == 0: print(ds, b * 32, "/", len(keys), f"{time.time() - t0:.0f}s", flush=True)
    for h in hooks: h.remove()
    np.savez(OUT / f"s3_{ds}.npz", keys=np.array(keys, dtype=str), F=F); print("DLFEAT_DONE", ds, F.shape, f"{(time.time() - t0) / len(keys):.3f} s/img", flush=True)


def blocks(ds, keys):
    import v8conf as V8
    z = np.load(OUT / f"s3_{ds}.npz", allow_pickle=True); assert list(z["keys"]) == list(keys)
    F = z["F"].astype(np.float64); W = [F[:, j] for j in range(4)]; L = []
    for view in ("masked", "ring"):
        a, order = V8._source(f"s3_{ds}", "dl", view); pos = {n: i for i, n in enumerate(order)}; L.append(np.asarray(a[[pos[n] for n in keys]], np.float64))
    return W + [np.concatenate(L, 1)]


def data(ds):
    import s3prep as P
    t = P.load_table(ds); y = t.y.to_numpy(); idx = {s: np.flatnonzero((t.split == s).to_numpy()) for s in ("train", "val", "test")}
    return t, y, idx, blocks(ds, list(t.image))


def choose():
    import vf as VFm, s3
    out = {}
    for ds in DS:
        t, y, idx, B = data(ds); tr, va = idx["train"], idx["val"]
        a, c, sc = VFm.grid(lambda a, c: s3.ev(ds, y[va], VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr]).predict_proba([b[va] for b in B])))
        m = VFm.VF(a, c, True).fit([b[tr] for b in B], y[tr])
        out[f"{ds}|vF-img-DL"] = {"alpha": a, "C": c, "val_scores": sc, "flags": "none (no eligible flags on this dataset; LEACE inactive)", "leace_flags_used": len(m.used or [])}
        print(ds, a, c, flush=True)
    out["_meta"] = {"amendment": "A73 am. 14 (exploratory)", "blocks": [f"DermLIP PanDerm-B block {l} (mean patch token)" for l in BLOCKS] + ["encode_image (their probe feature)", "lesion: dl masked + ring"],
                    "rule": "validation split, headline metric (AUROC HIBA / MSKCC, W-F1 Dermnet); ties -> smaller alpha, then smaller C",
                    "utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    json.dump(out, open(RES / "dlsame_choices.json", "w"), indent=1); print("DL_CHOICES_DONE", flush=True)


def score():
    import vf as VFm, a3
    a3.once("dlsame"); ch = json.load(open(RES / "dlsame_choices.json")); S = pd.read_csv(RES / "step3_pd_scores.csv.gz", low_memory=False); out = []; keep = []
    for ds, (metric, K, unit) in DS.items():
        t, y, idx, B = data(ds); tr, te = idx["train"], idx["test"]; c = ch[f"{ds}|vF-img-DL"]
        Pdl = VFm.VF(c["alpha"], c["C"], True).fit([b[tr] for b in B], y[tr]).predict_proba([b[te] for b in B])
        v = S[(S.dataset == ds) & (S.arm == "vF-img-PD")]; assert (v.image.to_numpy() == t.image.to_numpy()[te]).all() and (v.label.to_numpy() == y[te]).all()
        cl = v.cluster.astype(str).to_numpy(); pc = [f"p{k}" for k in range(K)]
        dlp = pd.read_csv(a3.A3 / f"runs/dl_{ds}_DermLIP_PanDerm-B_test.csv"); assert (dlp.image.to_numpy() == v.image.to_numpy()).all()
        comps = {"DermLIP_PanDerm-B probe (their code)": dlp[pc].to_numpy(), "vF-img-PD (Step 3 predictions)": v[pc].to_numpy()}
        R = a3.rows_for(f"{ds} (Step 3 split)", "A73 am. 14: same-encoder comparison with DermLIP", "PanDerm archive split", metric, "exploratory", y[te], cl, Pdl, comps, {},
                        {"alpha": c["alpha"], "C": c["C"], "rule": "val " + metric + " (dlsame_choices.json)", "leace_flags_used": c["leace_flags_used"]}, unit)
        for r in R:
            r["method"] = "vF-img-DL"; r["method_value"] = r.pop("vF_img_PD"); r["source_label"] = SEEN if ds == "MSKCC" else "no listed overlap"
            r["placement"] = "supplementary table only (am. 13)" if ds == "MSKCC" else "exploratory section"
        out += R; keep.append(pd.DataFrame({"dataset": ds, "image": v.image.to_numpy(), "cluster": cl, "label": y[te], **{p: Pdl[:, k] for k, p in enumerate(pc)}}))
    R = pd.DataFrame(out); R.to_csv(RES / "complete_rows/dermlip_sameenc.csv", index=False)
    pd.concat(keep).to_csv(RES / "dlsame_scores.csv.gz", index=False); print(R.round(4).to_string(), flush=True)


if __name__ == "__main__":
    f = globals()[sys.argv[1]]; f(*sys.argv[2:])

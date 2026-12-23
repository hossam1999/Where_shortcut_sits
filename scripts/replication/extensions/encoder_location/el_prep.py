"""A81 steps 1 and 3: inventory and features (GPU).  No label is read here except by the unchanged sets of A74 / A79.
    python el_prep.py inventory        hashes of everything reused, PanDerm-L's two interactions reproduced -> inventory.json
    python el_prep.py views DINO|DL    view 0 of both recipes equals the encoder's plain forward pass (real weights, four images)
    python el_prep.py feats DINO|DL    Part D: v8feats.run, masked view, HIBA clean / inside / outside; Part H: four blocks, ISIC 2019 main design, whole and masked image
    python el_prep.py check DINO|DL    checks and hashes -> features_<encoder>.json (commit and push before selection)"""
import json, os, subprocess, sys, time
STAGE = sys.argv[1] if __name__ == "__main__" else ""
if STAGE in ("inventory", "check"): os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import el as L; lc, H = L.lc, L.H
DINO_PTH = Path("/workspace/data/torch_hub/checkpoints/dinov2_vitl14_pretrain.pth"); DINO_CODE = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"; DL_REPO = "redlessone/DermLIP_PanDerm-base-w-PubMed-256"; HF = Path("/workspace/.hf_home"); DERM1M = Path("/workspace/third_party/Derm1M")


def weight_files(enc):
    """{name: sha256} of the weight file(s) and the revision of the loader code."""
    if enc == "DINO": return {"weights": "dinov2_vitl14_pretrain.pth", "sha256": lc.sha_file(DINO_PTH), "loader": "torch hub facebookresearch/dinov2, main", "loader_commit": DINO_CODE}
    s = sorted((HF / "hub" / ("models--" + DL_REPO.replace("/", "--")) / "snapshots").glob("*")); assert len(s) == 1, s; f = {p.name: lc.sha_file(p) for p in sorted(s[0].glob("open_clip_*")) }; c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=DERM1M, capture_output=True, text=True, check=True).stdout.strip()
    return {"weights": DL_REPO, "revision": s[0].name, "sha256": f, "loader": "SiyuanYan1/Derm1M", "loader_commit": c}


def write(n, o): L.RES.mkdir(parents=True, exist_ok=True); (L.RES / n).write_text(json.dumps(o, indent=1)); print(n, json.dumps(o)[:3000], flush=True)


def inventory(): i = L.inventory(); print("INVENTORY_OK", len(i), "files", flush=True); write("inventory.json", {"utc": time.strftime("%F %H:%M", time.gmtime()), "reused_files_sha256": i, "panderm_l_reproduced": L.reproduce()})


# ------------------------------------------------------------------ encoders
def gpu():
    import torch; assert torch.cuda.is_available(); torch.cuda.init(); sys.path[:0] = [str(lc.REP / p) for p in ("v8", "final", "v17", "arm_v3", "p27_padufes")] + [str(lc.ROOT / "src")]; import evaluate, v8feats, v17feat, armv3; lc.check_modules("evaluate", "v8feats", "v17feat", "armv3"); v8feats.OUT = L.PRIV / "feats"; v8feats.OUT.mkdir(parents=True, exist_ok=True); (L.PRIV / "pd").mkdir(exist_ok=True); return torch, v8feats, v17feat, armv3, evaluate


def dino_step(torch, F17, m, blocks):
    """x (b, 3, 224, 224) -> (b, 8, 4, 1024): mean patch token after the given blocks and the class token after the final norm, per dihedral view."""
    cap = {}
    for l in blocks: m.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1)))
    def step(x): v = F17.views(x); g = m(v.flatten(0, 1)).float(); return torch.stack([cap[l] for l in blocks] + [g], 1).view(len(x), 8, len(blocks) + 1, -1)
    return step


def hair_model(enc):
    """(step(x) -> (b, 4, dim) mean over 8 views, transform, plain(x) -> embedding of the untouched image, per view step)"""
    torch, V, F17, *_ = gpu()
    if enc == "DINO":
        pool, tf = V.encoder("dino"); m = dict(zip(pool.__code__.co_freevars, (c.cell_contents for c in pool.__closure__)))["m"]; assert len(m.blocks) == 24 and not m.training; s = dino_step(torch, F17, m, L.ENC[enc]["blocks"]); return (lambda x, chk=False: s(x).mean(1)), tf, (lambda x: m.forward_features(x)["x_norm_clstoken"].float()), s
    import dlsame as S; assert Path(S.__file__).resolve() == lc.REP / "final/dlsame.py" and S.BLOCKS == L.ENC[enc]["blocks"]; m, tf, cap, _ = S._encoder("cuda"); assert not m.training; return (lambda x, chk=False: S._batch(m, cap, x, check=chk)), tf, (lambda x: m.encode_image(x).float()), (lambda x: S._reference(m, cap, x))


def make_inputs(P27, armv3):
    """Loaders that rebuild A74's / A79's arrays and stop if one differs from its audited hash."""
    d, f = L.hiba_table(); R = {q.image: q for q in f.itertuples()}; M = np.load(L.HIBA / "masks224.npy"); Md = {n: M[i] for i, n in enumerate(d.image)}
    def disc(v):
        def load(n):
            q = R[n]; a = lc.version(np.load(q.clean), None if v == "clean" else lc.xy_of(q, v), v, P27.render, None, None)
            if lc.sha_array(a) != (q.clean_sha1 if v == "clean" else getattr(q, "sha_" + v)): raise RuntimeError(f"{n} {v}: input differs from the audited array")
            return a
        return load
    import hl_prep as Q; p = pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}).set_index("image"); k = pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str}); r = dict(zip(k.image, k.row)); G = np.load(H.PRIV / "masks224.npy", mmap_mode="r")
    def hair(v):
        def load(i):
            a = Q.read(i); a = armv3.mask_image(a, np.asarray(G[r[i]])) if v == "masked" else a
            if lc.sha_array(a) != p.at[i, "sha_" + v]: raise RuntimeError(f"{i} {v}: input differs from the audited array")
            return a
        return load
    return list(f.image), Md, disc, sorted(set(L.main_design().image)), hair


def views(enc):
    """Both recipes: view 0 is the untouched input, and its features equal a plain forward pass."""
    torch, V, F17, armv3, P27 = gpu(); from PIL import Image; names, Md, disc, _, _ = make_inputs(P27, armv3); pool, tf = V.encoder(L.ENC[enc]["v8"]); x = torch.stack([tf(Image.fromarray(disc("clean")(n))) for n in names[:4]]).cuda(); rel = lambda a, b: float((a - b).abs().max() / b.abs().max()); o = {}
    with torch.inference_mode():
        assert torch.equal(armv3.D4[0](x), x) and torch.equal(F17.views(x)[:, 0], x); al = torch.cat([T(x) for T in armv3.D4]); o["part_D_view0_vs_plain"] = rel(pool(al)[:4], pool(x))
        if enc == "DINO": m = dict(zip(pool.__code__.co_freevars, (c.cell_contents for c in pool.__closure__)))["m"]; last = m.get_intermediate_layers(x, n=1, return_class_token=True, norm=True)[0]; o["last_layer_class_token_vs_official_forward"] = rel(last[1], m(x))
    del pool; torch.cuda.empty_cache(); step, tf2, plain, per = hair_model(enc); x = torch.stack([tf2(Image.fromarray(disc("clean")(n))) for n in names[:4]]).cuda()
    with torch.inference_mode():
        z = step(x, True); assert z.shape == (4, 4, L.ENC[enc]["dim"])                                    # DL: dlsame._batch itself asserts that view 0 of the batch equals encode_image(x)
        if enc == "DINO": o["part_H_view0_vs_plain"] = rel(per(x)[:, 0, 3], plain(x)); one = torch.stack([per(F17.views(x)[:, k])[:, 0] for k in range(8)]).mean(0)
        else: one = per(x); m8 = torch.stack([plain(F17.views(x)[:, k]) for k in range(8)]); o["part_H_view0_vs_plain"] = rel(m8[0], plain(x)); o["part_H_embedding_is_the_mean_of_eight_plain_passes"] = rel(z[:, 3], m8.mean(0))
        o["part_H_batch_of_views_vs_one_view_at_a_time"] = rel(z, one)
    assert max(o.values()) < 1e-3, o; write(f"views_{enc}.json", {"encoder": L.ENC[enc]["name"], "relative_differences": o, "images": 4, **weight_files(enc)}); print("VIEWS_OK", enc, flush=True)


# ------------------------------------------------------------------ extraction
def feats(enc):
    torch, V, F17, armv3, P27 = gpu(); from PIL import Image; L.inventory(); names, Md, disc, him, hair = make_inputs(P27, armv3); e8 = L.ENC[enc]["v8"]
    for v in ("clean",) + lc.POS: pd.DataFrame({"name": names}).to_csv(V.OUT / f"HIBA_{v}_{e8}_names.csv", index=False); V.run(None, e8, ["masked"], names=names, loader=disc(v), M=Md, tag=f"HIBA_{v}"); torch.cuda.empty_cache()
    print("PART_D_DONE", enc, flush=True); step, tf, *_ = hair_model(enc)
    class D(torch.utils.data.Dataset):
        def __init__(s, load): s.load = load
        def __len__(s): return len(him)
        def __getitem__(s, i): return tf(Image.fromarray(np.ascontiguousarray(s.load(him[i])))), i
    for v in ("masked", "clean"):
        o = L.hair_file(enc, v)
        if o.exists(): print("exists", o.name, flush=True); continue
        F = np.zeros((len(him), 4, L.ENC[enc]["dim"]), np.float16); t0 = time.time(); seen = 0
        with torch.inference_mode():
            for b, (x, ix) in enumerate(torch.utils.data.DataLoader(D(hair(v)), batch_size=32, num_workers=6, pin_memory=True, prefetch_factor=4)):
                z = step(x.cuda(non_blocking=True), b == 0); assert z.shape == (len(ix), 4, L.ENC[enc]["dim"]) and torch.isfinite(z).all(); F[ix.numpy()] = z.cpu().numpy().astype(np.float16); seen += len(ix)
                if b % 50 == 0: print("hair", v, enc, seen, "/", len(him), f"{time.time() - t0:.0f}s", flush=True)
        assert seen == len(him) and np.isfinite(F).all(); t = o.with_name("tmp_" + o.name); np.savez(t, keys=np.array(him, dtype=str), F=F); os.replace(t, o); print("HAIR_DONE", v, enc, F.shape, f"{(time.time() - t0) / len(him):.3f} s/img", flush=True)
    print("FEATS_DONE", enc, flush=True)


def check(enc):
    """Counts, coverage, and the clean / disc-outside masked view: equal features where the masked inputs are equal."""
    F = L.disc_feats(enc); same = ~F.d.masked_differs.astype(bool).to_numpy(); d = np.abs(F.M["clean"].astype(np.float64) - F.M["outside"]).max(1); ins = np.abs(F.M["clean"].astype(np.float64) - F.M["inside"]).max(1); st = L.hair_store(enc); e = L.main_design(); assert set(st.pos["clean"]) == set(st.pos["masked"]) == set(e.image)
    q = np.abs(st.F["clean"][1].astype(np.float32) - st.F["masked"][1].astype(np.float32)).max((1, 2)); assert d[same].max() == 0 and (ins > 0).mean() > .9 and (q > 0).mean() > .9
    write(f"features_{enc}.json", {"encoder": L.ENC[enc]["name"], **weight_files(enc), "HIBA_images": len(F.d), "HIBA_masked_input_equal_clean_vs_disc_outside": int(same.sum()), "largest_feature_difference_there": float(d[same].max()), "HIBA_features_changed_by_the_disc_inside": int((ins > 0).sum()), "hair_images": len(st.pos["clean"]), "hair_images_changed_by_the_mask": int((q > 0).sum()), "features_sha256": L.feature_hashes(enc)}); print("CHECK_DONE", enc, flush=True)


if __name__ == "__main__": {"inventory": inventory, "views": views, "feats": feats, "check": check}[STAGE](*sys.argv[2:])

"""A63-P9c unit tests and toy check (run before any calibration run).

    P9C_SLVR_CODE=/workspace/ext/silverlining /workspace/envs/slvr/bin/python -m pytest -q tests/test_p9c_silverlining.py
"""
import math, os, sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/replication/p9c_silverlining"))
import data as D  # noqa: E402
import clean as C  # noqa: E402
import model as M  # noqa: E402
import train as T  # noqa: E402

CODE = os.environ.get("P9C_SLVR_CODE", "/workspace/ext/silverlining")
HAVE_NPZ = os.path.exists(D.PNU_NPZ)


def _their_pnu():
    sys.path.insert(0, CODE)
    import constants
    constants.PNU_DIR = D.PNU_NPZ
    from dataloaders import pnu_dataset
    return pnu_dataset


@pytest.mark.skipif(not HAVE_NPZ, reason="data")
@pytest.mark.parametrize("setting", ["pnu_spatial", "pnu_spectral", "pnu_both"])
def test_render_matches_their_loader(setting):
    """Bias labels identical on every image; pixels identical (uint8 before normalisation; normalised within 1e-6) on a sample."""
    pnu = _their_pnu()
    tr_bp, te_bp = D.splitups(setting)
    d = D.load_npz()
    for split, bp, counter in [("train", tr_bp, False), ("valid", te_bp, False), ("test", te_bp, True)]:
        theirs = pnu.PnuDataset(split=split, bias_perc=bp, counter_bias=counter, cache=False)
        X, y = d[split]
        yb = D.get_bias_labels(y, bp)
        assert (theirs.df.bias_labels.values == yb).all()
        ours = D.render(X[:0], y[:0], bp, counter)  # smoke
        rng = np.random.default_rng(0)
        for i in rng.choice(len(y), 25, replace=False).tolist() + [int(np.where(yb != 0)[0][0])]:
            from PIL import Image
            a = np.asarray(theirs.apply_bias(Image.fromarray(X[i]).convert("RGB"), int(y[i]), int(yb[i]), counter))
            b = np.asarray(D.apply_bias(Image.fromarray(X[i]).convert("RGB"), int(y[i]), int(yb[i]), counter))
            assert np.array_equal(a, b)
            t = theirs[i]["img"]
            o = D.normalize(torch.from_numpy(b.transpose(2, 0, 1).copy())[None], "cpu")[0]
            assert torch.allclose(t, o, atol=1e-6)


def test_patchify_roundtrip_and_index():
    x = torch.zeros(1, 3, 224, 224)
    x[0, :, 14 * 2 + 3, 14 * 5 + 7] = 1.0          # patch (row 2, col 5) -> index 37
    P = M.patchify(x, 14)
    assert P.shape == (1, 256, 3, 14, 14)
    assert torch.nonzero(P.flatten(2).sum(-1)[0]).flatten().tolist() == [37]
    y = torch.randn(2, 3, 224, 224)
    assert torch.equal(M.unpatchify(M.patchify(y, 14), 14), y)
    import einops
    assert torch.equal(M.patchify(y, 14), einops.rearrange(y, "b c (h p1) (w p2) -> b (h w) c p1 p2", p1=14, p2=14))


def test_attention_equals_eqs_2_to_5():
    torch.manual_seed(0)
    att = M.Attention(8).double(); fc = torch.nn.Linear(8, 2).double()
    h = torch.randn(3, 5, 8, dtype=torch.double)
    o, alpha = att(h); z = o.mean(1); logits = fc(z)
    Wq, Wk, Wv = (w.weight.detach().numpy().T for w in (att.Wq, att.Wk, att.Wv))
    for b in range(3):
        H = h[b].numpy()
        a = (H @ Wq) @ (H @ Wk).T / math.sqrt(8)
        al = np.exp(a - a.max(1, keepdims=True)); al /= al.sum(1, keepdims=True)
        oo = al @ (H @ Wv); zz = oo.mean(0)
        assert np.allclose(alpha[b].detach().numpy(), al, atol=1e-10)
        assert np.allclose(z[b].detach().numpy(), zz, atol=1e-10)
        assert np.allclose(logits[b].detach().numpy(), fc.weight.detach().numpy() @ zz + fc.bias.detach().numpy(), atol=1e-10)


def test_debiaser_shapes_and_scores():
    deb = M.PaperDebiaser(14)
    logits, alpha = deb(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 2) and alpha.shape == (2, 256, 256)
    s = M.PaperDebiaser.patch_scores(alpha)
    assert s.shape == (2, 256) and torch.allclose(s.sum(1), torch.ones(2), atol=1e-4)


def test_class_union_eq6_eq13():
    n, N = 12, 16
    rng = np.random.default_rng(1)
    s = torch.tensor(rng.random((n, N)))
    y = torch.tensor([0] * 6 + [1] * 6); yb = torch.tensor([1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1])
    for d_y in ("all", "shortcut"):
        U = C.class_union(s, y, yb, 2, d_y)
        for c in (0, 1):
            m = (y == c).numpy() & ((yb != 0).numpy() if d_y == "shortcut" else True)
            want = sorted(np.argsort(-s.numpy()[m].mean(0))[:2].tolist())
            assert U["per_class"][c] == want
        assert U["union"] == sorted(set(U["per_class"][0]) | set(U["per_class"][1]))


def test_spatial_clean_masks_union_only():
    x = torch.randn(4, 3, 224, 224)
    u = [0, 15, 37]
    y = C.spatial_clean(x, u, 14)
    P, Q = M.patchify(x, 14), M.patchify(y, 14)
    keep = [i for i in range(256) if i not in u]
    assert torch.equal(P[:, keep], Q[:, keep]) and (Q[:, u] == 0).all()
    import inspect
    assert "label" not in inspect.signature(C.spatial_clean).parameters


def test_spectral_clean_eq14():
    """FFT(output) = (G(k) + conj(G(-k)))/2 with G = F except on the union patches, where |G| = b|F| + (1-b)|F_ref|, phase kept."""
    torch.manual_seed(0)
    x, r = torch.randn(1, 1, 224, 224, dtype=torch.double), torch.randn(1, 1, 224, 224, dtype=torch.double)
    u, beta = [136, 37], 0.95
    out = C.spectral_clean(x, r, u, 14, beta)
    F = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1)); Fr = torch.fft.fftshift(torch.fft.fft2(r), dim=(-2, -1))
    mask = torch.zeros(224, 224, dtype=torch.bool)
    for i in u:
        rr, cc = divmod(i, 16); mask[rr * 14:(rr + 1) * 14, cc * 14:(cc + 1) * 14] = True
    G = torch.where(mask, (beta * F.abs() + (1 - beta) * Fr.abs()) * torch.exp(1j * torch.angle(F)), F)[0, 0]
    Gu = torch.fft.ifftshift(G, dim=(-2, -1))
    Gm = torch.roll(torch.flip(Gu, dims=(0, 1)), shifts=(1, 1), dims=(0, 1))      # G(-k)
    want = (Gu + torch.conj(Gm)) / 2
    got = torch.fft.fft2(out[0, 0].double())  # spectral_clean computes in float32
    assert torch.allclose(got, want, atol=2e-6 * want.abs().max())
    assert torch.allclose(C.spectral_clean(x, r, [], 14, beta).double(), x, atol=1e-5)


def test_pick_refs():
    g = torch.Generator().manual_seed(0)
    pool = torch.tensor([0, 0, 1, 1, 1, 0])
    own = torch.tensor([0, 1] * 50)
    j = C.pick_refs(100, pool, own, g)
    assert (pool[j] != own).all()
    j2 = C.pick_refs(400, pool, None, g)
    assert set(pool[j2].tolist()) == {0, 1}


def test_write_as_code():
    x = torch.randn(5, 3, 8, 8)
    u = C.write_as_code(x)
    assert u.dtype == np.uint8 and u.min() == 0 and u.max() == 255
    ref = ((x.numpy() - x.numpy().min()) / (x.numpy().max() - x.numpy().min()) * 255).astype(np.uint8)
    assert np.array_equal(u, ref)


@pytest.mark.skipif(not HAVE_NPZ, reason="data")
def test_calibration_split_and_no_test_access(monkeypatch):
    d = D.load_npz(); y = d["train"][1]
    tp, pool = D.calibration_split(y)
    assert len(pool) == 707 and len(tp) == 4001
    assert len(np.intersect1d(tp, pool)) == 0 and np.array_equal(np.union1d(tp, pool), np.arange(len(y)))
    for c in (0, 1):
        assert abs((y[pool] == c).mean() - (y == c).mean()) < 0.005
    real = np.load

    class Guard(dict):
        def __getitem__(self, k):
            if k.startswith("test"):
                raise AssertionError("calibration path opened the test split")
            return dict.__getitem__(self, k)

    def fake_load(p, *a, **k):
        z = real(p, *a, **k)
        return Guard({kk: z[kk] for kk in z.files if not kk.startswith("test")})
    monkeypatch.setattr(D.np, "load", fake_load)
    b = D.build("pnu_spatial", "calib")
    ev = b["eval"]
    assert ev["split"] == "calib_counter" and len(ev["label"]) == 707
    assert set(ev["img_idx"].tolist()) == set(pool.tolist())
    # the code's rule: per class int(n_c * frac) shortcut labels, then ONE seed-42 permutation over the split (so only the total
    # is exact; the per-class rate is approximately frac)
    lab = ev["label"].numpy()
    assert (ev["bias_label"].numpy() != 0).sum() == sum(int((lab == c).sum() * 0.5) for c in (0, 1))
    tr = b["train"]; lab = tr["label"].numpy()
    assert (tr["bias_label"].numpy() != 0).sum() == sum(int((lab == c).sum() * 0.95) for c in (0, 1))


def test_code_debiaser_equals_released_biaslearner():
    """C3 = 'code': our CodeDebiaser reproduces the released networks_bias.BiasLearner (pnu configuration) output and last-layer
    attention exactly when given the same weights."""
    sys.path.insert(0, CODE)
    from engine import networks_bias
    torch.manual_seed(0)
    theirs = networks_bias.BiasLearner(num_classes=2, num_bias_classes=4, in_channel=3, img_sz=56, patch_size=14,
                                       num_attn_layers=3, num_heads=4, mlp_ratio=1).eval()
    ours = M.CodeDebiaser(14, img_sz=56).eval()
    sd = {}
    for k, v in theirs.state_dict().items():
        if k.startswith("fc2"):
            continue
        k2 = k.replace("feature_extractor.layer0.", "phi.layer0.").replace("feature_extractor.resnet.", "phi.").replace("fc1.", "fc.")
        if k2.startswith("phi.") and k2.split(".")[1] in ("conv1", "bn1", "fc"):
            continue                                   # torchvision stem / head not used by their FeatureExtractor.forward
        sd[k2] = v
    missing, unexpected = ours.load_state_dict(sd, strict=False)
    assert not unexpected and all(m.startswith("phi.layer0.1") is False for m in missing), (missing, unexpected)
    x = torch.randn(2, 3, 56, 56)
    with torch.no_grad():
        t = theirs(x); o, w = ours(x)
    assert torch.allclose(t["fc1"], o, atol=1e-5) and torch.allclose(t["attn_wts"][-1], w, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gpu")
@pytest.mark.parametrize("block", ["code", "paper"])
def test_toy_check(monkeypatch, block):
    """Toy: 56x56 two-class images; a weak central disk is the real signal; a bright square in the top-left (class 0) / an "L" mark
    in the top-right (class 1) patch is the shortcut on 95 % of training images and reversed on half of the test images. The spatial union must
    contain both square patches, and the classifier on corrected images must beat the one on raw images on the counter half."""
    g = np.random.default_rng(0)

    def make(n, frac, counter):
        y = np.repeat([0, 1], n // 2)
        X = np.clip(g.normal(0.35, 0.12, (n, 56, 56)), 0, 1)
        yy, xx = np.mgrid[:56, :56]
        disk = ((yy - 28) ** 2 + (xx - 28) ** 2) < 10 ** 2
        X[y == 1] += 0.03 * disk
        yb = np.zeros(n, int)
        for c in (0, 1):
            idx = np.where(y == c)[0]; yb[idx[: int(len(idx) * frac)]] = 1
        for i in np.where(yb == 1)[0]:
            lab = 1 - y[i] if counter else y[i]
            if lab == 0:                      # filled square, top-left patch (as "R" top-left)
                X[i, 3:11, 3:11] = 1.0
            else:                             # an "L"-shaped mark, top-right patch (as "L" top-right); a different shape is
                X[i, 3:11, 45:47] = 1.0       # needed because Eqs. 1-5 have no position embedding (permutation-invariant)
                X[i, 9:11, 45:53] = 1.0
        u8 = (np.clip(X, 0, 1) * 255).astype(np.uint8)
        img = torch.from_numpy(np.repeat(u8[:, None], 3, 1))
        return {"img": img, "label": torch.from_numpy(y), "bias_label": torch.from_numpy(yb), "img_idx": torch.arange(n), "split": "toy"}

    data = {"train": make(800, 0.95, False), "valid": make(200, 0.5, False), "eval": make(400, 0.5, True)}
    monkeypatch.setattr(T, "EPOCHS", 8)
    net = M.PaperDebiaser(14) if block == "paper" else M.CodeDebiaser(14, img_sz=56)
    deb, _ = T.fit(net, data["train"], data["valid"], "spatial", 0, lambda s: None, "toy_deb", debiaser=True)
    sc = T.train_scores(deb, data["train"], "spatial")
    U = C.class_union(sc, data["train"]["label"], data["train"]["bias_label"], 1, "all")
    print("toy", block, "union", U)
    if block == "paper":
        # A63-P9c addendum: the as-written single attention (Eqs. 2-5, no normalisation / position embedding) gives the marked
        # patches the LOWEST attention, so Eq. 6 cannot find them; recorded as a finding (not asserted)
        pytest.xfail(f"as-written attention block does not localise the shortcut in the toy: {U}")
    assert 0 in U["union"] and 3 in U["union"], U
    gen = torch.Generator().manual_seed(0)
    cl = {k: T.correct_split(v, "spatial", U["union"], gen, shuffle=(k == "train")) for k, v in data.items()}
    res = {}
    for name, dd in (("raw", data), ("clean", cl)):
        clf, _ = T.fit(M.Classifier(), dd["train"], dd["valid"], "spatial", 0, lambda s: None, "toy_clf", debiaser=False)
        p = T.predict(clf, dd["eval"], "spatial"); yb = dd["eval"]["bias_label"].numpy() != 0
        res[name] = T.auroc(dd["eval"]["label"].numpy()[yb], p[yb])
    print("toy", block, U, res)
    assert res["clean"] > res["raw"] + 0.2, res

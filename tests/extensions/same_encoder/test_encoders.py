"""The two frozen encoders and the four feature blocks (random images, CPU)."""
import numpy as np, pytest, torch
import se as S, se_feats as F
pytestmark = pytest.mark.skipif(not (S.PTH.exists() and S.C.NPZ.exists()), reason="weights not here")
torch.set_num_threads(2)


def x(n=2, seed=0): return torch.randn(n, 3, 224, 224, generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module", params=["B21k", "B1k"])
def enc(request): return request.param, S.encoder(request.param)                                # loading checks both file hashes


def reference(name):
    if name == "B21k": import timm; r = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0); r.load_pretrained(str(S.C.NPZ)); return r.eval()
    import torchvision; r = torchvision.models.vit_b_16(weights=None); r.load_state_dict(torch.load(S.PTH, weights_only=True)); return r.eval()


@torch.inference_mode()
def test_class_token_is_the_encoders_own_output(enc):
    name, e = enc; r = reference(name); c = e[2](x()); want = r(x())
    if name == "B1k": c = r.heads(c)                                                              # torchvision's own classifier on our token gives torchvision's own logits
    assert torch.allclose(c, want, atol=2e-3, rtol=1e-3) and not any(p.requires_grad for p in e[0].parameters()) and not e[0].training


@torch.inference_mode()
def test_blocks_8_9_11_and_the_class_token_are_captured_for_every_view(enc):
    name, e = enc; r = reference(name); f = S.view_features(e, x()); assert f.shape == (2, 8, 4, 768); B = r.blocks if name == "B21k" else r.encoder.layers; cap = {}; hs = [b.register_forward_hook(lambda m, i, o, j=j: cap.__setitem__(j, o)) for j, b in enumerate(B, 1)]; n = 0
    for flip in (False, True):
        for k in range(4):                                                                         # each view run on its own through the independent model
            r(torch.rot90(torch.flip(x(), [-1]) if flip else x(), k, [-2, -1]))
            for q, l in enumerate((8, 9, 11)): assert torch.allclose(f[:, n, q], cap[l][:, 1:].mean(1), atol=2e-3, rtol=1e-3)
            n += 1
    [h.remove() for h in hs]; assert n == 8 and len({round(float(f[0, v, 3, 0]), 5) for v in range(8)}) == 8 and not e[1][0]._forward_hooks      # eight different views, no hook left


def test_extraction_keeps_the_order_and_averages_the_views(enc, tmp_path, monkeypatch):
    name, e = enc; monkeypatch.setattr(S, "PRIV", tmp_path); monkeypatch.setattr(F, "WORKERS", 0); r = np.random.default_rng(0); im = {k: r.integers(0, 255, (224 + 30 * i, 224 + 80 * i, 3), np.uint8) for i, k in enumerate("cab")}; F.extract(e, "t", list("cab"), im.get, batch=2, dev="cpu"); z = np.load(tmp_path / "pd/t.npz"); assert z["keys"].tolist() == list("cab") and z["F"].shape == (3, 4, 768)
    from PIL import Image
    with torch.inference_mode():
        for i, k in enumerate("cab"): t = torch.stack([S.C.eval_tensor(Image.fromarray(im[k]))]); assert t.shape == (1, 3, 224, 224) and np.allclose(z["F"][i], S.view_features(e, t)[0].mean(0).numpy(), rtol=5e-3, atol=5e-3)
    with pytest.raises(AssertionError): F.extract(e, "u", ["a", "a"], im.get, dev="cpu")

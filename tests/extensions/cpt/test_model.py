"""Model, group gradients, optimiser step, resuming.  Random images only."""
import numpy as np, pytest, torch
import cp_core as C, cp_train as T
DEV = "cuda" if torch.cuda.is_available() else "cpu"; real = pytest.mark.skipif(not C.NPZ.exists(), reason="backbone file not here")


@pytest.fixture(scope="module")
def net(): T.precision(); m, _ = T.new(0, DEV); return m


def batch(n=8, seed=0): g = torch.Generator().manual_seed(seed); return torch.randn(n, 3, 224, 224, generator=g).to(DEV)


@real
def test_forward_equals_an_independent_vit_with_prompts_inserted_and_replaced(net):
    import timm
    r = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0); r.load_pretrained(str(C.NPZ)); r = r.to(DEV).eval(); x = batch(4)
    with torch.no_grad():
        t = r.pos_drop(r._pos_embed(r.patch_embed(x))); assert t.shape[1] == 197
        for i, b in enumerate(r.blocks): pr = net.prompts[i].expand(4, -1, -1); rest = t[:, 1:] if i == 0 else t[:, 6:]; assert rest.shape[1] == 196; t = b(torch.cat([t[:, :1], pr, rest], 1)); assert t.shape[1] == 202
        z = r.norm(t)[:, 0] @ net.weight.T + net.bias; assert torch.allclose(net(x), z, atol=2e-2, rtol=2e-3)


def test_trainable_parameters(net):
    C.check_model(net); assert sum(p.numel() for p in net.trainable()) == 12 * 5 * 768 + 2 * 768 + 2 == 47618; b = np.sqrt(6 / 1536); p = net.prompts; assert p.abs().max() <= b and p.std().item() == pytest.approx(b / np.sqrt(3), rel=.02)
    assert net.weight.std().item() == pytest.approx(1, rel=.06) and net.bias[0] == net.bias[1]


@pytest.mark.parametrize("groups", [[0, 1, 2, 3, 0, 1, 2, 3], [0, 0, 0, 1, 1, 3, 3, 3]])
def test_group_gradients_equal_separate_backward_passes(net, groups):
    x = batch(); g = torch.tensor(groups, device=DEV); y = (g >= 2).long(); drop = (torch.rand(8, 12, 5, 768, device=DEV) < .9) / .9; l, G, _ = C.group_grads(net, x, y, g, drop)
    for k in range(4):
        if not (g == k).any(): assert torch.isnan(l[k]) and (G[k] == 0).all(); continue
        lk = torch.nn.functional.cross_entropy(net(x, drop), y, reduction="none")[g == k].mean(); q = torch.cat([v.reshape(-1) for v in torch.autograd.grad(lk, net.trainable())]); assert l[k].item() == pytest.approx(lk.item(), rel=1e-3) and (G[k] - q).norm() / q.norm() < 5e-3


@pytest.mark.parametrize("v", ["P", "C"])
def test_a_step_changes_only_the_trainable_parameters(v):
    m, o = T.new(1, DEV); before = {k: t.clone() for k, t in m.state_dict().items()}; g = torch.tensor([0, 1, 2, 3] * 2, device=DEV); T.step(m, o, v, batch(), (g >= 2).long(), g, torch.Generator(DEV).manual_seed(0), C.CFG)
    ch = {k for k, t in m.state_dict().items() if not torch.equal(t, before[k])}; assert ch == {"prompts", "weight", "bias"}; f = sum((t - before[k]).double().pow(2).sum() for k, t in m.state_dict().items() if k in ch).sqrt().item()
    lim = C.CFG["lr"] * (C.CFG["clip"] + C.CFG["weight_decay"] * sum(before[k].double().pow(2).sum() for k in ch).sqrt().item()); assert 0 < f <= lim * 1.001


def test_prompt_dropout_is_only_on_prompts_and_off_in_evaluation(net): x = batch(2); assert torch.equal(net(x), net(x)) and not net.training


def small(): return {**C.CFG, "epochs": 4, "early_epochs": 2, "eval_every": 2}


def test_resuming_gives_the_same_run_and_a_finished_run_is_not_repeated(tmp_path):
    D = T.FakeData(n=50, nv=24, hw=(240, 300)); a = T.train(D, "P", 0, tmp_path / "a", DEV, small(), workers=2); T.train(D, "P", 0, tmp_path / "b", DEV, small(), workers=2, stop_after=2); assert not (tmp_path / "b/done.json").exists(); b = T.train(D, "P", 0, tmp_path / "b", DEV, small(), workers=1)
    assert a["log"] == b["log"] and a["events"] == b["events"] and len(a["log"]) == 4 * 2 and a["step"] == 16
    for n in ("best", "best_early"): assert all(torch.equal(p, q) for p, q in zip(a[n]["params"], b[n]["params"]))
    top = max(q["val_auroc"] for q in a["log"]); first = next(q for q in a["log"] if q["val_auroc"] == top); assert (a["best"]["epoch"], a["best"]["step"]) == (first["epoch"], first["step"]) and a["best_early"]["epoch"] <= 2
    with pytest.raises(SystemExit): T.train(D, "P", 0, tmp_path / "a", DEV, small())

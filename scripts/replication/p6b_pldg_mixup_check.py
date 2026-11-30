"""P6b fidelity check (author's request 2026-11-30; findings only, nothing changed): how PLDG's domain-mixup pairs are built,
with the released code itself (PLDG @ 1dd9999 `Latent_EPVT.forward_prompt`, `algorithms.py:3528-3570`, and
`misc.my_random_pairs_of_minibatches`, `lib/misc.py:182-208`), on CPU, as the P6 audit's d6 check (docs/P6_EPVT_AUDIT.md).

Each of the 130 images of a step carries its own id as its pixel value and as its label, and its pseudo-domain; every domain
prompt is the constant of its domain index. The network and the loss are replaced by recorders, so the real forward_prompt
runs unchanged and we read back, per mixed row: which two images were mixed (x_mix = lam*x_i + (1-lam)*x_j), which labels the two
loss terms used (y_i, y_j) and which domain prompt was prepended. Counted over 1,000 steps:
  (1) rows whose labels are not the labels of the two mixed images (EPVT's released d6 pattern);
  (2) rows that are not mixed at all (an image mixed with itself: the larger pseudo-domain's surplus of each pair);
  (3) rows whose prompt is not the pseudo-domain of x_i, and not the pseudo-domain of either mixed image.
The same counts for EPVT with A36 (`DoPrompt_group_decompose.forward_prompt`, algorithms.py:2105) (`third_party/epvt` with mixup_eq3.patch, the code our P6 EPVT runs used), for comparison.
Pseudo-domain sizes are not saved by their trainer, so batches are drawn i.i.d. from two assumed cluster proportions.

    /workspace/envs/pldg/bin/python scripts/replication/p6b_pldg_mixup_check.py
"""
import contextlib, importlib, sys, types
import numpy as np
import torch

STEPS, B = 1000, 130


def recorder(mod):
    rec = {}
    mod.PrependPrompt = lambda feat, prompts: (rec.__setitem__("prompt", prompts.reshape(len(prompts), -1)[:, 0].round().long()), contextlib.nullcontext())[1]
    beta = np.random.beta
    mod.np = types.SimpleNamespace(random=types.SimpleNamespace(beta=lambda a, b: rec.__setitem__("lam", beta(a, b)) or rec["lam"]))
    ce = torch.nn.functional.cross_entropy
    mod.F = types.SimpleNamespace(cross_entropy=lambda logit, y: rec.setdefault("y", []).append(y.clone()) or ce(logit, torch.zeros_like(y)))
    return rec


def check(lam, xmix, yi, yj):
    """rows whose (x_i, x_j) are not (y_i, y_j): with ids as labels, x_mix must equal lam*y_i + (1-lam)*y_j"""
    return ~torch.isclose(xmix, lam * yi.double() + (1 - lam) * yj.double(), atol=1e-6)


def pldg(props, seed=0):
    sys.path.insert(0, "/workspace/third_party/pldg")
    alg = importlib.import_module("domainbed.algorithms"); rec = recorder(alg)
    ns = types.SimpleNamespace(featurizer=None)
    ns.taskprompt_decomposition = lambda: torch.arange(5, dtype=torch.float64).view(5, 1, 1).expand(5, 4, 8)
    ns.minibatch_domain_prompt = lambda mb, tp: alg.Latent_EPVT.minibatch_domain_prompt(ns, mb, tp)
    ns.network = lambda x: (rec.__setitem__("x", x.reshape(len(x), -1)[:, 0].clone()), torch.zeros(len(x), 2))[1]
    rng = np.random.default_rng(seed); torch.manual_seed(seed); np.random.seed(seed)
    c = dict(lab=0, self=0, p_i=0, p_none=0, rows=0)
    for _ in range(STEPS):
        pd = torch.from_numpy(rng.choice(len(props), size=B, p=props))
        ids = torch.arange(B, dtype=torch.float64)
        mb = [ids.view(B, 1), torch.arange(B), torch.zeros(B, dtype=torch.long), pd]
        rec.clear(); alg.Latent_EPVT.forward_prompt(ns, mb)
        lam, x, (yi, yj), pr = rec["lam"], rec["x"], rec["y"], rec["prompt"]
        bad = check(lam, x, yi, yj)
        # recover the mixed pair from the labels (valid where the label check passes)
        di, dj = pd[yi], pd[yj]
        c["lab"] += int(bad.sum()); c["self"] += int((yi == yj).sum()); c["rows"] += len(x)
        c["p_i"] += int((pr != di).sum()); c["p_none"] += int(((pr != di) & (pr != dj)).sum())
    return c


def epvt(seed=0):
    sys.path.insert(0, "/workspace/third_party/epvt")
    for k in [k for k in sys.modules if k.startswith("domainbed")]:
        del sys.modules[k]
    sys.path.remove("/workspace/third_party/pldg") if "/workspace/third_party/pldg" in sys.path else None
    alg = importlib.import_module("domainbed.algorithms"); assert "/third_party/epvt/" in alg.__file__; rec = recorder(alg)
    ns = types.SimpleNamespace(featurizer=None)
    tp = torch.arange(5, dtype=torch.float64).view(5, 1, 1).expand(5, 10, 8)
    ns.taskprompt_decomposition = lambda: tp
    # = EPVT's minibatch_domain_prompt (algorithms.py:2083-2089) with device="cpu" instead of "cuda" (CPU check)
    ns.minibatch_domain_prompt = lambda mb, t: t[torch.cat([torch.full((x.shape[0],), i, dtype=torch.int64) for i, (x, y) in enumerate(mb)])]
    ns.network = lambda x: (rec.__setitem__("x", x.reshape(len(x), -1)[:, 0].clone()), torch.zeros(len(x), 2))[1]
    torch.manual_seed(seed); np.random.seed(seed)
    c = dict(lab=0, self=0, p_i=0, p_none=0, rows=0)
    dom = torch.arange(B) // 26
    for _ in range(STEPS):
        ids = torch.arange(B, dtype=torch.float64)
        mb = [(ids[d * 26:(d + 1) * 26].view(26, 1), torch.arange(d * 26, (d + 1) * 26)) for d in range(5)]
        rec.clear(); alg.DoPrompt_group_decompose.forward_prompt(ns, mb)
        lam, x, (yi, yj), pr = rec["lam"], rec["x"], rec["y"], rec["prompt"]
        bad = check(lam, x, yi, yj); di, dj = dom[yi], dom[yj]
        c["lab"] += int(bad.sum()); c["self"] += int((yi == yj).sum()); c["rows"] += len(x)
        c["p_i"] += int((pr != di).sum()); c["p_none"] += int(((pr != di) & (pr != dj)).sum())
    return c


if __name__ == "__main__":
    fmt = lambda c: (f"rows {c['rows']}: labels not of the mixed pair {c['lab']} ({c['lab'] / c['rows']:.1%}); not mixed (image with "
                     f"itself) {c['self']} ({c['self'] / c['rows']:.1%}); prompt != pseudo-domain of x_i {c['p_i']} ({c['p_i'] / c['rows']:.1%}); "
                     f"prompt of neither mixed image {c['p_none']} ({c['p_none'] / c['rows']:.1%})")
    for name, props in (("equal clusters 0.25 x 4", [0.25] * 4), ("unequal clusters 0.40/0.30/0.20/0.10", [0.4, 0.3, 0.2, 0.1])):
        print(f"PLDG, {name}, {STEPS} steps of {B}: " + fmt(pldg(np.array(props))))
    print(f"EPVT (A36), 26 per domain x 5, {STEPS} steps: " + fmt(epvt()))

"""P6b port check (A44): activation checkpointing of PLDG's ViT-B/16 blocks gives the same losses and gradients as the plain
model (as scripts/replication/p6_ckpt_check.py for EPVT). Latent_EPVT, their skin hparams, 8 real bias-1 training images
through their training transform, pseudo-domain labels 0-3; both loss terms of Latent_EPVT.update (prompt pass with domain
mixup, then the adapter pass), gradients compared before the optimiser step. Also the peak memory of one full update at
their batch of 130."""
import os, sys, numpy as np, torch
sys.path.insert(0, "/workspace/third_party/pldg")
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True, warn_only=True)
import torch.nn.functional as F
from domainbed import algorithms, hparams_registry, datasets

HP = hparams_registry.default_hparams("Latent_EPVT", "DG_Dataset")
HP.update({"lr": 5e-6, "lr_classifier": 5e-5, "batch_size": 130, "wd_classifier": 1e-2, "prompt_dim": 4})


def build(ck):
    os.environ["PLDG_GRAD_CKPT"] = "1" if ck else "0"
    torch.manual_seed(0)
    return algorithms.get_algorithm_class("Latent_EPVT")((3, 224, 224), 2, 5, HP).cuda()


def grads(a, mb):
    """Latent_EPVT.update up to (not including) the optimiser steps; returns both losses and every gradient."""
    np.random.seed(0); torch.manual_seed(0)
    for o in (a.prompt_opt, a.optimizer, a.project_opt): o.zero_grad()
    _, loss_dp = a.forward_prompt(mb); loss_dp.backward()
    a.network.eval(); z = a.forward_raw(mb[0]); a.network.train()
    logit, bias = a.forward_second(mb[0], z)
    loss_a = F.cross_entropy(logit, mb[1]); loss_w = F.binary_cross_entropy(bias, a.all_bias_gt(mb[3], bias))
    (loss_a + HP["lambda"] * loss_w).backward()
    return (loss_dp.item(), loss_a.item(), loss_w.item()), {n: p.grad.detach().clone() for n, p in a.named_parameters() if p.grad is not None}


ds = datasets.DG_Dataset(root_dir="/workspace/data/pldg/bias1_1/ISIC2019_train/", domain=['clean', 'dark_corner', 'gel_bubble', 'hair', 'ruler'],
                         split='train', get_domain_label=True, get_cluster=True, color_jitter=True)
idx = np.random.RandomState(0).choice(len(ds), 8, replace=False)
torch.manual_seed(0)
items = [ds[int(i)] for i in idx]
mb = [torch.stack([it[0] for it in items]).cuda(), torch.tensor([it[1] for it in items]).cuda(),
      torch.tensor([int(it[2]) for it in items]).cuda(), torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]).cuda()]
res = []
for ck in (False, False, True):   # plain, plain again (GPU non-determinism baseline), checkpointed
    a = build(ck); a.train(); res.append(grads(a, mb)); del a; torch.cuda.empty_cache()
(l0, g0) = res[0]
for name, (l1, g1) in (("plain vs plain", res[1]), ("plain vs ckpt", res[2])):
    md = max(((g0[n] - g1[n]).abs().max() / (g0[n].abs().max() + 1e-12)).item() for n in g0)
    print(f"{name}: losses {l0} / {l1} max |d| {max(abs(u - v) for u, v in zip(l0, l1)):.2e}; gradients: {len(g0)} tensors, "
          f"same names {set(g0) == set(g1)}, max relative diff {md:.2e}")
# peak memory of one full update at their batch 130 (random tensors, 4 pseudo-domains)
a = build(True); a.train(); torch.cuda.reset_peak_memory_stats()
mbr = [torch.randn(130, 3, 224, 224).cuda(), torch.randint(0, 2, (130,)).cuda(), torch.randint(0, 5, (130,)).cuda(), torch.randint(0, 4, (130,)).cuda()]
a.update(mbr)
print(f"Latent_EPVT ckpt=True batch 130: peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB of {torch.cuda.get_device_properties(0).total_memory/2**30:.2f}")

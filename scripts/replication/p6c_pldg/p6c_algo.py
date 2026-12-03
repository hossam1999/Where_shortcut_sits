"""P6c (A63-P6c): PLDG's paper-version domain-prompt mixup, as a subclass of the released `Latent_EPVT` (PLDG @ 1dd9999).
Only `forward_prompt` (Eqs. 2-4) changes; everything else (prompt generator Eq. 5, adapter Eqs. 6-7, optimisers, losses) is the
released code.

  P1 (A55 (a), paper Eq. 2-3): each row's prompt comes from that row's own pseudo-domain (never loader order).
  P2 (A55 (b), paper p. 4): EVERY image x_i^k is mixed with a uniformly drawn image x_j^q of a different pseudo-domain q != k of
      the same batch (with replacement; no self-pairs); lam ~ Beta(0.2, 0.2) once per batch (the released code's draw);
      loss = lam CE(y_i) + (1 - lam) CE(y_j) (Eq. 4).
  C1 (calibration knob): prompt of the mixed row = P^k (x_i's domain; 'own') or lam P^k + (1 - lam) P^q ('mix').
"""
import numpy as np
import torch
import torch.nn.functional as F
from domainbed import algorithms
from domainbed.algorithms import Latent_EPVT, PrependPrompt


def paper_pairs(pd_labels, gen=None):
    """For every row i: a partner index j with pd[j] != pd[i] (uniform over the batch's other pseudo-domains). If the batch holds a
    single pseudo-domain, the partner is a uniformly drawn OTHER row (never itself) and `fallback` is True."""
    pd_labels = pd_labels.view(-1)
    n = len(pd_labels)
    other = pd_labels[None, :] != pd_labels[:, None]                     # (n, n)
    fallback = False
    if not bool(other.any(1).all()):
        fallback = True
        other = ~torch.eye(n, dtype=torch.bool, device=pd_labels.device)
    w = other.float()
    j = torch.multinomial(w, 1, generator=gen).view(-1)
    return j, fallback


class PaperLatentEPVT(Latent_EPVT):
    n_fallback = 0

    def forward_prompt(self, minibatches):
        x, y, pdl = minibatches[0], minibatches[1].view(-1), minibatches[3].view(-1)
        j, fb = paper_pairs(pdl)
        PaperLatentEPVT.n_fallback += int(fb)
        lam = np.random.beta(0.2, 0.2)                                    # the released code's draw
        x_mix = lam * x + (1 - lam) * x[j]
        task_prompts = self.taskprompt_decomposition()                    # (num_domains, prompt_dim, 768), Eq. 5
        if self.hparams.get("p6c_prompt", "own") == "mix":
            prompts = lam * task_prompts[pdl] + (1 - lam) * task_prompts[pdl[j]]
        else:
            prompts = task_prompts[pdl]
        with PrependPrompt(self.featurizer, prompts):
            logit = self.network(x_mix)
        loss_dp = lam * F.cross_entropy(logit, y) + (1 - lam) * F.cross_entropy(logit, y[j])
        self._p6c_last = {"j": j, "lam": lam, "prompts": prompts}           # for the unit tests
        return logit, loss_dp


algorithms.PaperLatentEPVT = PaperLatentEPVT

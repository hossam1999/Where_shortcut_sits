"""One candidate (X3) and a matched balanced-mean control on frozen T4 blocks.
Import with scripts/replication/extensions/a7_a8_pad on PYTHONPATH.
No data loading or job scheduling. See X3_AGENT.md for binding to the private runner.
"""
import numpy as np
from scipy.special import logsumexp, expit
import core


def training_prior_adjust(p, y_original):
    """T4-prior decision scores. Use original T4 scores for ranking metrics."""
    p, y = np.asarray(p, float), np.asarray(y_original)
    if y.ndim != 1 or set(y) != {0, 1} or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Invalid prior or probability')
    prior = y.mean()
    return p*(1-prior)/(p*(1-prior) + (1-p)*prior)


def check_triplets(y, orig, view):
    y, orig, view = [np.asarray(a) for a in (y, orig, view)]
    if (any(a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) for a in (y,orig,view))
        or not (y.shape == orig.shape == view.shape) or set(y) != {0,1}
        or len(y)%3 or orig.min()<0 or orig.max() != len(y)//3-1):
        raise ValueError('Bad train layout')
    pairs = core._triplets(orig, view)
    if not np.all(y[pairs] == y[pairs[:, :1]]):
        raise ValueError('Conflicting labels within triplet')
    return pairs


def loss_grad(margin, y, pairs, lam, mode):
    """Return the training loss excluding L2, and gradient w.r.t. binary margins."""
    c, i, o = pairs.T
    n = len(c)
    yi = y[c]
    weights = .5/np.bincount(yi, minlength=2)[yi]
    sign = (1.0 - 2.0*yi)[:,None]
    bad = sign*margin[pairs]
    ce = np.logaddexp(0., bad)
    if mode == 'X3':
        log_z = logsumexp(ce, axis=1, keepdims=True)
        risks = log_z[:,0] - np.log(3.)
        q = np.exp(ce - log_z)
    elif mode == 'balanced':
        risks = ce.mean(axis=1)
        q = 1./3.
    else:
        raise ValueError('Unregistered mode')
    g = np.empty(len(margin), dtype=np.float64)
    g[pairs] = weights[:,None]*q*sign*expit(bad)
    di, do = margin[c]-margin[i], margin[c]-margin[o]
    g[c] += (lam/n)*(di+do)
    g[i] -= (lam/n)*di
    g[o] -= (lam/n)*do
    return float(weights @ risks), float(lam*(di@di+do@do)/(2*n)), g


class Head(core.PairHead):
    """Subclass inherits T4's exact normalization, solver, retry and inference."""
    def __init__(self, C, lam, mode='X3'):
        if mode not in ('X3','balanced') or not (np.isfinite([C,lam]).all() and C>0 and lam>0):
            raise ValueError('A frozen positive C and lambda and a valid mode are required')
        super().__init__(C,lam)
        self.mode = mode

    def fit(self, blocks, y, orig, var, prep=None):
        check_triplets(y, orig, var)
        if not blocks or any(b.ndim!=2 or len(b)!=len(y) or not np.isfinite(b).all() for b in blocks):
            raise ValueError('Invalid blocks')
        if prep is not None:
            raise ValueError('Use direct training blocks, no external normalization')
        super().fit(blocks, y, orig, var)
        reason = core.material_failure(self)
        if reason:
            raise RuntimeError(reason)
        return self

    def objective(self, flat, x, y, w, pairs, N):
        if len(pairs) != N or len(y) != 3*N:
            raise ValueError('Expected complete triplets')
        p = flat.reshape(x.shape[1]+1,2)
        W,b = p[:-1], p[-1]
        margin = x @ (W[:,1]-W[:,0]) + (b[1]-b[0])
        ce,pen,g = loss_grad(margin,y,pairs,self.lam,self.mode)
        reg = np.sum(W*W)/(2*self.C*N)
        grad = np.r_[x.T @ g,g.sum()]
        G = np.column_stack((-grad,grad))
        G[:-1] += W/(self.C*N)
        self._last = {'ce':ce,'pen':pen,'reg':float(reg)}
        return ce+pen+reg,G.ravel()


def fit_on_t4(S, transform, t4_head, choice, mode='X3'):
    """Input transform and reference head from a parity-checked stages.fit8('T4',...)."""
    B,y,orig,view,_ = S['trip']
    if choice.get('status') != 'ok' or (choice['C'],choice['lambda']) != (t4_head.C,t4_head.lam):
        raise ValueError('T4 choice mismatch')
    reason = core.material_failure(t4_head)
    if reason:
        raise RuntimeError(reason)
    h = Head(choice['C'],choice['lambda'],mode).fit(transform(B),y,orig,view)
    if len(h.stats)!=len(t4_head.stats):
        raise ValueError('Block number mismatch')
    for a,b in zip(h.stats,t4_head.stats):
        for u,v in zip(a,b):
            np.testing.assert_allclose(u,v,rtol=0,atol=1e-10)
    return h

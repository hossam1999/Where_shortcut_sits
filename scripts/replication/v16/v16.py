"""CPU reference for an image-only probe with training-only lesion and patient groups."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit, logsumexp, softmax
from sklearn.model_selection import StratifiedGroupKFold


def identifiers(values, n):
    values = np.asarray(values, dtype=str)
    if values.shape != (n,):
        raise ValueError("One identifier per image required")
    values = np.char.strip(values)
    if np.isin(np.char.lower(values), ["", "nan", "none", "<na>", "nat", "null"]).any():
        raise ValueError("Missing group identifier")
    return values


def labels(y):
    y = np.asarray(y)
    if y.ndim != 1 or not y.size or y.dtype.kind not in "iu":
        raise ValueError("Use integer labels")
    classes = np.unique(y)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Require every class, numbered from zero")
    return y.astype(np.int64)


def patient_folds(y, patients, n_splits=5, seed=0):
    """Supply V13's exact E7 row order and cluster strings to reproduce its folds."""
    y = labels(y)
    groups = identifiers(patients, len(y))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(y), -1, dtype=int)
    for f, (_, held) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        fold[held] = f
    for f in range(n_splits):
        test = np.flatnonzero(fold == f)
        val = np.flatnonzero(fold == (f + 1) % n_splits)
        train = np.flatnonzero((fold != f) & (fold != (f + 1) % n_splits))
        splits = (train, val, test)
        if any(len(x) == 0 for x in splits) or (fold < 0).any():
            raise ValueError("Invalid split")
        if any(np.intersect1d(groups[a], groups[b]).size for a,b in combinations(splits,2)):
            raise ValueError("Patient crossed partitions")
        if len(np.unique(y[train])) != len(np.unique(y)):
            raise ValueError("Missing training class")
        yield train, val, test


class Relations:
    """Average each lesion once and each informative patient once in the extra terms."""
    def __init__(self, y, lesions, patients=None):
        y = labels(y)
        n = len(y)
        names = identifiers(lesions,n)
        people = identifiers(patients,n) if patients is not None else names
        group = defaultdict(list)
        for i, key in enumerate(zip(people, names)):
            group[key].append(i)
        owners = defaultdict(list)
        diagnosis = []
        index = np.empty(n, dtype=int)
        size = []
        for j, ((person, _), rows) in enumerate(group.items()):
            if np.unique(y[rows]).size != 1:
                raise ValueError("Conflicting diagnoses within one lesion")
            diagnosis.append(y[rows[0]])
            owners[person].append(j)
            index[rows] = j
            size.append(len(rows))
        self.index = index
        self.avg = csr_matrix((1./np.asarray(size)[index],(index,np.arange(n))),
                              shape=(len(size),n))
        self.repeated = int(np.sum(np.asarray(size)>1))
        sizes = np.asarray(size)[index]
        self.mass = np.where(sizes>1,1./sizes,0.) / max(1,self.repeated)
        pairs, weights = [], []
        self.informative = 0
        for keys in owners.values():
            eligible = [(a,b) for a,b in combinations(keys,2) if diagnosis[a]!=diagnosis[b]]
            if eligible:
                self.informative += 1
                pairs.extend(eligible)
                weights.extend([1./len(eligible)]*len(eligible))
        self.i, self.j = np.asarray(pairs,dtype=int).reshape(-1,2).T
        self.a = np.asarray(diagnosis)[self.i]
        self.b = np.asarray(diagnosis)[self.j]
        self.weights = np.asarray(weights) / max(1,self.informative)

    def penalty(self, z, consistency, ranking):
        means = self.avg @ z
        diff = z-means[self.index]
        diff -= diff.mean(axis=1,keepdims=True)
        grad = (consistency*len(z)/z.shape[1])*self.mass[:,None]*diff
        loss = .5*np.sum(diff*grad)
        if self.informative and ranking:
            i,j,a,b = self.i,self.j,self.a,self.b
            margin = (means[i,a]-means[i,b])-(means[j,a]-means[j,b])
            weight = ranking*len(z)*self.weights
            loss += weight@np.logaddexp(0.,-margin)
            dm = -weight*expit(-margin)
            dmean = np.zeros_like(means)
            for row,col,value in [(i,a,dm),(i,b,-dm),(j,a,-dm),(j,b,dm)]:
                np.add.at(dmean,(row,col),value)
            grad += self.avg.T@dmean
        return loss,grad


def objective(vector, x, y, k, C, relations, consistency, ranking):
    weights = vector.reshape(x.shape[1]+1,k)
    w = weights[:-1]
    z = x@w + weights[-1]
    rows = np.arange(len(y))
    loss = (logsumexp(z,axis=1)-z[rows,y]).sum() + .5*np.sum(w*w)/C
    grad = softmax(z,axis=1)
    grad[rows,y] -= 1
    extra, derivative = relations.penalty(z,consistency,ranking)
    grad += derivative
    return loss+extra,np.vstack([x.T@grad+w/C,grad.sum(0)]).ravel()


def _blocks(g,l):
    data = [np.asarray(b,dtype=float) for b in (g,l)]
    if any(b.ndim!=2 or min(b.shape)<1 or not np.isfinite(b).all() for b in data):
        raise ValueError("Expected finite feature matrices")
    if len(data[0])!=len(data[1]):
        raise ValueError("Block lengths differ")
    return data


def _features(data, stats, alpha):
    out = []
    for block,(mu,sd),weight in zip(data,stats,(1.,alpha)):
        if block.shape[1]!=len(mu):
            raise ValueError("Feature dimension changed")
        z = (block-mu)/sd
        out.append(weight*z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12))
    return np.hstack(out)


def fit(g, l, y, lesions, patients=None, *, C=1., alpha=1., consistency=.25, ranking=.05):
    """Pass sliced training arrays only. For HAM pass patients=None and ranking=0."""
    if not np.isfinite([C,alpha,consistency,ranking]).all() or min(C,alpha)<=0 or min(consistency,ranking)<0:
        raise ValueError("Invalid hyperparameters")
    data = _blocks(g,l)
    y = labels(y)
    if len(data[0])!=len(y):
        raise ValueError("Check row alignment")
    rel = Relations(y, lesions, patients)
    if consistency and rel.repeated==0:
        raise ValueError("No repeat lesion supports the proposed loss")
    if ranking and (patients is None or not rel.informative):
        raise ValueError("No within-patient diagnostic contrasts. Flag the protocol as infeasible")
    stats = [(b.mean(0),np.maximum(b.std(0),1.e-6)) for b in data]
    x = _features(data,stats,alpha)
    k = int(y.max())+1
    result = minimize(objective,np.zeros((x.shape[1]+1)*k),jac=True,
                      args=(x,y,k,C,rel,consistency,ranking),method="L-BFGS-B",
                      options={"ftol":1.e-10,"maxiter":2000})
    if not result.success:
        raise RuntimeError(result.message)
    return dict(weights=result.x.reshape(-1,k),stats=stats,alpha=alpha,
                repeated=rel.repeated, informative=rel.informative, pairs=len(rel.i),
                iterations=result.nit)


def predict(model,g,l):
    x = _features(_blocks(g,l),model["stats"],model["alpha"])
    w = model["weights"]
    return softmax(x@w[:-1]+w[-1],axis=1)

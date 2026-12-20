"""Two exploratory experiments sharing three arms. Uses existing X1 paired draws."""
import numpy as np

ENDPOINTS = ('pad_disc', 'bcn_disc', 'bcn_hair')
ARMS = ('C2', 'presence', 'X2')
CONTRASTS = (('X2-A', 'presence', 'C2'),
             ('X2-B', 'X2', 'presence'),
             ('X2-B', 'X2', 'C2'))
K = len(ENDPOINTS) * len(CONTRASTS)
TEST = dict(pad_disc='reversed', bcn_disc='reversed', bcn_hair='hair')


def endpoint_rows(core, endpoint, E):
    """E is x1.Ev(folds,P). P keys are (mode, position, test)."""
    test = TEST[endpoint]
    point, draws = {}, {}
    for arm in ARMS:
        keys = [(arm, side, test) for side in ('inside','outside')]
        if not all(E.has(key) for key in keys):
            continue
        values = np.asarray([E.pt(key, 'auroc') for key in keys], float)
        boot = np.asarray([E.d(key, 'auroc') for key in keys], float)
        if boot.shape != (2, 10000) or values.shape != (2,):
            raise ValueError('Expected paired X1 draws and two scalar AUROCs')
        for z in (values, boot):
            if ((z < 0) | (z > 1)).any():
                raise ValueError('Invalid AUROC')
        point[arm] = float(np.min(values))
        draws[arm] = np.min(boot, axis=0)
    result = []
    for exp, a, b in CONTRASTS:
        row = dict(experiment=exp, endpoint=endpoint, a=a, b=b, k=K,
                   status='unresolved', mark='x')
        if a in point and b in point:
            d = draws[a] - draws[b]
            iv = core.interval(d, k=K)
            row.update(a_value=point[a], b_value=point[b],
                       value=point[a]-point[b], lo_adj=iv['lo'], hi_adj=iv['hi'],
                       lo95=iv['lo95'], hi95=iv['hi95'], raw_p=iv['p'],
                       usable=iv['n_usable'], undefined=iv['n_undefined'])
            if np.isfinite(row['value']) and iv['n_usable']:
                row['status'] = 'scored'
        result.append(row)
    return result


def verdicts(rows, clean_delta):
    """clean_delta[(mode, dataset)] = paired clean AUROC point difference vs C2.
    Apply only after parity, coverage and all protocol integrity checks.
    """
    index = {}
    for row in rows:
        key = (row['endpoint'], row['a'], row['b'])
        if key in index or row['k'] != K:
            raise ValueError('Duplicate result or changed family')
        index[key] = row
    verdict = {}
    for exp, arm, refs in [('X2-A','presence',('C2',)),
                           ('X2-B','X2',('presence','C2'))]:
        cells = {(ep,b): index.get((ep,arm,b)) for ep in ENDPOINTS for b in refs}
        clean = [clean_delta.get((arm,ds), np.nan) for ds in ('pad','bcn')]
        if (not np.isfinite(clean).all() or
            any(r is None or r['status'] != 'scored' or
                not np.isfinite([r['lo_adj'],r['value']]).all()
                for r in cells.values())):
            verdict[exp] = 'unresolved'
            continue
        wins = {ep: all(cells[ep,b]['lo_adj'] > 0 for b in refs)
                for ep in ENDPOINTS}
        safe = min(clean + [cells[ep,'C2']['value'] for ep in ENDPOINTS]) >= -.010
        passed = safe and wins['bcn_hair'] and (wins['pad_disc'] or wins['bcn_disc'])
        verdict[exp] = 'criterion met' if passed else 'criterion not met'
    return verdict

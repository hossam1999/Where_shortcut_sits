"""Predeclared editorial rules on reused data. Inputs are paired X1 Ev objects."""
import numpy as np

ENDPOINTS = ('cbd_clean', 'cbd_disc', 'bcn_clean', 'bcn_disc', 'bcn_hair')
K = 4  # Two CBDebug endpoints for each of two possible candidates.


def summarize(core, E, endpoint, mode):
    """Use original complete cohorts. E has identical fold draws for all arms."""
    if endpoint not in ENDPOINTS or mode not in ('X2-C','X2-D'):
        raise ValueError('Invalid comparison')
    clean = endpoint.endswith('clean')
    test = 'clean' if clean else ('hair' if endpoint.endswith('hair') else 'reversed')
    def metric(a):
        keys = [(a, p, test) for p in (('inside',) if clean else ('inside','outside'))]
        if not all(E.has(k) for k in keys):
            raise ValueError('Missing aligned arm')
        points = np.asarray([E.pt(k, 'auroc') for k in keys], float)
        draws = np.asarray([E.d(k, 'auroc') for k in keys], float)
        if (draws.shape != (len(keys),10000) or not np.isfinite(points).all()
                or any(((x < 0) | (x > 1)).any() for x in (points,draws))):
            raise ValueError('Invalid paired AUROCs')
        return float(np.min(points)), np.min(draws, axis=0)
    point, draw = metric(mode)
    refs = ['presence', 'T2', 'T4'] + (['X2-C'] if mode == 'X2-D' else [])
    out = []
    for ref in refs:
        r, dr = metric(ref)
        primary = endpoint.startswith('cbd') and ref == 'presence'
        iv = core.interval(draw - dr, k=K if primary else 1)
        out.append(dict(mode=mode, endpoint=endpoint, ref=ref, candidate=point,
                        reference=r, delta=point-r, primary=primary, **iv))
    return out


def verdict(rows, mode):
    """Call only on complete, validated, unrounded rows after all integrity gates."""
    if mode not in ('X2-C','X2-D'):
        raise ValueError('Invalid arm')
    cells = {}
    for r in rows:
        if r['mode'] != mode:
            continue
        key = (r['endpoint'],r['ref'])
        if key in cells:
            raise ValueError('Duplicate comparison')
        cells[key] = r
    refs = ['presence','T2','T4'] + (['X2-C'] if mode == 'X2-D' else [])
    for ep in ENDPOINTS:
        for ref in refs:
            r = cells.get((ep,ref))
            primary = ep.startswith('cbd') and ref == 'presence'
            if (r is None or r['k'] != (K if primary else 1) or r['n_usable'] < 9900
                    or not np.isfinite([r['delta'],r['lo'],r['hi']]).all()):
                return 'unresolved'
    # Predeclared point targets. These are NOT statistical equivalence tests.
    if any(cells[e,'T2']['delta'] < -.020 for e in ENDPOINTS[:2]):
        return 'failed'
    if any(cells[e,'presence']['delta'] < -.010 for e in ENDPOINTS[2:]):
        return 'failed'
    if any(cells[e,'presence']['lo'] <= 0 for e in ENDPOINTS[:2]):
        return 'inconclusive'
    return 'criterion met'

"""Use with x1.Ev on identical IDs and shared grouped draws in each dataset."""
import numpy as np
import core

REFS = ('T4','T4-prior','balanced')
PRIMARY = ('bcn_disc','cbd_disc')
ALL = PRIMARY + ('pad_disc','bcn_hair','pad_clean','bcn_clean','cbd_clean')
K = len(PRIMARY)*len(REFS)


def paired(E, endpoint):
    if endpoint not in ALL:
        raise ValueError('Unknown endpoint')
    test = {'disc':'reversed','hair':'hair','clean':'clean'}[endpoint.split('_')[1]]
    pos = ['inside'] if test=='clean' else ['inside','outside']
    rows = []
    for metric in ('bacc','auroc','sensitivity','specificity'):
        values = {}
        for arm in ('X3',)+REFS:
            score_arm = 'T4' if arm=='T4-prior' and metric=='auroc' else arm
            keys = [(score_arm,v,test) for v in pos]
            if not all(E.has(key) for key in keys):
                raise ValueError('Missing predictions')
            p = np.asarray([E.pt(key,metric) for key in keys],float)
            d = np.asarray([E.d(key,metric) for key in keys],float)
            if d.shape!=(len(pos),10000) or not np.isfinite(p).all() or any(
                ((v<0)|(v>1)).any() for v in (p,d)):
                raise ValueError('Invalid metric or draw count')
            values[arm] = float(p.min()),d.min(axis=0)
        a,da = values['X3']
        for ref in REFS:
            b,db = values[ref]
            primary = metric=='bacc' and endpoint in PRIMARY
            iv = core.interval(da-db,k=K if primary else 1)
            rows.append(dict(endpoint=endpoint,metric=metric,ref=ref,primary=primary,
                             candidate=a,reference=b,delta=a-b,**iv))
    return rows


def decide(rows):
    """Editorial gate. Call only after validation of row identities, parity and provenance."""
    cells = {}
    for r in rows:
        key = (r['endpoint'],r['metric'],r['ref'])
        if key in cells:
            raise ValueError('Duplicate comparison')
        cells[key] = r
    for ep in ALL:
        for metric in ('bacc','auroc','sensitivity','specificity'):
            for ref in REFS:
                r = cells.get((ep,metric,ref))
                k = K if ep in PRIMARY and metric=='bacc' else 1
                if (r is None or r['k']!=k or r['n_usable']<9900 or
                    not np.isfinite([r['delta'],r['lo'],r['hi']]).all()):
                    return 'unresolved'
    if any(cells[ep,'auroc','T4']['delta'] < -.010 or
           cells[ep,'bacc','T4']['delta'] < -.010 for ep in ALL):
        return 'safeguard failed'
    if not all(cells[ep,'bacc','T4']['delta'] >= .010 and
               cells[ep,'bacc','T4']['lo'] > 0 for ep in PRIMARY):
        return 'insufficient improvement over T4'
    if not any(all(cells[ep,'bacc',ref]['lo'] > 0 for ref in REFS[1:]) for ep in PRIMARY):
        return 'incremental effect not established'
    if any(cells[ep,'bacc',ref]['delta'] < -.010 for ep in PRIMARY for ref in REFS[1:]):
        return 'control safeguard failed'
    return 'criterion met'

"""No I/O. Inputs are already aligned, full-precision summaries.
All metrics ordered weighted F1, balanced accuracy, weighted OvR AUROC, weighted AP.
The caller is responsible for split alignment, private locks and provenance.
"""
import numpy as np
FALLBACK='T4-9'
CANDIDATE='T4-LP'

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def scores(a,n):
    x=np.array(a,float)
    check(x.shape==(n,4) and np.isfinite(x).all() and np.all((x>=0)&(x<=1)), 'bad score array')
    return x

def screen(candidate,base,plain,presence):
    """Five matched validation folds only. No threshold selection."""
    a,b,c,d=[scores(x,5) for x in (candidate,base,plain,presence)]
    gap=a-b
    tests={
        'mean_f1_gain_0.005':gap[:,0].mean()>=.005,
        'three_folds_positive':(gap[:,0]>0).sum()>=3,
        'balanced_accuracy_loss_at_most_0.005':gap[:,1].mean()>=-.005,
        'ranking_losses_at_most_0.002':np.all(gap[:,2:].mean(0)>=-.002),
        'ahead_of_plain':np.mean(a[:,0]-c[:,0])>0,
        'ahead_of_presence':np.mean(a[:,0]-d[:,0])>0}
    return {k:bool(v) for k,v in tests.items()}

def decide(disjoint,released,draws,checks):
    """Use only after a passed screen and a separately authorized single evaluation.
    draws: already matched crossed bootstrap deltas, candidate minus [PanDerm,T4-9].
    checks: pre-specified quality requirements. Missing or invalid evidence means hold.
    """
    required={'provenance','complete','passed_screen','duplicate_sensitivity','recall_safety'}
    check(set(checks)==required and all(type(v)==bool for v in checks.values()),'missing signoff')
    check(checks['provenance'] and checks['complete'] and checks['passed_screen'],'hold for integrity')
    keys=('candidate','t4','pan','v7l','plain','presence')
    a,b,c,d,e,f=(scores(disjoint[k],5) for k in keys)
    ar,br,cr,dr=(scores(released[k],1)[0] for k in keys[:4])
    bb=scores(disjoint['t4b'],5).mean(0)
    rb=scores(released['t4b'],1)[0]
    z=np.asarray(draws,float)
    check(z.shape==(10000,2),'paired 10000 by 2 required')
    z=z[np.isfinite(z).all(1)]
    check(len(z)>=9900 and (abs(z)<=1).all(),'hold for invalid draws')
    ci=np.quantile(z,[.0125,.9875],axis=0).T
    x,y,p,v,pl,pr=[h.mean(0) for h in (a,b,c,d,e,f)]
    tests={
        'two_adjusted_lower_bounds_positive':(ci[:,0]>0).all(),
        'disjoint_f1_gap_vs_pan_at_least_0.025':x[0]-p[0]>=.025,
        'disjoint_f1_above_v7l':x[0]>v[0],
        'disjoint_bacc_not_below_t4':x[1]>=y[1],
        'disjoint_other_metrics_above_pan':np.all(x[1:]>p[1:]),
        'disjoint_ranking_losses_at_most_0.002':np.all(x[2:]>=y[2:]-.002),
        'disjoint_preserves_v7l_order_where_previously_ahead':np.all(x[y>v]>v[y>v]),
        'disjoint_preserves_t4b_order_where_previously_ahead':np.all(x[y>bb]>bb[y>bb]),
        'released_preserves_t4b_order_where_previously_ahead':np.all(ar[br>rb]>rb[br>rb]),
        'beats_both_controls_on_disjoint_f1':x[0]>max(pl[0],pr[0]),
        'released_all_above_pan':np.all(ar>cr),
        'released_preserves_v7l_order_where_previously_ahead':np.all(ar[br>dr]>dr[br>dr]),
        'released_f1_loss_at_most_0.005':ar[0]>=br[0]-.005,
        'duplicate_sensitivity':checks['duplicate_sensitivity'],
        'recall_safety':checks['recall_safety']}
    return dict(selected=CANDIDATE if all(tests.values()) else FALLBACK,
                paired_97_5=ci.tolist(),valid=len(z),criteria={k:bool(t) for k,t in tests.items()})

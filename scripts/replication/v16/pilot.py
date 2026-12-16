"""Check feasibility on the original PAD training partition. No E7 test predictions."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from v16 import fit, predict, identifiers, Relations


def align_pad(images,clusters,metadata):
    ids=identifiers(images,len(images))
    if len(np.unique(ids))!=len(ids):
        raise ValueError("Duplicate feature rows")
    index=metadata.set_index("img_id",verify_integrity=True)
    lookup=index.loc[ids]
    pats=identifiers(lookup.patient_id,len(ids))
    lesions=identifiers(lookup.lesion_id,len(ids))
    if not np.array_equal(np.char.replace(pats,"PAT_",""),np.asarray(clusters,dtype=str)):
        raise ValueError("PAD group convention differs from v13")
    return pats,lesions


def run(g,l,y,patient,lesion):
    report=[]
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=16)
    splits=list(splitter.split(g,y,patient))
    for i,(tr,va) in enumerate(splits):
        if np.intersect1d(patient[tr],patient[va]).size:
            raise ValueError("Patient leakage")
        if len(np.unique(y[tr]))!=len(np.unique(y)):
            raise ValueError("Missing training class")
        rel=Relations(y[tr],lesion[tr],patient[tr])
        if not rel.repeated or not rel.informative:
            raise ValueError("Insufficient repeat photos or cross-diagnosis patients")
        report.append(dict(fold=i,n_train=len(tr),n_held=len(va),repeated=rel.repeated,
                           informative=rel.informative,pairs=len(rel.i)))
    print(json.dumps(report),flush=True)
    oof={}
    for name,cons,rank in [('GL',0.,0.),('V16',.25,.05)]:
        p=np.full((len(y),len(np.unique(y))),np.nan)
        for i,(tr,va) in enumerate(splits):
            m=fit(g[tr],l[tr],y[tr],lesion[tr],patient[tr],C=1.,alpha=1.,
                  consistency=cons,ranking=rank)
            p[va]=predict(m,g[va],l[va])
            report[i][name]=float(accuracy_score(y[va],p[va].argmax(1)))
        if not np.isfinite(p).all():
            raise ValueError("Missing out-of-fold rows")
        oof[name]=p
    summary={}
    for name,p in oof.items():
        pred=p.argmax(1)
        summary[name]=dict(correct=int((pred==y).sum()),n=len(y),accuracy=float(accuracy_score(y,pred)),
                           macro_f1=float(f1_score(y,pred,average="macro",zero_division=0)),
                           log_loss=float(log_loss(y,p)))
    base=oof["GL"].argmax(1)==y
    new=oof["V16"].argmax(1)==y
    return dict(folds=report,summary=summary,fixes=int((new&~base).sum()),
                breaks=int((base&~new).sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--metadata",type=Path,default=Path("/workspace/data/p27_padufes/metadata.csv"))
    args=parser.parse_args()
    sys.path.insert(0,str(args.repo.resolve()/"scripts/replication/v13"))
    import v13
    d=v13.e7_meta("PAD")
    if not d.image.is_unique or len(d)!=2298:
        raise ValueError("Unexpected E7 PAD manifest")
    names=list(d.image)
    meta=pd.read_csv(args.metadata,dtype=str)
    people,lesions=align_pad(names,d.cluster.to_numpy(),meta)
    tr=np.flatnonzero(d.split.to_numpy()=="train")
    if len(tr)!=1493:
        raise ValueError("Unexpected E7 training size")
    keys=d.image.iloc[tr].tolist()
    g=v13.gr("pad",keys)["G"]
    l=v13.V11.L("pad_e7",keys)
    if g.shape!=(1493,1024) or l.shape!=(1493,7168):
        raise ValueError("Unexpected cached block shape")
    with threadpool_limits(limits=2):
        result=run(g,l,d.label.to_numpy()[tr],people[tr],lesions[tr])
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

"""Gated offline entry points for the private training workspace, run from the repository root.
Review T4_BENCHMARK_AGENT.md before use. No GPU, network, repo writes or billing API calls.
"""
import argparse, sys, os, json, time, signal, hashlib, shutil, math
from pathlib import Path

HERE=Path(__file__).resolve().parent
PRIV=Path('/workspace/data')
OUT=PRIV/'extensions/t4_bench_v1'
ROOT=Path.cwd().resolve()
A8=ROOT/'scripts/replication/extensions/a7_a8_pad'
SOURCE=['agent_run.py','bench.py','adapters.py','test_bench.py','T4_BENCHMARK_AGENT.md']

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def snapshot():
    paths=[HERE/p for p in SOURCE]+[A8/p for p in ['core.py','run.py','stages.py','data.py']]
    paths.extend([ROOT/'scripts/replication/v7l_p1/common.py',ROOT/'scripts/replication/final/vf.py',
                  ROOT/'results/extensions/a7_a8_pad/choices_a8_p3.json'])
    return hashlib.sha256(json.dumps([(p.name,digest(p)) for p in paths]).encode()).hexdigest()

def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.partial')
    with open(tmp,'xb') as f:
        if path.suffix=='.json': f.write(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2).encode())
        else:
            import numpy as np
            if any(np.asarray(v).dtype.hasobject for v in obj.values()): raise TypeError('object arrays forbidden')
            np.savez(f,**obj)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,path)
    tmp.unlink()

def marker(name,frozen):
    p=OUT/(name+'.started.json')
    with open(p,'x') as f: json.dump(dict(time=time.time(),freeze=frozen),f)

def aggregate(stage):
    import adapters as a, numpy as np
    if stage=='cbd':
        folds=[]
        for k in range(1,6):
            with np.load(OUT/f'cbd{k}.npz',allow_pickle=False) as z:
                folds.append(tuple(z[i] for i in ('ids','y','p','base')))
        return a.cbd_summary(folds)
    with np.load(OUT/'bcn.npz',allow_pickle=False) as z:
        return a.bcn_summary(tuple(z[i] for i in ('ids','y','groups','p','base')))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['audit','cbd','bcn_dev','bcn_score','cbd_rebuild','bcn_rebuild'])
    parser.add_argument('--go',action='store_true')
    parser.add_argument('--freeze')
    parser.add_argument('--state')
    parser.add_argument('--registration')
    parser.add_argument('--spent',type=float)
    parser.add_argument('--commitments',type=float)
    parser.add_argument('--rate',type=float)
    parser.add_argument('--hours',type=float,help='conservative total remaining forecast including closeout')
    parser.add_argument('--end-utc',type=int,help='fixed approved stop time, Unix seconds')
    args=parser.parse_args()
    if not (A8/'stages.py').exists(): raise SystemExit('run from project root with A8 present')
    fp=snapshot()
    if args.stage=='audit':
        print('code/config fingerprint:',fp)
        for f in ['bcn','bcnloc_inside','bcnloc_outside','cbd224','cbdloc_inside','cbdloc_outside']:
            p=PRIV/'final/pd'/(f+'.npz')
            print(f, p.stat().st_size if p.is_file() else 'missing')
        print('new output namespace exists:',OUT.exists())
        return
    if not (args.go and args.freeze==fp and args.registration and args.end_utc and
            all(x is not None and math.isfinite(x) and x>=0 for x in [args.spent,args.commitments,args.rate,args.hours])
            and args.rate>0 and args.hours>0):
        raise SystemExit('blocked: authorization, budget inputs, matching code fingerprint and dated registration required')
    if args.stage=='bcn_score' and (not args.state or args.state!=digest(OUT/'bcn_state.npz')):
        raise SystemExit('frozen state digest required')
    start=time.time()
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
        os.environ.setdefault(key,'3')
    sys.path.insert(0,str(A8))
    import run as R
    import core, data, stages, numpy as np
    import adapters as a
    from bench import require
    for m in (R,core,data,stages): require(Path(m.__file__).resolve().parent==A8,'unexpected import')
    require(R.LANE=='cpu' and R.ROOT==ROOT,'must use A8 CPU context')
    budget_rate=max(float(R.RATE),args.rate)
    remaining=args.hours
    limit=min(args.end_utc,start+remaining*3600)
    def guard():
        t=time.time()
        rem=max(0.,remaining-(t-start)/3600)
        forecast=budget_rate*rem
        cost=max(R.spend(),args.spent+budget_rate*(t-start)/3600)
        if t>=limit or cost+args.commitments+forecast+max(1.,.15*forecast)>25:
            raise SystemExit('time/cost blocked')
    guard()
    require(start+remaining*3600<=args.end_utc,'forecast crosses authorized deadline')
    def expired(*a): raise SystemExit('private stage time limit reached')
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,max(.01,limit-time.time()))
    R.gate('t4_bench_'+args.stage,remaining)
    with R.Lock():
        guard()
        require(shutil.disk_usage(PRIV).free>2*(1024**3),'disk capacity')
        OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
        tag=dict(code=fp,registration=args.registration)
        if (OUT/'registration.json').exists():
            require(json.loads((OUT/'registration.json').read_text())==tag,'registration changed')
        else: save(OUT/'registration.json',tag)
        if args.stage.endswith('_rebuild'):
            section=args.stage.split('_')[0]
            calculated=aggregate(section)
            old=OUT/(section+'_table.json')
            if old.exists():
                require(json.loads(old.read_text())==calculated,'aggregate mismatch')
                print('Exact matched aggregate:',section)
            else: save(old,calculated)
            return
        data.cpu_leace()
        core.assert_cpu()
        if args.stage=='cbd':
            items=a.cbd_manifest(ROOT,stages,PRIV)
            marker('cbd',tag)
            for item in items:
                guard()
                fold=a.cbd_fold(item,ROOT,stages,core,R.PRIV)
                save(OUT/f'cbd{item[0]}.npz',dict(zip(['ids','y','p','base'],fold)))
                print('Completed split',item[0],flush=True)
            guard()
            save(OUT/'cbd_table.json',aggregate('cbd'))
        else:
            import common
            require(Path(common.__file__).resolve()==ROOT/'scripts/replication/v7l_p1/common.py','wrong common')
            m=a.bcn_manifest(common)
            if args.stage=='bcn_dev':
                marker('bcn_dev',tag)
                def save_trial(t,mat):
                    f='trial_{}_{}'.format(t['lambda'],t['C'])
                    save(OUT/(f+'.json'),t)
                    if mat is not None: save(OUT/(f+'.npz'),dict(mat=mat))
                choice,trials,state=a.develop_bcn(m,common,stages,core,guard,save_trial)
                save(OUT/'bcn_state.npz',state)
                choice_fp=digest(OUT/'bcn_state.npz')
                save(OUT/'choices.json',dict(choice=choice,trials=trials,sha256=choice_fp))
                print('Freeze chosen validation state before any score:',choice_fp)
            else:
                cfg=json.loads((OUT/'choices.json').read_text())
                require(cfg['sha256']==args.state,'selected state mismatch')
                with np.load(OUT/'bcn_state.npz',allow_pickle=False) as z:
                    require(float(z['C'])==cfg['choice']['C'] and float(z['lam'])==cfg['choice']['lambda'],'settings')
                    marker('bcn_score',dict(**tag,state=args.state))
                    scores=a.bcn_score(m,ROOT,stages,core,z)
                save(OUT/'bcn.npz',dict(zip(['ids','y','groups','p','base'],scores)))
                guard()
                save(OUT/'bcn_table.json',aggregate('bcn'))
        print('Stage complete:',args.stage)

if __name__=='__main__': main()

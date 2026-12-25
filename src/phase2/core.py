"""Calibration uses only Phase 1 train and validation rows."""
import json
import itertools
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import IsolationForest
from ..dataset import ROOT, CFG, DP, DATA, digest
from ..detect import physical, features, METHODS

OUT = ROOT/'results/phase2'
NEW = ROOT/'data/phase2'
TYPES = ['normal','numeric','temporal','cross']
CASES = ['old_epoch40_sampled','midgap5_epoch40_sampled']


def verify():
    for name in ['phase1_before','sources']:
        for row in pd.read_csv(OUT/f'{name}.csv').itertuples():
            p = Path(row.Path)
            if name=='sources':
                p = NEW/p.name
            elif not p.is_relative_to(ROOT) or p.relative_to(ROOT).parts[0].startswith('.'):
                continue
            if digest(p).upper()!=row.Hash:
                raise RuntimeError(p)


def train_val():
    meta = pd.read_csv(DATA/'samples.csv')
    take = meta[(meta.split=='train') & (meta.label==0)].index.tolist()+meta[meta.split=='val'].index.tolist()
    with np.load(DATA/'signals.npz') as d:
        return meta.iloc[take].reset_index(drop=True),d['q'][take],d['force'][take]


class Detector:
    def __init__(self,q,f):
        self.raw,_,self.limits = features(q,f,np.arange(len(q)))
        self.center = self.raw.mean(0)
        self.scale = np.maximum(self.raw.std(0),[1e-4,1/179,.01,.01])
        self.mu = q.mean((0,1))
        self.sd = q.std((0,1)).clip(.01)
        self.tree = cKDTree(((q-self.mu)/self.sd).reshape(-1,29))
        self.y = np.log1p(f).reshape(-1,5)
        self.forest = IsolationForest(n_estimators=CFG['trees'],random_state=CFG['seed'],n_jobs=1).fit(self.raw)

    def extract(self,q,f):
        load = (physical(q[None],f[None])/self.limits).max()
        dq = np.diff(q,axis=0)
        idx = self.tree.query((q-self.mu)/self.sd,k=CFG['neighbors'])[1]
        err = np.abs(self.y[idx].mean(1)-np.log1p(f)).mean()
        return np.array([np.abs(np.diff(dq,axis=0)).max(),(np.abs(dq).max(1)<1e-8).mean(),load,err])

    def vector(self,method,raw):
        if method=='forest':
            return -self.forest.score_samples(raw[None])
        risk = np.log1p(((raw-self.center)/self.scale).clip(0))
        return np.array([max(risk[:2]),*risk[2:]])

    def score(self,method,q,f,w):
        if method=='fixed':
            return float((physical(q[None],f[None])/self.limits).max())
        return float(self.vector(method,self.extract(q,f))@w)


def metrics(y,p):
    y,p = np.asarray(y,bool),np.asarray(p,bool)
    tn,fp,fn,tp = map(int,np.bincount(2*y+p,minlength=4))
    r = tp/(tp+fn)
    fpr = fp/(tn+fp)
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tp+tn)/len(y),precision=tp/max(tp+fp,1),
                recall=r,f1=2*tp/max(2*tp+fp+fn,1),balanced_accuracy=(r+1-fpr)/2,fpr=fpr)


def freeze():
    verify()
    meta,q,f = train_val()
    model = Detector(q[:8],f[:8])
    raw = np.stack([model.extract(a,b) for a,b in zip(q[8:],f[8:])])
    cols = ['second_diff','held','load','residual']
    diag = pd.concat([meta,pd.DataFrame(np.vstack([model.raw,raw]),columns=cols)],axis=1)
    diag['forest_score'] = -model.forest.score_samples(diag[cols].values)
    diag.to_csv(OUT/'diagnostic.csv',index=False)
    params,grid,rows = {},[],[]
    for method in METHODS:
        x = raw[:,2:3] if method=='fixed' else np.stack([model.vector(method,r) for r in raw])
        weights = [np.ones(1)] if method!='fusion' else [np.array(w)/5 for w in itertools.product(range(1,4),repeat=3) if sum(w)==5]
        candidates = []
        for w in weights:
            s = np.array([v@w for v in x])
            for t in np.unique(np.r_[s,np.nextafter(s.max(),np.inf)]):
                m = metrics(meta.label.values[8:],s>=t)
                grid.append(dict(method=method,weights=str(w.tolist()),threshold=t,**m))
                if m['fpr']<=.25:
                    candidates.append(((m['balanced_accuracy'],-m['fpr'],m['recall']),w,t,s))
        _,w,t,s = max(candidates,key=lambda a:a[0])
        # One distinct validation score immediately below the alarm enters review.
        low = max(s[s<t],default=t)
        params[method] = dict(weights=w.tolist(),threshold=t,review=low)
        for j,v in enumerate(s):
            rows.append(dict(method=method,sample=int(meta['sample'][8+j]),label=int(meta.label[8+j]),score=v,prediction=int(v>=t)))
    pd.DataFrame(grid).to_csv(OUT/'thresholds.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    record = dict(utc=datetime.now(timezone.utc).isoformat(),params=params,config=CFG,cases=CASES,
                  envs=list(range(1,8)),injection_seed=20261225,limits=model.limits.tolist(),
                  hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'src/detect.py',ROOT/'src/phase2/gateway.py',OUT/'sources.csv',DATA/'signals.npz',DATA/'samples.csv']})
    dest = OUT/'frozen.json'
    if dest.exists():
        old = json.loads(dest.read_text())
        assert {**record,'utc':old['utc']}==old
    else:
        dest.write_text(json.dumps(record,indent=2))
    print(params)


def external(record):
    definition = json.loads((NEW/'definition.json').read_text())
    scene = json.loads((ROOT/'data/raw/scene_definition.json').read_text())
    assert definition['joint_names']==scene['joint_names_lab']
    assert definition['contact_labels']==scene['contact_filter_labels']
    assert definition['seed']==20267121
    runs = {r['label']:r for r in json.loads((NEW/'results.json').read_text())}
    rng = np.random.default_rng(record['injection_seed'])
    with np.load(NEW/'details.npz') as d:
        q,f,active = d['q'],d['force'],d['active']
    rows,signals = [],[]
    for case in record['cases']:
        r = runs[case]
        sl = slice(r['begin'],r['end'])
        for env in record['envs']:
            a = q[sl,env].astype(float)
            b = np.linalg.norm(f[sl,env][:,DP].astype(float),axis=-1)
            assert len(a)==180 and active[sl,env].all() and np.isfinite(a).all() and np.isfinite(b).all()
            t = int(rng.integers(40,140))
            spike,hold = a.copy(),a.copy()
            spike[t,-1] += CFG['spike_rad']
            end = t+CFG['freeze_frames']
            hold[t:end] = a[t-1]
            roll = np.roll(b,CFG['force_shift'],axis=0)
            for k,(x,y,lo,hi) in enumerate([(a,b,-1,-1),(spike,b,t,t+1),(hold,b,t,end),(a,roll,0,180)]):
                assert not k or not (np.array_equal(a,x) and np.array_equal(b,y))
                rows.append(dict(sample=len(rows),sequence=f'{case}_{env}',case=case,env=env,begin=r['begin'],
                                 source='phase71/details.npz',seed=definition['seed'],category=TYPES[k],label=int(k>0),start=lo,stop=hi))
                signals.append((x,y))
    q,f = map(np.stack,zip(*signals))
    with np.load(DATA/'signals.npz') as d:
        keys = {a.tobytes() for a in d['q'][::4]}
    new = {a.tobytes() for a in q[::4]}
    assert len(new)==14 and not keys.intersection(new)
    return pd.DataFrame(rows),q,f


if __name__=='__main__':
    freeze()

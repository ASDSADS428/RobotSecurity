from time import perf_counter_ns
from .core import (OUT,NEW,CFG,METHODS,TYPES,Detector,digest,ROOT,train_val,verify,external,
                   datetime,timezone,json,np,pd,metrics)
from .gateway import route,dispatch


def summarize():
    data = pd.read_csv(OUT/'predictions.csv')
    summary,classes,pairs,defense = [],[],[],[]
    for method,g in data.groupby('method',sort=False):
        summary.append(dict(method=method,**metrics(g.label,g.prediction),mean_ms=g.ms.mean(),median_ms=g.ms.median()))
        normal = g[g.label==0].set_index('sequence')
        for cat in TYPES[1:]:
            h = g[g.category==cat]
            classes.append(dict(method=method,category=cat,hits=h.prediction.sum(),n=len(h),rate=h.prediction.mean()))
            for a in h.itertuples():
                b = normal.loc[a.sequence]
                pairs.append(dict(method=method,category=cat,sequence=a.sequence,normal=int(b.prediction),
                                  abnormal=a.prediction,delta=a.score-b.score,change=f'{int(b.prediction)}->{a.prediction}'))
        for label,h in g.groupby('label'):
            defense.append(dict(method=method,label=label,n=len(h),**{k:int((h.action==k).sum()) for k in ['pass','review','quarantine']},
                                pass_rate=(h.action=='pass').mean(),block_rate=(h.action=='quarantine').mean(),review_rate=(h.action=='review').mean()))
    for name,rows in [('metrics',summary),('types',classes),('pairs',pairs),('defense',defense)]:
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT/f'{name}.csv',index=False)
        if name!='pairs':
            print(frame.round(5).to_string(index=False))
        else:
            print(frame.groupby(['method','category']).change.value_counts().unstack(fill_value=0))


def run():
    verify()
    frozen = OUT/'frozen.json'
    record = json.loads(frozen.read_text())
    assert CFG==record['config']
    for p,h in record['hashes'].items():
        assert digest(ROOT/p)==h
    _,train,forces = train_val()
    model = Detector(train[:8],forces[:8])
    assert model.limits.tolist()==record['limits']
    meta,q,f = external(record)
    meta.to_csv(NEW/'samples.csv',index=False)
    np.savez_compressed(NEW/'signals.npz',q=q,force=f,time_s=np.arange(1,181)/60)
    predictions = []
    for method in METHODS:
        rule = record['params'][method]
        w = np.array(rule['weights'])
        for _ in range(3):
            model.score(method,train[0],forces[0],w)
        rows = []
        for i,(a,b) in enumerate(zip(q,f)):
            times = []
            for _ in range(5):
                start = perf_counter_ns()
                score = model.score(method,a,b,w)
                pred = int(score>=rule['threshold'])
                times.append((perf_counter_ns()-start)/1e6)
            decision,action = route(score,rule)
            rows.append(dict(method=method,sample=i,utc=datetime.now(timezone.utc).isoformat(),score=score,
                             threshold=rule['threshold'],review_limit=rule['review'],prediction=pred,
                             decision=decision,action=action,ms=np.mean(times),**{f'ms{k}':v for k,v in enumerate(times)}))
        log = pd.DataFrame(rows)
        dispatch(log,q,f,OUT/method)
        predictions.append(meta.merge(log,on='sample',validate='one_to_one'))
    pd.concat(predictions).to_csv(OUT/'predictions.csv',index=False)
    summarize()
    verify()


if __name__=='__main__':
    run()


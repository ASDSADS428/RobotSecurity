import json
import numpy as np
import pandas as pd
from sklearn import metrics
from src.phase2.core import OUT, NEW, verify, METHODS, train_val, Detector, external
from src.phase2.gateway import route


def test_integrity_and_groups():
    verify()
    record = json.loads((OUT/'frozen.json').read_text())
    m,q,f = external(record)
    assert len(m)==56 and m.sequence.nunique()==14
    assert m.groupby('sequence').category.nunique().eq(4).all()
    with np.load(NEW/'signals.npz') as d:
        np.testing.assert_array_equal(q,d['q'])
        np.testing.assert_array_equal(f,d['force'])


def test_calibration():
    grid = pd.read_csv(OUT/'thresholds.csv')
    val = pd.read_csv(OUT/'validation.csv')
    for method in METHODS:
        a = val[val.method==method]
        assert metrics.confusion_matrix(a.label,a.prediction)[0,1]<=2
        best = grid[(grid.method==method)&(grid.fpr<=.25)].balanced_accuracy.max()
        assert np.isclose(metrics.balanced_accuracy_score(a.label,a.prediction),best)


def test_predictions_and_metrics():
    _,q,f = train_val()
    model = Detector(q[:8],f[:8])
    pred = pd.read_csv(OUT/'predictions.csv')
    params = json.loads((OUT/'frozen.json').read_text())['params']
    m = pd.read_csv(OUT/'metrics.csv').set_index('method')
    with np.load(NEW/'signals.npz') as d:
        x,y = d['q'],d['force']
    for method in METHODS:
        a = pred[pred.method==method]
        assert len(a)==56 and (a.ms>0).all()
        rule = params[method]
        scores = [model.score(method,b,c,np.array(rule['weights'])) for b,c in zip(x,y)]
        np.testing.assert_allclose(scores,a.score)
        np.testing.assert_array_equal(np.array(scores)>=rule['threshold'],a.prediction)
        for name in ['accuracy','precision','recall','f1','balanced_accuracy']:
            assert np.isclose(getattr(metrics,name+'_score')(a.label,a.prediction),m.loc[method,name])
        assert np.isclose(a[a.label==0].prediction.mean(),m.loc[method,'fpr'])
        assert np.isclose(a[[f'ms{i}' for i in range(5)]].values.mean(),m.loc[method,'mean_ms'])


def test_gateway():
    rule = dict(threshold=2,review=1)
    assert [route(x,rule)[1] for x in [0,1,2,np.nan]]==['pass','review','quarantine','review']
    for method in METHODS:
        p = OUT/method
        log = pd.read_csv(p/'security.csv')
        ids = []
        for action in ['pass','review','quarantine']:
            with np.load(p/f'{action}.npz') as d:
                np.testing.assert_array_equal(d['sample'],log.loc[log.action==action,'sample'])
                ids.extend(d['sample'])
        assert sorted(ids)==list(range(56))
        assert len(pd.read_csv(p/'alerts.csv'))==log.action.eq('quarantine').sum()


def test_figures():
    from PIL import Image
    imgs = list((OUT/'figures').glob('*.png'))
    assert len(imgs)==5
    for p in imgs:
        with Image.open(p) as im:
            assert im.width>1500
            im.verify()

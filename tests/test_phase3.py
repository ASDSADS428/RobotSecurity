import numpy as np
import pandas as pd
from src.phase3.service import Console, OUT, events


def test_frozen_scores_and_routes(tmp_path):
    c = Console()
    baseline = pd.read_csv(OUT/'predictions.csv')
    assert len(baseline)==168
    for r in baseline.itertuples():
        e = c.detect(r.sample,r.method,tmp_path)
        np.testing.assert_allclose([e['score'],e['threshold'],e['review']],
                                   [r.score,r.threshold,r.review_limit],rtol=0,atol=1e-12)
        assert (e['action'],e['decision'])==(r.action,r.decision)
        with np.load(tmp_path/e['action']/(e['id']+'.npz')) as d:
            np.testing.assert_array_equal(d['q'],c.q[r.sample])
            np.testing.assert_array_equal(d['force'],c.f[r.sample])
    logs = events(tmp_path)
    assert len(logs)==len({e['id'] for e in logs})==168
    assert {e['action'] for e in logs}=={'pass','review','quarantine'}
    assert all('label' not in e and e['utc'].endswith('+00:00') for e in logs)


def test_sensors():
    c = Console()
    assert len(c.joints)==29
    np.testing.assert_allclose(c.t,np.arange(1,181)/60)
    assert np.isfinite(c.q).all() and np.isfinite(c.f).all() and (c.f>=0).all()

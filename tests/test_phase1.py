import numpy as np
import pandas as pd
import pytest
from src.dataset import CFG, RAW, DATA, digest, prepare, DP
from src.detect import run, METHODS, OUT


def test_source_and_alignment():
    for row in pd.read_csv(RAW/"manifest.csv").itertuples():
        assert digest(RAW/row.file) == row.sha256
    meta = pd.read_csv(DATA/"samples.csv")
    with np.load(DATA/"signals.npz") as d:
        for row in meta.query("label==0").itertuples():
            with np.load(RAW/row.file) as raw:
                np.testing.assert_array_equal(d["q"][row.sample],raw["joints"][:,row.env])
                f = np.linalg.norm(raw["forces"][:,row.env][:,DP].astype(float),axis=-1)
                np.testing.assert_allclose(d["force"][row.sample],f)
        np.testing.assert_allclose(np.diff(d["time_s"]),1/60)


def test_split_and_labels():
    m = pd.read_csv(DATA/"samples.csv")
    assert len(m)==96 and m.sequence.nunique()==24
    assert m.groupby("file").split.nunique().max()==1
    assert m.groupby("sequence").split.nunique().max()==1
    assert (m.groupby(["sequence","category"]).size()==1).all()
    assert (m.label==(m.category!="normal")).all()
    with np.load(DATA/"signals.npz") as d:
        q,f = d["q"],d["force"]
        assert len({x.tobytes() for x in q[::4]})==24
        for i in range(0,96,4):
            assert np.count_nonzero(q[i]!=q[i+1])==1
            assert not np.array_equal(q[i],q[i+2])
            np.testing.assert_array_equal(q[i],q[i+3])
            assert not np.array_equal(f[i],f[i+3])
            np.testing.assert_array_equal(np.roll(f[i],CFG["force_shift"],axis=0),f[i+3])


def test_regenerate():
    before = (DATA/"samples.csv").read_bytes()
    with np.load(DATA/"signals.npz") as data:
        saved = dict(data)
    prepare()
    assert before==(DATA/"samples.csv").read_bytes()
    with np.load(DATA/"signals.npz") as data:
        for k,v in saved.items():
            np.testing.assert_array_equal(data[k],v)


@pytest.mark.parametrize("method", METHODS)
def test_repeat_detector(method):
    a = run(method)
    params = (OUT/f"{method}.json").read_bytes()
    b = run(method)
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    assert params==(OUT/f"{method}.json").read_bytes()
    assert np.isfinite(a.score).all() and a.score.nunique()>1
    assert set(a.prediction) <= {0,1}

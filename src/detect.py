"""Sequence-level detectors. No provenance or original contact flags enter scoring."""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score

from .dataset import CFG, DATA, ROOT

OUT = ROOT / "results"
METHODS = ("fixed", "forest", "fusion")


def physical(q, f):
    # Empirical motion and load envelope, in rad, rad/s and N.
    speed = np.abs(np.diff(q, axis=1)) * CFG["hz"]
    return np.column_stack([np.abs(q).max((1,2)), speed.max((1,2)), f.sum(2).max(1)])


def features(q, f, train):
    delta = np.diff(q, axis=1)
    jerk_proxy = np.abs(np.diff(delta, axis=1)).max((1,2))
    held = (np.abs(delta).max(2) < 1e-8).mean(1)
    limits = physical(q[train], f[train]).max(0).clip(1e-8)
    load = (physical(q, f) / limits).max(1)

    # Compare log fingertip forces at similar joint configurations.
    # Exclude the entire query trajectory when computing training residuals.
    x = (q - q[train].mean((0,1))) / q[train].std((0,1)).clip(0.01)
    y = np.log1p(f)
    residual = []
    for i in range(len(q)):
        pool = train[train != i]
        tree = cKDTree(x[pool].reshape(-1, q.shape[-1]))
        _, idx = tree.query(x[i], k=CFG["neighbors"])
        pred = y[pool].reshape(-1, f.shape[-1])[idx].mean(1)
        residual.append(np.abs(pred-y[i]).mean())
    raw = np.column_stack([jerk_proxy, held, load, residual])
    normal = raw[train]
    z = (raw-normal.mean(0)) / np.maximum(normal.std(0), [1e-4, 1/179, .01, .01])
    risk = np.log1p(z.clip(0))
    groups = np.column_stack([risk[:,:2].max(1), risk[:,2:]])
    return raw, groups, limits


def calibrate(x, labels, fusion):
    weights = [np.ones(1)]
    if fusion:
        weights = [np.array(w)/5 for w in itertools.product(range(1,4), repeat=3) if sum(w)==5]
    best = None
    for w in weights:
        score = x @ w
        for threshold in np.unique(score):
            pred = score >= threshold
            key = (float(f1_score(labels, pred, zero_division=0)), -int(pred[labels==0].sum()))
            if best is None or key > best[0]:
                best = key, w, float(threshold)
    return best[1:]


def run(method):
    meta = pd.read_csv(DATA / "samples.csv")
    with np.load(DATA / "signals.npz") as data:
        q, f = data["q"], data["force"]
    assert len(meta)==len(q)==len(f) and np.array_equal(meta["sample"], np.arange(len(q)))
    train = meta.index[(meta.split=="train") & (meta.label==0)].to_numpy()
    val = meta.split.eq("val").to_numpy()
    out = meta.copy()
    params = {}
    if method == "fixed":
        limits = physical(q[train], f[train]).max(0).clip(1e-8)
        score = (physical(q,f)/limits).max(1)
        threshold = 1.0
        pred = score > threshold
        params["limits"] = limits.tolist()
    else:
        raw, groups, limits = features(q,f,train)
        if method == "forest":
            model = IsolationForest(n_estimators=CFG["trees"], random_state=CFG["seed"], n_jobs=1)
            model.fit(raw[train])
            x = -model.score_samples(raw)[:,None]
        elif method == "fusion":
            x = groups
            out[["temporal","physical","cross"]] = x
        else:
            raise ValueError(method)
        w, threshold = calibrate(x[val], meta.label.to_numpy()[val], method=="fusion")
        params["weights"] = w.tolist()
        score = x @ w
        pred = score >= threshold
    out["score"], out["prediction"] = score, pred.astype(int)
    params["threshold"] = threshold
    (OUT / f"{method}.json").write_text(json.dumps(params,indent=2))
    out.to_csv(OUT / f"{method}.csv",index=False)
    print(method, params)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    for method in ([args.method] if args.method else METHODS):
        run(method)

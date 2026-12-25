"""Read only the local copies after the one-time import."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
DATA = ROOT / "data/processed"
CFG = json.loads((ROOT / "configs/phase1.json").read_text())
DP = [12, 16, 20, 24, 29]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filename(epoch):
    return f"near_contact_ep{epoch}_near_stochastic.npz"


def acquire():
    base = ROOT / "research_input/results"
    folder = base / "phase7/evaluation01"
    files = [folder / filename(i) for i in CFG["epochs"].values()]
    files += [folder / "results.json", folder / "evaluation_definition.json",
              base / "phase4_20261116/diagnosis01/scene_definition.json"]
    records = []
    for p in files:
        dst = RAW / p.name
        h = digest(p)
        if not dst.exists():
            shutil.copyfile(p, dst)
        if digest(dst) != h:
            raise ValueError(f"Source mismatch: {p}")
        records.append(dict(source=str(p), file=p.name, bytes=p.stat().st_size, sha256=h))
    pd.DataFrame(records).to_csv(RAW / "manifest.csv", index=False)


def prepare():
    for row in pd.read_csv(RAW / "manifest.csv").itertuples():
        if digest(RAW / row.file) != row.sha256:
            raise ValueError(row.file)
    labels = json.loads((RAW / "scene_definition.json").read_text())["contact_filter_labels"]
    assert [i for i,x in enumerate(labels) if x.startswith("left_") and x.endswith("_DP")] == DP
    refs = {x["label"]: x["trials_detail"] for x in json.loads((RAW / "results.json").read_text())}
    rng = np.random.default_rng(CFG["seed"])
    rows, samples, audit = [], [], []
    for split, epoch in CFG["epochs"].items():
        path = RAW / filename(epoch)
        with np.load(path, allow_pickle=False) as d:
            assert d["active"].shape == (180, 8) and d["active"].all()
            joints = d["joints"].astype(float)
            forces = np.linalg.norm(d["forces"][:, :, DP, :].astype(float), axis=-1)
            tips, stable = d["tip"], d["stable"]
        for env, ref in enumerate(refs[path.stem]):
            q, f = joints[:, env], forces[:, env]
            peak = f.sum(axis=1).max()
            assert np.isclose(peak, ref["peak_force"], atol=1e-4)
            sid = f"ep{epoch}_env{env}"
            audit.append(dict(sequence=sid, peak_N=peak, reference_N=ref["peak_force"],
                              positive_frames=(f.sum(1)>0).sum()))
            t = int(rng.integers(40, 140))
            spike, frozen = q.copy(), q.copy()
            spike[t, -1] += CFG["spike_rad"]
            end = t + CFG["freeze_frames"]
            frozen[t:end] = q[t-1]
            shifted = np.roll(f, CFG["force_shift"], axis=0)
            for kind, a, b, lo, hi in [
                ("normal", q, f, -1, -1), ("numeric", spike, f, t, t+1),
                ("temporal", frozen, f, t, end), ("cross", q, shifted, 0, len(q))]:
                rows.append(dict(sample=len(rows), sequence=sid, file=path.name, env=env,
                                 split=split, source="phase7_sim", modified=kind!="normal",
                                 category=kind, label=int(kind!="normal"), start=lo, stop=hi))
                samples.append((a,b,tips[:,env],stable[:,env]))
    q,f,tip,stable = map(np.stack, zip(*samples))
    assert np.isfinite(q).all() and np.isfinite(f).all()
    np.savez_compressed(DATA / "signals.npz", q=q, force=f,
                        dq_est=np.diff(q,axis=1,prepend=q[:,:1])*CFG["hz"],
                        time_s=np.arange(1,181)/CFG["hz"], original_tip=tip, original_stable=stable)
    pd.DataFrame(rows).to_csv(DATA / "samples.csv", index=False)
    pd.DataFrame(audit).to_csv(ROOT / "results/audit.csv", index=False)


if __name__ == "__main__":
    acquire()
    prepare()

"""Export only the inputs needed for local inference, with no test labels."""
import json
import numpy as np
from ..dataset import ROOT, digest
from ..phase2.core import OUT, NEW, train_val, verify


def export():
    verify()
    folder = ROOT/'data/phase3'
    folder.mkdir(exist_ok=True)
    meta,q,f = train_val()
    assert meta.iloc[:8].label.eq(0).all() and meta.iloc[:8].split.eq('train').all()
    np.savez_compressed(folder/'reference.npz',q=q[:8],force=f[:8])
    names = json.loads((NEW/'definition.json').read_text())['joint_names']
    (folder/'joints.json').write_text(json.dumps(names,indent=2))
    paths = [folder/'reference.npz',folder/'joints.json',NEW/'signals.npz',OUT/'frozen.json',
             ROOT/'configs/phase1.json',ROOT/'src/dataset.py']
    (folder/'manifest.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():digest(p) for p in paths},indent=2))


if __name__=='__main__':
    export()

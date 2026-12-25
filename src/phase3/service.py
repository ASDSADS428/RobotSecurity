"""One-sequence inference and new, separate incident records."""
import json
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path
import numpy as np
from ..dataset import ROOT, CFG, digest
from ..phase2.core import Detector, OUT, NEW
from ..phase2.gateway import route

LIVE = ROOT/'results/phase3/events'
REF = ROOT/'data/phase3'
NAMES = {'fixed':'固定阈值','forest':'孤立森林','fusion':'多特征融合'}
ACTIONS = {'pass':'正常放行','quarantine':'异常隔离','review':'挂起核验'}


class Console:
    def __init__(self):
        for name,h in json.loads((REF/'manifest.json').read_text()).items():
            if digest(ROOT/name)!=h:
                raise ValueError(f'文件校验失败 {name}')
        record = json.loads((OUT/'frozen.json').read_text())
        for path,h in record['hashes'].items():
            if path.startswith('src'):
                p = ROOT/path.replace(chr(92),'/')
                if digest(p)!=h:
                    raise ValueError('冻结代码校验失败')
        self.rules = record['params']
        with np.load(REF/'reference.npz') as ref:
            self.model = Detector(ref['q'],ref['force'])
        if CFG!=record['config'] or self.model.limits.tolist()!=record['limits']:
            raise ValueError('配置不匹配')
        with np.load(NEW/'signals.npz') as data:
            self.q,self.f,self.t = data['q'],data['force'],data['time_s']
        self.joints = json.loads((REF/'joints.json').read_text())
        if self.q.shape!=(56,180,29) or self.f.shape!=(56,180,5):
            raise ValueError('输入维度错误')

    def detect(self,i,method,folder=LIVE):
        q,f = self.q[i],self.f[i]
        rule = self.rules[method]
        score = self.model.score(method,q,f,np.array(rule['weights']))
        decision,action = route(score,rule)
        key = uuid4().hex
        event = dict(id=key,utc=datetime.now(timezone.utc).isoformat(),sample=int(i),method=method,
                     score=score,threshold=rule['threshold'],review=rule['review'],
                     decision=decision,action=action)
        target = folder/action
        target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/f'{key}.npz',q=q,force=f,sample=i)
        tmp = folder/f'{key}.tmp'
        tmp.write_text(json.dumps(event,allow_nan=False))
        tmp.replace(folder/f'{key}.json')
        return event


def events(folder=LIVE):
    return sorted((json.loads(p.read_text()) for p in folder.glob('*.json')),key=lambda x:x['utc'],reverse=True)

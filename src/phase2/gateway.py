"""Offline routing. Inputs contain no truth labels."""
import numpy as np


def route(score,rule):
    if not np.isfinite(score):
        return 'uncertain','review'
    if score>=rule['threshold']:
        return 'abnormal','quarantine'
    if score>=rule['review']:
        return 'uncertain','review'
    return 'normal','pass'


def dispatch(log,q,f,directory):
    directory.mkdir(exist_ok=True)
    for action in ['pass','review','quarantine']:
        ids = log.loc[log.action==action,'sample'].to_numpy(dtype=int)
        np.savez_compressed(directory/f'{action}.npz',sample=ids,q=q[ids],force=f[ids])
    log.to_csv(directory/'security.csv',index=False)
    log[log.action=='quarantine'].to_csv(directory/'alerts.csv',index=False)

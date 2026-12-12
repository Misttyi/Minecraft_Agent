"""Exact-prestate lookup for Agent 3. No validation lookup, no environment step."""
import numpy as np
from .data import D,sha,readlines

def suggest(pov,vec,mask,condition,resource=None):
    if (pov.shape!=(64,64,3) or vec.shape!=(67,) or mask.shape!=(33,) or
        pov.dtype!=np.uint8 or vec.dtype!=np.float32 or mask.dtype!=np.bool_):
        return dict(refusal='nonstandard_input')
    key=sha(pov),sha(vec),sha(mask)
    for r in readlines(D/'annotations.jsonl'):
        if r['split']!='train' or r['condition']!=condition: continue
        if key!=tuple(r[k+'_sha256'] for k in ('pov','vec','mask')):continue
        if r['resource_route_required'] and resource!=r['resource']:
            return dict(refusal='mineral_route_required')
        if not mask[r['expert_action']]:return dict(refusal='illegal')
        return dict(action=r['expert_action'],macro=r['executed_action'],intent=r['intent'],
                    evidence=[r['path'],r['row']],reason=r['reason'])
    return dict(refusal='no_reviewed_training_prestate')

if __name__=='__main__':
    r=next(a for a in readlines(D/'annotations.jsonl') if a['split']=='train'
           and a['condition']=='hunting/strike' and a['source']=='new')
    with np.load(r['path'],allow_pickle=False) as z:
        print(suggest(*(z[k][r['row']] for k in ('pov','vec','mask')),condition=r['condition']))

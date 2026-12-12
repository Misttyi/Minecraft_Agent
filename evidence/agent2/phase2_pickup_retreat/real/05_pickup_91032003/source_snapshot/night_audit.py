"""Recorded night opportunities, effects and hidden-threat sensitivity."""
import json,math
from collections import Counter
from pathlib import Path
import numpy as np
from .review import load
from .expert import retreat,entity_roi,HOSTILES
H=Path(__file__).resolve().parent
def main():
    f=H/'real/04_night_91031611';receipt=json.loads((f/'receipt.json').read_text())
    rows=load(f/'completed.jsonl.gz')
    with np.load(f/'pre.npz') as z:pov=z['pov'];mask=z['mask']
    counts=Counter();details=[];sensitivity=[]
    for r in rows:
        if r['tick_before']<13000:continue
        i=r['index'];s=r['state_before'];p=r['priv']
        enemies=[e for e in p.get('entities',[]) if e['name'] in HOSTILES]
        near=[e for e in enemies if math.hypot(e['dx'],e['dz'])<=8]
        visible=[e for e in near if entity_roi(s,p,pov[i],e)]
        counts['night_boundaries']+=1;counts['any_hostile']+=bool(enemies);counts['near_hostile']+=bool(near)
        counts['roi_visible_hostile']+=bool(visible);counts['life_loss_macros']+=r['life_delta']<0
        if enemies or r['source']=='expert':
            details.append(dict(index=i,tick=r['tick_before'],source=r['source'],condition=r['condition'],
                action=r['action'],student_action=r['student_action'],failure=r['failure'],life=s['life'],
                life_delta=r['life_delta'],displacement=r['displacement'],reason=r['query']['reason'],
                near_hostiles=near,roi_visible_hostiles=visible,pre_sha256=r['pre_sha256']))
        if visible and r['source']!='expert':
            q=retreat(s,p,pov[i],mask[i]);public_candidates=dict(p,entities=visible)
            v=retreat(s,public_candidates,pov[i],mask[i])
            if q['action']!=v['action']:sensitivity.append(dict(index=i,all_entities_action=q['action'],visible_only_action=v['action']))
    result=dict(seed=91031611,split='held_out_validation_only',receipt=receipt,counts=dict(counts),
        opportunities=details,hidden_entity_action_sensitivity=sensitivity,
        caution='ROI is a search region, not semantic proof. Entity geometry and unseen-route grid remain privileged diagnostics. No night rows admitted for training.',
        damage_source='Not instrumented: life loss is observed, enemy attribution is not proven.',
        historical_replay='New natural seed run, not reconstruction of the historical exact state.')
    (H/'night_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(counts=dict(counts),stop=receipt.get('stop',receipt['status']),sensitivity=len(sensitivity))))
if __name__=='__main__':main()

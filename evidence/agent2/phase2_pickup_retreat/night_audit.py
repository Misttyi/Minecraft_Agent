"""Recorded night opportunities, effects and hidden-threat sensitivity."""
import json,math
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .review import load
from .expert import retreat,entity_roi,HOSTILES
from evidence.agent2.phase2_expert_followup.corrections import project
from evidence.agent2.phase0_v2_supplement.controller import target_angles,sight_cells,block_at
H=Path(__file__).resolve().parent
def main():
    f=H/'real/04_night_91031611';receipt=json.loads((f/'receipt.json').read_text())
    rows=load(f/'completed.jsonl.gz')
    with np.load(f/'pre.npz') as z:pov=z['pov'];mask=z['mask']
    counts=Counter();details=[];sensitivity=[];rejections=[];near_ids=[]
    for r in rows:
        if r['tick_before']<13000:continue
        i=r['index'];s=r['state_before'];p=r['priv']
        enemies=[e for e in p.get('entities',[]) if e['name'] in HOSTILES]
        near=[e for e in enemies if math.hypot(e['dx'],e['dz'])<=8]
        visible=[e for e in near if entity_roi(s,p,pov[i],e)]
        if near:near_ids.append(i)
        for e in near:
            if e in visible:continue
            point=[e['dx'],e['dy']+.9,e['dz']];projection=project(s,point);obstacle=None
            if projection is None:reason='behind_camera'
            elif not(1<=projection[0]<=62 and 1<=projection[1]<=62):reason='outside_image'
            else:
                reason='size_or_pixel_gate';yaw,pitch,dist=target_angles(*point);grid=np.asarray(p['grid']).reshape(9,21,21)
                reach=math.sqrt(dist*dist+(1.62-point[1])**2)
                for cell,d in sight_cells(s,yaw,pitch,max(0,reach-.35)):
                    code=block_at(grid,s,cell)
                    if code!=1:reason='occluded_or_unknown';obstacle=dict(cell=cell,code=code,distance=d);break
            rejections.append(dict(index=i,tick=r['tick_before'],entity=e,projection=projection,reason=reason,first_obstruction=obstacle))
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
        near_enemy_rejections=rejections,rejection_counts=dict(Counter(r['reason'] for r in rejections)),
        caution='ROI is a search region, not semantic proof. Entity geometry and unseen-route grid remain privileged diagnostics. No night rows admitted for training.',
        damage_source='Not instrumented: life loss is observed, enemy attribution is not proven.',
        historical_replay='New natural seed run, not reconstruction of the historical exact state.')
    (H/'night_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for start in range(0,len(near_ids),9):
        ids=near_ids[start:start+9];im=Image.new('RGB',(900,300*math.ceil(len(ids)/3)),'#222');draw=ImageDraw.Draw(im)
        for j,i in enumerate(ids):
            x=j%3*300;y=j//3*300;im.paste(Image.fromarray(pov[i]).resize((256,256),Image.Resampling.NEAREST),(x,y))
            draw.text((x,y+258),'i=%s tick=%s life=%s'%(i,rows[i]['tick_before'],rows[i]['state_before']['life']),fill='white')
        im.save(H/'review'/('night_near_%s.png'%(start//9)))
    print(json.dumps(dict(counts=dict(counts),stop=receipt.get('stop',receipt['status']),sensitivity=len(sensitivity))))
if __name__=='__main__':main()

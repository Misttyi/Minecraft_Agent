"""Explain rejected real pickup states using archived evidence only."""
import json,gzip,math
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from evidence.agent2.phase2_expert_followup.corrections import project
from evidence.agent2.phase0_v2_supplement.controller import target_angles,sight_cells,block_at
H=Path(__file__).resolve().parent
def main():
    f=H/'real/03_pickup_91032003'
    with gzip.open(f/'queries.jsonl.gz','rt',encoding='utf8') as z:rows=[json.loads(l) for l in z]
    with np.load(f/'pre.npz') as z:povs=z['pov']
    result=[]
    for r in rows:
        if r['query']['reason']!='drop_not_pixel_reviewable':continue
        for e in r['priv']['entities']:
            if e['name'] not in ('log','log2') or math.hypot(e['dx'],e['dz'])>5:continue
            s=r['state_before'];point=[e['dx'],e['dy']+.2,e['dz']];p=project(s,point);obstacle=None
            if p is None:reason='behind_camera'
            elif not(1<=p[0]<=62 and 1<=p[1]<=62):reason='outside_image'
            else:
                reason='other_pixel_gate';yaw,pitch,dist=target_angles(*point);g=np.asarray(r['priv']['grid']).reshape(9,21,21)
                reach=math.sqrt(dist*dist+(1.62-point[1])**2)
                for cell,d in sight_cells(s,yaw,pitch,max(0,reach-.35)):
                    code=block_at(g,s,cell)
                    if code!=1:reason='occluded_or_unknown';obstacle=dict(cell=cell,code=code,distance=d);break
            result.append(dict(index=r['index'],tick=r['tick_before'],condition=r['condition'],reason=reason,
                point=point,projection=p,first_obstruction=obstacle,pre_sha256=r['pre_sha256']))
    (H/'pickup_rejections.json').write_text(json.dumps(dict(counts=dict(Counter(r['reason'] for r in result)),rows=result),indent=2)+'\n',encoding='utf8')
    chosen=[]
    for reason in dict.fromkeys(r['reason'] for r in result):chosen.append(next(r for r in result if r['reason']==reason))
    im=Image.new('RGB',(300*len(chosen),310),'#222');draw=ImageDraw.Draw(im)
    for j,r in enumerate(chosen):
        pic=Image.fromarray(povs[r['index']]).resize((256,256),Image.Resampling.NEAREST);im.paste(pic,(j*300,0))
        draw.multiline_text((j*300,258),'i=%s t=%s\n%s'%(r['index'],r['tick'],r['reason']),fill='white')
    im.save(H/'pickup_rejections.png');print(Counter(r['reason'] for r in result))
if __name__=='__main__':main()

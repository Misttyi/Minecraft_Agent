"""Check completed follow-up runs and render original frames plus target ROIs."""
import json,hashlib,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from mc_rl.macros import MACRO_INDEX
from evidence.agent2.phase0_v2_supplement.controller import target_angles,wrap
H=Path(__file__).resolve().parent
def load(p):return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines()]
def run():
    summary=[];out=H/'review';out.mkdir(exist_ok=True)
    for f in sorted((H/'real').glob('*')):
        if not (f/'receipt.json').exists():continue
        rec=json.loads((f/'receipt.json').read_text());rows=load(f/'boundaries.jsonl');comp=load(f/'completed.jsonl');frames=np.load(f/'pov.npz')
        assert rec['status']=='closed';assert len(rows)==len(comp)==rec['macros'];assert len(frames['pov'])==len(rows)+1
        for i,(r,c) in enumerate(zip(rows,comp)):
            a=np.load(f/('pre_%06d.npz'%i));assert a['vec'].shape==(67,) and a['mask'].shape==(33,)
            assert hashlib.sha256(a['pov'].tobytes()+a['vec'].tobytes()).hexdigest()==r['pre_sha256']
            assert np.array_equal(a['pov'],frames['pov'][i]);assert a['mask'][MACRO_INDEX[r['action']]]
            assert r['tick_before']==int(frames['ticks'][i]) and c['tick_after']==int(frames['ticks'][i+1])
        ids=sorted(set([r['index'] for r in rows if r['source']=='expert']+[len(rows)]))
        for start in range(0,len(ids),9):
            sheet=Image.new('RGB',(900,310*math.ceil(len(ids[start:start+9])/3)),'#222');d=ImageDraw.Draw(sheet)
            for k,i in enumerate(ids[start:start+9]):
                x=k%3*300;y=k//3*310;im=Image.fromarray(frames['pov'][i]).resize((256,256),Image.Resampling.NEAREST)
                if i<len(rows) and rows[i]['candidate'].get('pixel_evidence'):
                    box=rows[i]['candidate']['pixel_evidence']['box'];ImageDraw.Draw(im).rectangle(tuple(v*4 for v in box),outline='cyan',width=1)
                sheet.paste(im,(x,y));title='%s i=%s tick=%s'%(f.name,i,frames['ticks'][i])
                if i<len(rows):title+='\n'+rows[i]['source']+'/'+rows[i]['action']+' '+str(rows[i]['candidate']['kind'])
                d.multiline_text((x,y+257),title,fill='white')
            sheet.save(out/(f.name+'_'+str(start//9)+'.png'))
        corrections=[]
        for r,c in zip(rows,comp):
            if r['source']!='expert' or not r['failure_predicate']:continue
            p=r['candidate']['target'];s=r['state_before'];t=c['state_after'];after=[s[k]+v-t[k] for k,v in zip(('x','y','z'),p)]
            before_error=abs(wrap(target_angles(*p)[0]-s['yaw']));after_error=abs(wrap(target_angles(*after)[0]-t['yaw']))
            corrections.append(dict(index=r['index'],tick=r['tick_before'],condition=r['condition'],student=r['student_action'],expert=r['action'],
                failure=r['failure_predicate'],vector_provenance=r['vector_provenance'],pixel_evidence=r['candidate'].get('pixel_evidence'),
                yaw_error_before=before_error,yaw_error_after=after_error,pre_sha256=r['pre_sha256']))
        summary.append(dict(folder=f.name,receipt=rec,alignment='passed',candidate_corrections=corrections,
            actions=[dict(index=r['index'],tick=r['tick_before'],action=r['action'],kind=r['candidate']['kind'],log_delta=c['log_delta'],
                before_log=r['state_before']['log'],after_log=c['state_after']['log'],
                pos_before=[r['state_before'][k] for k in ('x','y','z')],pos_after=[c['state_after'][k] for k in ('x','y','z')])
                for r,c in zip(rows,comp) if r['source']=='expert']))
    (H/'review.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary))
if __name__=='__main__':run()

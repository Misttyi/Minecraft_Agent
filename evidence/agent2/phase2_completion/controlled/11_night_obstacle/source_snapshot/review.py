import gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from mc_rl.macros import MACRO_INDEX
H=Path(__file__).resolve().parent
def rows(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return [json.loads(l) for l in f]
def main():
    result=[]
    for group in ('controlled','controlled_student','real'):
        for f in sorted((H/group).glob('*')):
            if not (f/'receipt.json').exists():continue
            receipt=json.loads((f/'receipt.json').read_text())
            if receipt['macros']==0:
                result.append(dict(folder=f.relative_to(H).as_posix(),receipt=receipt,alignment='no_executed_macro'));continue
            controlled=group=='controlled'
            r=rows(f/('steps.jsonl.gz' if controlled else 'completed.jsonl.gz'))
            with np.load(f/('observations.npz' if controlled else 'pre.npz')) as z:a={k:z[k] for k in z.files}
            if controlled:p=a
            else:
                with np.load(f/'pov.npz') as z:p={k:z[k] for k in z.files}
            assert len(r)==receipt['macros']==len(a['vec'])==len(a['mask'])
            assert len(p['pov'])==len(r)+1
            assert a['vec'].shape==(len(r),67) and a['mask'].shape==(len(r),33)
            for i,x in enumerate(r):
                assert x['index']==i and x['tick_before']==p['ticks'][i] and x['tick_after']==p['ticks'][i+1]
                assert a['mask'][i,MACRO_INDEX[x['action']]]
                data=a['pov'][i].tobytes()+(b'' if controlled else a['vec'][i].tobytes())
                assert hashlib.sha256(data).hexdigest()==x['pre_sha256']
            corrections=[x for x in r if x.get('failure')]
            expert=r if controlled else [x for x in r if x['source']=='expert']
            target_track=[]
            for x in expert:
                s=x['state_before'];e=[v for v in x['priv'].get('entities',[]) if v['name'] in ('Zombie','Skeleton','Spider','Creeper')]
                target_track.append(dict(tick=x['tick_before'],life=s['life'],nearest=min([math.hypot(v['dx'],v['dz']) for v in e] or [None])))
            ids=sorted(set([0,len(r)]+[i for x in corrections for i in (max(0,x['index']-1),x['index'],x['index']+1)]+[x['index'] for x in expert[:6]+expert[-3:]]))
            for offset in range(0,len(ids),9):
                selected=ids[offset:offset+9];im=Image.new('RGB',(900,300*math.ceil(len(selected)/3)),'#222');draw=ImageDraw.Draw(im)
                for j,i in enumerate(selected):
                    xx=j%3*300;yy=j//3*300;im.paste(Image.fromarray(p['pov'][i]).resize((256,256),Image.Resampling.NEAREST),(xx,yy))
                    draw.text((xx,yy+260),'i=%s tick=%s %s'%(i,p['ticks'][i],r[i]['action'] if i<len(r) else 'END'),fill='white')
                im.save(f/('audit_%s.png'%(offset//9)))
            result.append(dict(folder=f.relative_to(H).as_posix(),receipt=receipt,alignment='passed',
                training_origin='natural_rollin' if group=='real' else 'controlled_fixture_separate_provenance',
                corrections=[{k:x[k] for k in ('index','tick_before','condition','student_action','action','actual_policy_input','failure','pre_sha256','query')} for x in corrections],
                expert_log_gain=sum(x['state_after']['log']-x['state_before']['log'] for x in expert),
                expert_min_life=min([x['state_after']['life'] for x in expert] or [receipt.get('final',{}).get('life')]),
                target_track=target_track))
    (H/'review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps([dict(folder=x['folder'],stop=x['receipt'].get('stop',x['receipt']['status']),corrections=len(x.get('corrections',[])),gain=x.get('expert_log_gain')) for x in result]))
if __name__=='__main__':main()

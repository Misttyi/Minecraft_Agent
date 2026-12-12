"""Offline verification and opportunity census; no labels are auto-admitted."""
import gzip,hashlib,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from mc_rl.macros import MACRO_INDEX
H=Path(__file__).resolve().parent
def load(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return [json.loads(l) for l in f]
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def run():
    summaries=[];out=H/'review';out.mkdir(exist_ok=True)
    for folder in sorted((H/'real').glob('*')):
        if not (folder/'receipt.json').exists():continue
        receipt=json.loads((folder/'receipt.json').read_text())
        if receipt['status']=='error' and receipt['macros']==0:
            summaries.append(dict(folder=folder.name,receipt=receipt,alignment='no_game_observation_startup_error',
                typed_drop_boundaries=0,night_hostile_boundaries=0,reviewable_candidates=0,actual_corrections=[],expert_chain=[]))
            continue
        rows=load(folder/'queries.jsonl.gz');completed=load(folder/'completed.jsonl.gz')
        # Materialize once: indexing NpzFile repeatedly re-inflates the entire
        # trajectory on every row (quadratic work for a full-night recording).
        with np.load(folder/'pre.npz') as z:a={k:z[k] for k in z.files}
        with np.load(folder/'pov.npz') as z:p={k:z[k] for k in z.files}
        assert len(rows)==len(completed)==len(a['pov'])==receipt['macros']
        assert len(p['pov'])==len(rows)+1
        assert a['vec'].shape==(len(rows),67) and a['mask'].shape==(len(rows),33)
        for i,(r,c) in enumerate(zip(rows,completed)):
            assert r['index']==c['index']==i and r['tick_before']==a['ticks'][i]==p['ticks'][i]
            assert c['tick_after']==p['ticks'][i+1]
            assert np.array_equal(a['pov'][i],p['pov'][i])
            assert hashlib.sha256(a['pov'][i].tobytes()+a['vec'][i].tobytes()).hexdigest()==r['pre_sha256']
            assert a['mask'][i,MACRO_INDEX[r['action']]]
        itemrows=[r for r in rows if any(e['name'] in ('log','log2') for e in r['priv'].get('entities',[]))]
        enemyrows=[r for r in rows if r['tick_before']>=13000 and any(e['name'] in ('Skeleton','Zombie','Creeper','Spider') for e in r['priv'].get('entities',[]))]
        visible=[r for r in rows if r['query'].get('roi')]
        corrections=[r for r in rows if r['failure']]
        gains=[dict(index=c['index'],tick=c['tick_after'],source=c['source'],gain=c['log_delta']) for c in completed if c['log_delta']>0]
        selected=set()
        for r in rows:
            if r['source']=='expert':selected.update([max(0,r['index']-1),r['index'],r['index']+1])
        if not selected:
            candidates=visible or itemrows or enemyrows
            selected.update(r['index'] for r in candidates[:9]+candidates[-9:])
            selected.update([0,len(rows)])
            damaged=[c['index'] for c in completed if c['life_delta']<0]
            selected.update(damaged[-9:])
        selected=sorted(selected)
        if len(selected)>54:selected=selected[:27]+selected[-27:]
        for start in range(0,len(selected),9):
            ids=selected[start:start+9];im=Image.new('RGB',(900,310*math.ceil(len(ids)/3)),'#222');draw=ImageDraw.Draw(im)
            for j,i in enumerate(ids):
                x=j%3*300;y=j//3*310;pic=Image.fromarray(p['pov'][i]).resize((256,256),Image.Resampling.NEAREST)
                if i<len(rows) and rows[i]['query'].get('roi'):
                    ImageDraw.Draw(pic).rectangle(tuple(v*4 for v in rows[i]['query']['roi']['box']),outline='cyan',width=1)
                im.paste(pic,(x,y));label='%s i=%s t=%s'%(folder.name,i,p['ticks'][i])
                if i<len(rows):label+='\n%s/%s life=%s'%(rows[i]['source'],rows[i]['action'],rows[i]['state_before']['life'])
                draw.multiline_text((x,y+257),label,fill='white')
            im.save(out/('%s_%s.png'%(folder.name,start//9)))
        summaries.append(dict(folder=folder.name,receipt=receipt,alignment='passed',
            charged_macro_rows=len(rows),executed_macro_rows=sum(c['tick_after']>c['tick_before'] for c in completed),
            interrupted_rows=[c['index'] for c in completed if c.get('interrupted')],
            reserved_but_unexecuted_rows=[c['index'] for c in completed if c['tick_after']==c['tick_before']],
            query_reasons=dict(Counter(r['query']['reason'] for r in rows)),conditions=dict(Counter(str(r['condition']) for r in rows)),
            typed_drop_boundaries=len(itemrows),night_hostile_boundaries=len(enemyrows),reviewable_candidates=len(visible),
            student_log_gains=gains,actual_corrections=[dict(index=r['index'],tick=r['tick_before'],condition=r['condition'],
                action=r['action'],student_action=r['student_action'],failure=r['failure'],actual_policy_input=r['actual_policy_input'],
                pre_sha256=r['pre_sha256'],query=r['query']) for r in corrections],
            expert_chain=[dict(index=c['index'],tick=c['tick_before'],action=c['action'],displacement=c['displacement'],
                log_delta=c['log_delta'],life_delta=c['life_delta'],query_reason=c['query']['reason']) for c in completed if c['source']=='expert'],
            visual_review='see admission_review.json; separate from automatic alignment' if (H/'admission_review.json').exists() else 'pending',gallery_frames=selected))
    write(H/'review.json',summaries)
    print(json.dumps([dict(folder=s['folder'],stop=s['receipt'].get('stop',s['receipt']['status']),macros=s['receipt']['macros'],ticks=s['receipt']['ticks'],
        drops=s['typed_drop_boundaries'],night_hostiles=s['night_hostile_boundaries'],visible=s['reviewable_candidates'],
        corrections=len(s['actual_corrections']),expert_macros=s['receipt']['expert_macros']) for s in summaries]))
if __name__=='__main__':run()

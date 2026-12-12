"""Audit closed real validation windows, render original POV for manual review."""
import hashlib,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
H=Path(__file__).resolve().parent
def load(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
def render(items,path):
    w=300;h=306;im=Image.new('RGB',(w*3,h*math.ceil(len(items)/3)),'#222222');draw=ImageDraw.Draw(im)
    for i,(frame,text) in enumerate(items):
        x=i%3*w;y=i//3*h;im.paste(Image.fromarray(frame).resize((256,256),Image.Resampling.NEAREST),(x,y));draw.multiline_text((x,y+258),text,fill='white')
    im.save(path)
def run():
    from mc_rl.macros import MACRO_INDEX
    summaries=[];images=H/'review';images.mkdir(exist_ok=True)
    for folder in sorted((H/'real').glob('*')):
        if not (folder/'receipt.json').exists():continue
        receipt=json.loads((folder/'receipt.json').read_text());rows=load(folder/'boundaries.jsonl');completed=load(folder/'completed.jsonl')
        b=np.load(folder/'pov.npz',allow_pickle=False)
        assert receipt['status']=='closed',receipt
        assert len(rows)==len(completed)==receipt['macros']
        assert len(b['pov'])==len(rows)+1
        for i,(r,c) in enumerate(zip(rows,completed)):
            a=np.load(folder/('pre_%06d.npz'%i),allow_pickle=False)
            assert a['pov'].shape==(64,64,3) and a['vec'].shape==(67,) and a['mask'].shape==(33,)
            assert hashlib.sha256(a['pov'].tobytes()+a['vec'].astype(np.float32).tobytes()).hexdigest()==r['pre_sha256']
            assert np.array_equal(a['pov'],b['pov'][i]) and r['tick_before']==int(b['ticks'][i])
            assert c['tick_after']==int(b['ticks'][i+1]) and c['index']==i
            assert a['mask'][MACRO_INDEX[r['action']]],(i,r['action'])
        corrections=[r for r in rows if r['source']=='expert']
        chosen=sorted(set([r['index'] for r in corrections]+[r['index']+1 for r in corrections]))
        if not chosen:
            chosen=sorted(set([0,len(rows)]+[r['index'] for r in rows if r['condition']=='combat/retreat']))
            if len(chosen)>27:chosen=chosen[:9]+chosen[-18:]
        for start in range(0,len(chosen),9):
            items=[]
            for i in chosen[start:start+9]:
                text='%s boundary=%s tick=%s'%(folder.name,i,b['ticks'][i])
                if i<len(rows):text+='\n%s / %s'%(rows[i]['source'],rows[i]['action'])
                else:text+='\nterminal'
                items.append((b['pov'][i],text))
            render(items,images/('%s_%s.png'%(folder.name,start//9)))
        summaries.append(dict(folder=folder.name,macros=len(rows),ticks=receipt['ticks'],corrections=len(corrections),
            alignment='passed',failure_predicates=dict(Counter(r['failure_predicate'] for r in corrections)),
            candidates=dict(Counter(r['candidate']['reason'] for r in rows)),
            conditions=dict(Counter(str(r['condition']) for r in rows)),
            correction_rows=[dict(index=r['index'],tick=r['tick_before'],action=r['action'],condition=r['condition'],
                kind=r['candidate']['kind'],target=r['candidate']['target'],failure=r['failure_predicate'],
                log_delta=completed[r['index']]['log_delta']) for r in corrections],
            receipt=receipt,visual_review='pending'))
    (H/'real_verification.json').write_text(json.dumps(summaries,indent=2)+'\n',encoding='utf8')
    print(json.dumps([{k:v for k,v in s.items() if k not in ('receipt','correction_rows')} for s in summaries]))
if __name__=='__main__':run()

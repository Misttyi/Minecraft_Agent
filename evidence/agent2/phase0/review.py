"""Readable evidence cards and complete boundary-frame HTML for manual review."""
import base64
import html
import io
from PIL import Image, ImageDraw
from evidence.agent2.phase0.common import *

CASES=[('craft_train','evidence/agent2/replays/craft_3100.npz',None),
       ('craft_validation','evidence/agent2/replays/craft_3102.npz',None),
       ('food_train',rel(REC/'evidence/agent2/recovery_v4/replays/eat_2600.npz'),[0,20,28,29,35,36,38,39,40,453,454,455]),
       ('food_validation',rel(REC/'evidence/agent2/recovery_v4/replays/eat_2611.npz'),[0,180,183,184,198,199,207,208,209,210,211,533,534,535]),
       ('water_train','evidence/agent2/dagger01/raw/survive_day_3972_water.npz',None),
       ('water_validation','evidence/agent2/dagger01/raw/survive_day_3965_water.npz',list(range(14))+[97,98,99,100,101]),
       ('seal_train','evidence/agent2/transfer/raw/shelter_3926_shelter.npz',None),
       ('seal_validation','evidence/agent2/replays/survive_day_3142.npz',list(range(938,947))),
       ('night_train','evidence/agent2/replays/survive_day_3101.npz',None),
       ('night_validation','evidence/agent2/replays/survive_day_3142.npz',[1101,1102,1103,1200,1300,2000]),
       ('hunt_train_2601',rel(REC/'evidence/agent2/recovery_v4/replays/hunt_2601.npz'),'hunt'),
       ('hunt_train_2604',rel(REC/'evidence/agent2/recovery_v4/replays/hunt_2604.npz'),'hunt'),
       ('hunt_validation_2702',rel(REC/'evidence/agent2/recovery_v4/replays/hunt_2702.npz'),'hunt'),
       ('food_train_2603',rel(REC/'evidence/agent2/recovery_v4/replays/eat_2603.npz'),[0,28,29,45,46,47,491,492,493,494])]

def main(cases=CASES, index_name='review_cases.jsonl'):
    out=HERE/'review';out.mkdir(exist_ok=True)
    index=[]
    for name,path,indices in cases:
        trace,frames,meta=replay(ROOT/path)
        if indices=='hunt':
            eventrows=[i for i in range(1,len(trace)) if hit(trace[i-1],trace[i]) or gained(trace[i-1],trace[i],'meat')]
            first_seen=next((i for i,r in enumerate(trace) if r.get('nearest_animal') is not None),0)
            selected=[0,first_seen,max(0,first_seen-1)]
            pickups=[i for i in range(1,len(trace)) if gained(trace[i-1],trace[i],'meat')]
            for i in eventrows[:3]+eventrows[-2:]+pickups: selected.extend([max(0,i-1),i])
            indices=sorted(set(selected))
        if name=='night_train':
            indices=[i for i,r in enumerate(trace) if 12500<=r['ticks']<=12700 or 22900<=r['ticks']<=23000]
        if indices is None: indices=list(range(len(trace)))
        cols=4;cellw=310;cellh=275
        sheet=Image.new('RGB',(cellw*cols,cellh*((len(indices)+cols-1)//cols)), 'white');draw=ImageDraw.Draw(sheet)
        for q,i in enumerate(indices):
            r=trace[i];x=q%cols*cellw;y=q//cols*cellh
            sheet.paste(Image.fromarray(frames[i]).resize((160,160),Image.Resampling.NEAREST),(x,y))
            text=f"obs {i} tick {int(r['ticks'])} after {r['macro']}\nlife {r['life']} food {r['food']} meat {r['meat']}\nlog {r['log']} plank {r['planks']} table {r['crafting_table']}\nair {r.get('air')} foot {r.get('foot')} ground {r.get('ground')}\nshaft {r.get('shaft')} overhead {r.get('overhead')}"
            text+=f"\nstick {r.get('stick')} sword {r.get('wooden_sword')} pickaxe {r.get('wooden_pickaxe')}\ntable_near {r.get('table_near')}"
            draw.multiline_text((x,y+160),text,fill='black')
        sheet.save(out/(name+'.png'))
        # Store every boundary for the short episodes and each review range for long ones.
        lo,hi=(0,len(trace)) if len(trace)<700 else (min(indices),max(indices)+1)
        payload=[]
        for i in range(lo,hi):
            stream=io.BytesIO();Image.fromarray(frames[i]).save(stream,format='PNG')
            payload.append(dict(index=i,state=trace[i],image='data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()))
        doc='''<!doctype html><meta charset="utf-8"><title>Phase 0 replay</title><style>body{font:16px sans-serif;max-width:1100px;margin:24px auto}img{image-rendering:pixelated;width:384px}pre{white-space:pre-wrap}</style><h1>NAME</h1><p>SOURCE</p><button onclick="step(-1)">Previous</button><button onclick="step(1)">Next</button><input id="slider" type="range" min="0" max="MAX" value="0" oninput="pos=+this.value;show()"><div id="info"></div><img id="frame"><pre id="state"></pre><script id="data" type="application/json">PAYLOAD</script><script>const rows=JSON.parse(document.getElementById('data').textContent);let pos=0;function show(){const r=rows[pos];document.getElementById('slider').value=pos;document.getElementById('info').textContent='Observation '+r.index+' (result of action '+(r.index-1)+')';document.getElementById('frame').src=r.image;document.getElementById('state').textContent=JSON.stringify(r.state,null,2)}function step(d){pos=Math.max(0,Math.min(rows.length-1,pos+d));show()}show()</script>'''
        doc=doc.replace('NAME',name).replace('SOURCE',html.escape(path)).replace('MAX',str(len(payload)-1)).replace('PAYLOAD',json.dumps(payload).replace('</','<\\/'))
        (out/(name+'.html')).write_text(doc,encoding='utf-8')
        index.append(dict(case_id=name,replay_path=path,replay_sha256=sha(ROOT/path),observations=indices,html_range=[lo,hi],status='pending_visual_review'))
    write(HERE/index_name,index)
    print('rendered',len(index),'cases')

if __name__=='__main__': main()

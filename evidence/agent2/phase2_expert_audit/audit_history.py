"""Read immutable DAgger archives; render original pre-state pixels for review."""
import gzip, hashlib, json, math
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from mc_rl.macros import MACROS

H=Path(__file__).resolve().parent
D=H/'inputs/e13a777/runs/bc/phase2_dagger/round_01'
def read(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return [json.loads(l) for l in f]
def write(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def wrap(a):return (a+180)%360-180
def contact(items,path,columns=3):
    cellw,cellh=320,330
    canvas=Image.new('RGB',(columns*cellw,math.ceil(len(items)/columns)*cellh),'#202020');draw=ImageDraw.Draw(canvas)
    for i,(pixels,lines) in enumerate(items):
        x,y=(i%columns)*cellw,(i//columns)*cellh
        canvas.paste(Image.fromarray(np.asarray(pixels,dtype=np.uint8)).resize((256,256),Image.Resampling.NEAREST),(x,y))
        draw.multiline_text((x,y+258),'\n'.join(lines),fill='white',spacing=2)
    canvas.save(path)
def run():
    queries=[];interventions=[];worlds={};images=H/'visual_review';images.mkdir(exist_ok=True)
    for seed in range(91032001,91032005):
        q=read(D/f'collection/seed_{seed}.queries.jsonl.gz');r=read(D/f'collection/seed_{seed}.interventions.jsonl.gz')
        queries+=q;interventions+=r
        gather=[x for x in q if x['query']['intent']['skill_id']=='gathering']
        worlds[str(seed)]=dict(queries=len(q),interventions=len(r),max_query_log=max(x['state_before']['log'] for x in q),
            query_intents=dict(Counter(x['query']['intent']['skill_id'] for x in q)),
            gathering_teacher_actions=dict(Counter(x['query']['expert_action_name'] for x in gather)),
            rejections=dict(Counter(str(x['rejection_reason']) for x in q)),
            query_priv_before=sum(x.get('priv_before') is not None for x in q),
            query_pov=sum('pov' in x for x in q),
            gathering_rejections=dict(Counter(str(x['rejection_reason']) for x in q if x['actual_condition']=='goal:gathering')))
    manifest=json.loads((D/'data/manifest.json').read_text())
    byid={r['row_id']:r for r in interventions};a=np.load(D/'data/dagger.npz',allow_pickle=False)
    details=[]
    for index,m in enumerate(manifest['rows']):
        r=byid[m['row_id']];p=np.asarray(r['pov'],dtype=np.uint8);v=np.asarray(r['vec'],dtype=np.float32)
        assert hashlib.sha256(p.tobytes()+v.tobytes()).hexdigest()==r['pre_sha256']
        assert np.array_equal(a['pov'][index],p) and np.array_equal(a['vec'][index],v)
        assert np.array_equal(a['mask'][index],r['effective_mask'])
        assert a['labels'][index]==r['executed_action'] and a['conditions'][index]==36
        assert r['course_mask'][r['executed_action']] and r['effective_mask'][r['executed_action']]
        b,c=r['state_before'],r['state_after'];target=r.get('nearest_log_before')
        name=MACROS[r['executed_action']]
        worldtarget=pre_error=post_error=dist0=dist1=progress=None
        if target is not None:
            yaw=math.degrees(math.atan2(-target[0],target[2]))
            worldtarget=[b['x']+target[0],b['y']+target[1],b['z']+target[2]]
            rel_after=[worldtarget[k]-c[key] for k,key in enumerate(['x','y','z'])]
            yaw_after=math.degrees(math.atan2(-rel_after[0],rel_after[2]))
            pre_error=wrap(yaw-b['yaw']);post_error=wrap(yaw_after-c['yaw'])
            dist0=math.hypot(target[0],target[2]);dist1=math.hypot(rel_after[0],rel_after[2])
            progress=(abs(post_error)<abs(pre_error)-1 or abs(post_error)<8) if name.startswith('turn_') else dist1<dist0-.1
        details.append(dict(index=index,row_id=r['row_id'],seed=r['seed'],tick=r['tick_before'],tick_after=r['tick_after'],
             action=name,student_action=MACROS[r['student_action']],intent=r['query']['intent'],
             raw_eligible=r['eligibility']=='eligible',reclassified=r['eligibility']!='eligible',
             pre_sha256=r['pre_sha256'],mask_legal=True,array_alignment=True,condition=36,
             target=target,target_world=worldtarget,pre_yaw_error=pre_error,post_yaw_error=post_error,
             distance_before=dist0,distance_after=dist1,fixed_target_progress=progress,
             log_delta=c['log']-b['log'],life_delta=c['life']-b['life'],air_delta=c['air']-b['air'],
             exact_expert_memory_archived=False,visual_review='pending'))
    for start in range(0,len(details),9):
        items=[]
        for x in details[start:start+9]:
            r=byid[x['row_id']]
            items.append((r['pov'],[f"#{x['index']} {x['seed']} tick={x['tick']}",
                f"{x['action']} intent={x['intent']['skill_id']}",
                f"target yaw error={x['pre_yaw_error']:.1f} -> {x['post_yaw_error']:.1f}" if x['target'] is not None else 'target geometry not archived']))
        contact(items,images/f'dagger27_{start//9}.png')
    diagnostics={p.name:len(read(p)) for p in (D/'teacher_diagnostics').glob('*.gz')}
    summary=dict(queries=len(queries),interventions=len(interventions),eligible=len(details),
        raw_eligible=sum(r['eligibility']=='eligible' for r in interventions),
        reclassified=sum(r['reclassified'] for r in details),
        fixed_target_progress=sum(r['fixed_target_progress'] is True for r in details),
        missing_target_geometry=sum(r['target'] is None for r in details),
        actions=dict(Counter(r['action'] for r in details)),
        intents=dict(Counter(r['intent']['skill_id'] for r in details)),
        condition_rejection=dict(Counter(x['actual_condition']+'|'+str(x['rejection_reason']) for x in queries)),
        worlds=worlds,diagnostics=diagnostics,real_starts=0)
    write(H/'dagger27_checks.json',details);write(H/'stage2_archive_summary.json',summary)
    print(json.dumps(summary))
if __name__=='__main__':run()

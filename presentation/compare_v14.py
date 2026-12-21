"""V14 paired two-task evaluation. No optimization or changes to the V8 runner."""
import csv
import gzip
import io
import json
import random
import statistics
import time
import traceback
from collections import Counter
import numpy as np
import torch

from presentation import compare_v8 as base
from presentation.compare_v8 import Client, public, SEEDS, ROOT, file_sha, training_alive
from presentation.d14_matched import say, write, save
from mc_rl.agent4_v14 import BASE, CHANGED, ROUTES, WEIGHT, SHA256, resolution, load_agent
from mc_rl.features import snapshot
from mc_rl.tasks import get_task, TaskTracker
from survive_day.eval import AgentEnvView

OUT = base.OUT.parent/'controller_v14_297'
PLAN = [row for size in (192,64) for row in base.PLAN
        if row[0] in CHANGED and resolution(row[0]) == size]
TOTAL = len(PLAN)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def protocol():
    ref = read(base.OUT/'protocol.json')
    assert base.protocol() == ref
    prev = read(base.OUT.parent/'controller_v13_297/protocol.json')
    assert all(file_sha(ROOT / k)==h for k,h in prev['sources'].items())
    assert prev['schedule']==[list(row) for row in PLAN]
    assert TOTAL == 20 and len(set((n,s) for n,s,r in PLAN)) == 20
    assert {k for k in ROUTES if ROUTES[k] != BASE[k]} == set(CHANGED)
    assert all(tuple(s for n,s,_ in PLAN if n == k) == SEEDS for k in CHANGED)
    assert tuple(get_task(k).horizon for k in CHANGED) == (6000,7200)
    for name, seed, rng in PLAN:
        r = read(base.OUT/f'{name}_{seed}_v8/result.json')
        assert (r['task'],r['seed'],r['rng'],r['weights'],r['size']) == (
            name,seed,rng,SHA256,resolution(name))
    sources = dict(ref['sources'])
    for path in ['mc_rl/agent4_v11.py','mc_rl/agent4_v12.py','mc_rl/agent4_v13_vision.py','mc_rl/agent4_v13.py','mc_rl/agent4_v14_vision.py','mc_rl/agent4_v14.py','presentation/compare_v14.py']:
        sources[path] = file_sha(ROOT/path)
    return dict(weight=SHA256,updates=297,training=False,sample_moves=True,repeat=1,
                routes=dict(ROUTES),sizes={n:resolution(n) for n in CHANGED},seeds=list(SEEDS),
                baseline='controller_v13_297',schedule=[list(row) for row in PLAN],
                in_sample=True,sources=sources)


@torch.no_grad()
def episode(game,folder,name,seed,rng):
    agent=load_agent(name)
    size=resolution(name)
    task=get_task(name)
    tracker=TaskTracker(task)
    torch.manual_seed(rng)
    np.random.seed(rng)
    random.seed(rng)
    raw,env=game.reset(seed)
    view=AgentEnvView(env)
    assert view.action_repeat==1
    tag=f'{name} {seed} {ROUTES[name]}'
    public(raw,size)
    say('RESET_OK',tag,'rgb',size)
    tick=0
    done=early=False
    alive=True
    prev=None
    counts=Counter()
    frames={}
    peak=0
    strikes=0
    swaps=0
    held=None
    with gzip.open(folder/'trace.jsonl.gz','wt',encoding='utf8') as f:
        while True:
            alive=training_alive(raw,alive)
            final=done or not alive or tick>=task.horizon
            act=agent(raw,view,terminal=True) if final else agent(raw,view)
            rec=agent.last_transition
            if prev and prev['action']=='attack' and tick-prev['tick'] in (4,12):
                frames[tick]=raw['pov'].copy()
            if final or rec is not None:
                public(raw,size)
                st=snapshot(raw,agent.mem)
                st['alive']=float(alive)
                assert agent.mem.ticks==tick
                peak=max(peak,int(st['wooden_pickaxe']))
                frames[tick]=raw['pov'].copy()
                if prev is None:
                    assert tick==0 and not final
                    spawn=[st[k] for k in ('x','y','z')]
                    tracker.start(st,agent.mem)
                else:
                    dt=tick-prev['tick']
                    assert dt>0
                    _,events=tracker.update(st,prev['action'],dt,final=final)
                    if not final and task.stop_on_success and tracker.complete:
                        # A proposed next macro hasn't been sent to the game.
                        early=final=True
                        _,end_events=tracker.update(st,'noop',0,final=True)
                        events+=end_events
                    if events:say('EVENT',tag,tick,','.join(events),'score',tracker.score)
                    if prev['p0']=='equip_replacement' and st['hand']=='wooden_pickaxe':swaps+=1
                    prev.update(end=tick,score=tracker.score,events=events,
                                interrupted=agent.boundaries[-2].get('interrupted'),
                                sealed=agent.mem.sealed,depth=tracker.shaft_depth,
                                pos=[st[k] for k in ('x','y','z')])
                    for key in ('hand','meat','food','life','air','log','planks','stick','crafting_table',
                                'wooden_sword','wooden_pickaxe','coal','cobblestone','torch','sky','xp'):
                        prev[key]=st[key]
                    f.write(json.dumps(prev,default=float)+'\n')
                if final:break
                assert rec.tick==tick and rec.course[rec.action] and rec.effective[rec.action]
                macro=agent.pending
                counts[macro]+=1
                if rec.condition=='survival/hold_night' and held is None:held=tick
                if macro=='attack' and rec.condition=='hunting/strike':strikes+=1
                log=agent.boundaries[-1]
                prev=dict(tick=tick,action=macro,condition=rec.condition,pitch=st['pitch'],yaw=st['yaw'],
                          hand_before=st['hand'],life_before=st['life'],food_before=st['food'],
                          meat_before=st['meat'],picks_before=st['wooden_pickaxe'])
                for key in ('grid','fine','veto','p0','v5','gate','proposal','red_feedback','source','base_action','v12','v13','v14','proposed_v13','obstruction','decoy','wool_hint','visual_target','hit_age','drop_xy','loot_gain','kill_cue','live_xy','drop_kind'):
                    prev[key]=log.get(key)
            if act is None:raise RuntimeError('Missing nonterminal action')
            raw,done,t2,alive=game.step(act)
            if t2!=tick+1:raise RuntimeError('Non-unit tick')
            tick=t2
            if tick==1 or tick%500==0:
                say('PROGRESS',tag,f'tick={tick}/{task.horizon}',f'score={tracker.score}',
                    f'life={tracker.state["life"]}',f'logs={tracker.collected.get("log",0)}',
                    f'meat={tracker.collected.get("meat",0)}',f'ate={tracker.events.get("ate",0)}',
                    f'xp={prev.get("xp",st["xp"])}',
                    f'strikes={strikes}',
                    f'phase={prev.get("v14") or prev.get("v13") or prev.get("v12") or prev.get("v5") or prev["condition"]}')
    assert sum(counts.values())==agent.mem.decisions-int(early)
    np.savez_compressed(folder/'frames.npz',ticks=np.array(list(frames),int),pov=np.stack(list(frames.values())))
    result=dict(**tracker.summary(),version=ROUTES[name],arm='v14',seed=seed,rng=rng,weights=SHA256,
                repeat=1,size=size,ticks=tick,decisions=sum(counts.values()),counts=counts,
                spawn=spawn,alive=bool(alive),food=st['food'],life=st['life'],peak_picks=peak,
                swaps=swaps,strikes=strikes,first_hold=held,early_complete=early,
                seal_tick=tracker.done.get('sealed' if name=='shelter' else 'shelter'),
                frames_sha256=file_sha(folder/'frames.npz'),trace_sha256=file_sha(folder/'trace.jsonl.gz'))
    if name=='survive_day':
        result['alive_23800']=bool(alive and tick>=23800)
    return result



def summarize(results,out):
    data = io.StringIO()
    w = csv.writer(data,lineterminator='\n')
    w.writerow('task seed v8 v13 v14 delta_vs_v13 success ticks alive first_meat ate'.split())
    stats = {}
    lines = ['# V14 狩猎和进食实机复测','', f'完成 {len(results)}/{TOTAL} 局。冻结第 297 次更新，与 V13 已完成的同种子结果配对。','',
             '|任务|已测|V13 均分|V14 均分|均分变化|V13 成功|V14 成功|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for task in CHANGED:
        rows = [results[task,s] for s in SEEDS if (task,s) in results]
        before = []
        for r in rows:
            s = r['seed']
            b = read(base.OUT.parent/f'controller_v13_297/{task}_{s}_v13/result.json')
            old = read(base.OUT/f'{task}_{s}_v8/result.json')
            before.append(b)
            w.writerow([task,s,old['score'],b['score'],r['score'],r['score']-b['score'],r['success'],
                        r['ticks'],r['alive']]+[r['milestones'].get(k,'') for k in
                                            ('meat1','ate')])
        def avg(seq):
            return round(statistics.mean(r['score'] for r in seq),2) if seq else None
        a,b = avg(rows),avg(before)
        n = len(rows)
        delta = round(a-b,2) if n else None
        old = sum(r['success'] for r in before)
        new = sum(r['success'] for r in rows)
        stats[task] = dict(n=n,mean=a,baseline=b,change=delta,successes=new,v13_successes=old)
        lines.append('|'+'|'.join(str(q) if q is not None else '—' for q in
                                    (task,n,b,a,delta,old,new))+'|')
    write(out/'comparison.csv','\ufeff'+data.getvalue())
    write(out/'comparison.md','\n'.join(lines)+'\n')
    save(out/'status.json',dict(completed=len(results),total=TOTAL,training_updates=0,stats=stats,
                                results=list(results.values())))


def main():
    import msvcrt
    torch.set_num_threads(2)
    cfg=protocol()
    OUT.mkdir(exist_ok=True)
    with (OUT/'eval.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        path=OUT/'protocol.json'
        if path.exists():
            if json.loads(path.read_text(encoding='utf8'))!=cfg:raise RuntimeError('Changed protocol')
        else:save(path,cfg)
        results={}
        game=None
        try:
            for name,seed,rng in PLAN:
                folder=OUT/f'{name}_{seed}_v14'
                folder.mkdir(exist_ok=True)
                receipt=folder/'result.json'
                if receipt.exists():
                    r=json.loads(receipt.read_text(encoding='utf8'))
                    assert (r['task'],r['seed'],r['rng'],r['version'],r['weights'],r['size'])==(
                        name,seed,rng,ROUTES[name],SHA256,resolution(name))
                    for fn,key in [('trace.jsonl.gz','trace_sha256'),('frames.npz','frames_sha256')]:
                        assert file_sha(folder/fn)==r[key]
                    results[name,seed]=r
            summarize(results,OUT)
            say('VERIFIED',len(results),'of',TOTAL,'updates=297 training=False')
            for name,seed,rng in PLAN:
                if (name,seed) in results:continue
                if (OUT/'STOP').exists():
                    say('STOPPED',len(results),'/20')
                    return
                size=resolution(name)
                if game and game.size!=size:
                    game.close()
                    game=None
                folder=OUT/f'{name}_{seed}_v14'
                for attempt in range(3):
                    try:
                        if game is None:game=Client(OUT,size)
                        say('START',len(results)+1,'/20',name,seed,ROUTES[name],size)
                        row=episode(game,folder,name,seed,rng)
                        save(folder/'result.json',row)
                        break
                    except (EOFError,ConnectionError,OSError):
                        say('ENV_ERROR',traceback.format_exc())
                        if game:game.close()
                        game=None
                        if attempt==2:raise
                        time.sleep(6)
                results[name,seed]=row
                summarize(results,OUT)
                say('RESULT',len(results),'/20',name,seed,ROUTES[name],'score',row['score'],
                    'success',row['success'],'ticks',row['ticks'],'alive',row['alive'])
            say('FINISHED',len(results),'/20')
        finally:
            if game:game.close()


if __name__=='__main__':
    main()

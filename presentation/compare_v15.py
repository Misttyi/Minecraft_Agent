"""V15 Final, frozen 100-world evaluation. Run with python -u -m presentation.compare_v15."""
import csv
import gzip
import io
import json
import random
import statistics
from presentation import compare_v8 as reference
import time
import traceback
from collections import Counter

import numpy as np
import torch

from presentation.d14_run import Game, ROOT, file_sha, training_alive
from presentation.d14_matched import say, write, save
from mc_rl.agent4_v15 import ROUTES, WEIGHT, SHA256, resolution, load_agent
from mc_rl.features import snapshot
from mc_rl.tasks import TASK_NAMES, get_task, TaskTracker
from survive_day.constants import EVAL_SEEDS
from survive_day.eval import AgentEnvView

OUT=ROOT/'runs/dapg/d14_fixed87/controller_v15_297'
SEEDS=(11,23,47,83,149,211,307,401,503,607)
PLAN = tuple(reference.PLAN)
TOTAL = len(PLAN)
LABELS = reference.LABELS
Client, public = reference.Client, reference.public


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
                for key in ('grid','fine','veto','p0','v5','gate','proposal','red_feedback','source',
                            'base_action','v11','v12','v13','v14','proposed_v13','obstruction',
                            'decoy','wool_hint','visual_target','hit_age','drop_xy','loot_gain',
                            'kill_cue','live_xy','drop_kind'):
                    prev[key]=log.get(key)
            if act is None:raise RuntimeError('Missing nonterminal action')
            raw,done,t2,alive=game.step(act)
            if t2!=tick+1:raise RuntimeError('Non-unit tick')
            tick=t2
            if tick==1 or tick%500==0:
                say('PROGRESS',tag,f'tick={tick}/{task.horizon}',f'score={tracker.score}',
                    f'life={tracker.state["life"]}',f'logs={tracker.collected.get("log",0)}',
                    f'meat={tracker.collected.get("meat",0)}',f'ate={tracker.events.get("ate",0)}',
                    f'coal={tracker.collected.get("coal",0)}',f'placed={tracker.events.get("torch_placed",0)}',
                    f'sealed={agent.mem.sealed}',f'strikes={strikes}',
                    f'phase={prev.get("v14") or prev.get("v13") or prev.get("v12") or prev.get("v11") or prev.get("v5") or prev["condition"]}')
    assert sum(counts.values())==agent.mem.decisions-int(early)
    np.savez_compressed(folder/'frames.npz',ticks=np.array(list(frames),int),pov=np.stack(list(frames.values())))
    result=dict(**tracker.summary(),version=ROUTES[name],arm='v15',seed=seed,rng=rng,weights=SHA256,
                repeat=1,size=size,ticks=tick,decisions=sum(counts.values()),counts=counts,
                spawn=spawn,alive=bool(alive),food=st['food'],life=st['life'],peak_picks=peak,
                swaps=swaps,strikes=strikes,first_hold=held,early_complete=early,
                seal_tick=tracker.done.get('sealed' if name=='shelter' else 'shelter'),
                frames_sha256=file_sha(folder/'frames.npz'),trace_sha256=file_sha(folder/'trace.jsonl.gz'))
    if name=='survive_day':
        result['alive_23800']=bool(alive and tick>=23800)
    return result


def summarize(results,out):
    data=io.StringIO()
    w=csv.writer(data,lineterminator='\n')
    fields='task version seed score success ticks alive life food decisions peak_picks swaps strikes seal_tick'.split()
    w.writerow(fields+['meat','ate','coal','lights','alive_23800'])
    stats={}
    lines=['# V15 Final 十项专项复测','',
        f'已完成 {len(results)}/{TOTAL} 局。冻结第 297 次更新权重。只计本轮完整局。十个种子均已用于训练。','',
        '|任务|控制器|已测|均分|成功局|存活局|','|---|---|---:|---:|---:|---:|']
    for task,label in zip(ROUTES,LABELS):
        rows=[results[task,s] for s in SEEDS if (task,s) in results]
        for r in rows:
            w.writerow([r[k] for k in fields]+[r['collected'].get('meat',0),r['events'].get('ate',0),
                r['collected'].get('coal',0),r['events'].get('torch_placed',0),r.get('alive_23800','')])
        avg=round(statistics.mean(r['score'] for r in rows),2) if rows else None
        successes=sum(r['success'] for r in rows)
        n_alive=sum(r['alive'] for r in rows)
        stats[task]=dict(version=ROUTES[task],n=len(rows),mean=avg,successes=successes,alive=n_alive)
        lines.append('|'+ '|'.join(map(str,[label,ROUTES[task],len(rows),avg if rows else '—',
                                      successes if rows else '—',n_alive if rows else '—']))+'|')
    day = [r for (name,_),r in results.items() if name=='survive_day']
    if day:
        lines.extend(['', f"全天生存结算时仍存活且达到 23800 刻 {sum(r['alive_23800'] for r in day)}/{len(day)} 局。"])
    if len(results)==TOTAL:
        lines.extend(['', f"十项均分之和 {sum(v['mean'] for v in stats.values()):g}/1000，专项成功 {sum(v['successes'] for v in stats.values())}/100 局。"])
    write(out/'comparison.csv','\ufeff'+data.getvalue())
    write(out/'comparison.md','\n'.join(lines)+'\n')
    save(out/'status.json',dict(completed=len(results),total=TOTAL,training_updates=0,stats=stats,
                                results=list(results.values())))


def protocol():
    assert tuple(TASK_NAMES)==tuple(ROUTES) and tuple(EVAL_SEEDS)==SEEDS
    assert TOTAL==100 and len({(a,b) for a,b,_ in PLAN})==100
    assert file_sha(WEIGHT)==SHA256
    assert torch.load(WEIGHT,map_location='cpu',weights_only=True)['updates']==297
    assert all(tuple(s for t,s,_ in PLAN if t==task)==SEEDS for task in ROUTES)
    assert [resolution(t) for t,_,_ in PLAN]==[64]*70+[192]*30
    sources=['mc_rl/agent4_v15.py','presentation/compare_v15.py','mc_rl/agent4_v14.py',
             'mc_rl/agent4_v14_vision.py','mc_rl/agent4_v13.py','mc_rl/agent4_v13_vision.py',
             'mc_rl/agent4_v12.py','mc_rl/agent4_v11.py','mc_rl/agent4_v8.py','presentation/compare_v8.py','presentation/v8_game.py',
             'mc_rl/agent3_final.py','mc_rl/agent3_actions.py','mc_rl/agent4_shelter.py',
             'mc_rl/agent4_shelter_v2.py','mc_rl/agent4_shelter_v3.py','mc_rl/agent4_hunt_v4.py',
             'mc_rl/agent4_v5.py','mc_rl/agent4_v5_vision.py','mc_rl/agent4_v6.py',
             'mc_rl/tasks.py','mc_rl/features.py','mc_rl/macros.py','mc_rl/skill_agent.py',
             'presentation/d14_policy.py','presentation/d14_run.py']
    return dict(arm="v15",in_sample=True,weight=SHA256,updates=297,training=False,sample_moves=True,repeat=1,
                routes=dict(ROUTES),sizes={n:resolution(n) for n in ROUTES},seeds=list(SEEDS),
                schedule=[list(row) for row in PLAN],sources={f:file_sha(ROOT/f) for f in sources})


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
                folder=OUT/f'{name}_{seed}_v15'
                folder.mkdir(exist_ok=True)
                receipt=folder/'result.json'
                if receipt.exists():
                    r=json.loads(receipt.read_text(encoding='utf8'))
                    assert r["arm"]=="v15" and r["repeat"]==1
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
                    say('STOPPED',len(results),'/100')
                    return
                size=resolution(name)
                if game and game.size!=size:
                    game.close()
                    game=None
                folder=OUT/f'{name}_{seed}_v15'
                for attempt in range(3):
                    try:
                        if game is None:game=Client(OUT,size)
                        say('START',len(results)+1,'/100',name,seed,ROUTES[name],size)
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
                say('RESULT',len(results),'/100',name,seed,ROUTES[name],'score',row['score'],
                    'success',row['success'],'ticks',row['ticks'],'alive',row['alive'])
            say('FINISHED',len(results),'/100')
        finally:
            if game:game.close()


if __name__=='__main__':
    main()

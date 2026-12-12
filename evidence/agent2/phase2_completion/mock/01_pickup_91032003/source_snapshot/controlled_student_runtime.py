"""Frozen student in controlled real fixture; validation-only, never natural training data."""
import argparse,copy,gzip,hashlib,json,logging,math,signal,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
FROZEN=H.with_name('phase2_expert_repair')
sys.path.insert(0,str(FROZEN/'runtime_snapshot'))
import numpy as np
def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if hasattr(v,'__dict__'):return vars(v)
    raise TypeError(type(v).__name__)
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(d,default=serial,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    # Windows readers can briefly deny a DrvFS atomic rename. Preserve atomic
    # writes and retry a bounded interval; persistent failures still abort.
    for attempt in range(50):
        try:t.replace(p);break
        except PermissionError:
            if attempt==49:raise
            time.sleep(.02)
def append(p,d):
    with gzip.open(p,'at',encoding='utf8') as f:f.write(json.dumps(d,default=serial,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    r=json.loads((H/'registration.json').read_text(encoding='utf8'))
    assert r['status']=='authorized_by_user_complete_agent2_before_handoff'
    for n,s in r['source_hashes'].items():assert sha(H/n)==s,n
    for x in json.loads((FROZEN/'runtime_inputs.json').read_text()):assert sha(FROZEN/'runtime_snapshot'/x['path'])==x['sha256']
    from scripts.phase1_2_joint_eval import load_joint_agent
    return r,load_joint_agent()
def run(seed,mode,kind,fixture_case=None):
    reg,agent=check();assert seed in reg['seeds'][mode]
    import fcntl
    lock=(H/'active.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lp=H/('ledger.json' if kind=='minerl' else 'mock_ledger.json')
    ledger=json.loads(lp.read_text()) if lp.exists() else dict(started=time.time(),starts=0,macros=0,attempts=[])
    caps=reg['limits'];assert ledger['starts']<caps['starts'] and time.time()<ledger['started']+caps['wall_seconds']
    folder=H/('controlled_student' if kind=='minerl' else 'mock_student')/('%02d_%s_%s'%(ledger['starts']+1,mode,seed));folder.mkdir(parents=True,exist_ok=False)
    runtime_log=logging.FileHandler(str(folder/'runtime_debug.log'),encoding='utf8')
    runtime_log.setFormatter(logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s'))
    logging.getLogger('minerl').setLevel(logging.DEBUG);logging.getLogger('minerl').addHandler(runtime_log)
    write(folder/'registration.json',reg)
    for name in reg['source_hashes']:
        p=folder/'source_snapshot'/name;p.parent.mkdir(exist_ok=True);p.write_bytes((H/name).read_bytes())
    from evidence.agent2.phase2_expert_followup.typed_privileged import install
    from .expert import pickup,retreat,pickup_failure,retreat_failure,HOSTILES
    from .progress import stationary_inspection_exhausted
    from mc_rl.features import EpisodeMemory,snapshot,vectorize,pov_array
    from mc_rl.privileged import extract,make_privileged_env
    from mc_rl.macros import action_mask,MACRO_INDEX,expand
    from mc_rl.agents import merge_action,TRAIN_REPEAT
    from survive_day.eval import AgentEnvView
    install();mem=EpisodeMemory();agent.decision_limit=1000 if mode=='pickup' else 3000
    a=dict(seed=seed,mode=mode,fixture_case=fixture_case or mode,status='start_reserved',started=time.time(),macros=0,ticks=0,expert_macros=0,
        candidate_opportunities=0,folder=folder.relative_to(ROOT).as_posix())
    ledger['starts']+=1;ledger['attempts'].append(a);write(lp,ledger)
    env=None;raw=None;tick=0;done=False;expert=False;previous=None;history=[];frames=[];vectors=[];masks=[];ticks=[]
    start_state=None;safe_ticks=0;queue=[];fail=None
    def timeout(*args):raise TimeoutError('registered per-world/batch wall limit')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,min(1500,ledger['started']+caps['wall_seconds']-time.time()))
    def finish(row,after,end):
        row.update(state_after=after,tick_after=end,log_delta=after['log']-row['state_before']['log'],life_delta=after['life']-row['state_before']['life'])
        row['displacement']=math.hypot(after['x']-row['state_before']['x'],after['z']-row['state_before']['z'])
        append(folder/'completed.jsonl.gz',row)
        h={k:row[k] for k in ('action','log_delta','life_delta','displacement')}
        h.update(drop_visible=bool(row['query'].get('roi') and row['query'].get('kind')=='pickup'),
            unproductive_action=row['action'] in ('noop','sneak','back') or (row['action']=='chop' and not row['priv'].get('ray')))
        history.append(h);del history[:-8]
    try:
        if kind=='minerl':
            from .fixtures import make_fixture
            env=make_fixture(fixture_case or mode)
        else:
            from mc_rl.mock_env import MockSurviveEnv
            env=MockSurviveEnv(seed=seed,action_repeat=1,privileged=True)
        raw=env.reset();view=AgentEnvView(env);assert all(float(v)==0 for v in raw.get('inventory',{}).values())
        a['status']='running';write(lp,ledger)
        cap_ticks=2000 if kind=='minerl' else 384
        while not done and tick<cap_ticks:
            if ledger['macros']>=caps['macros'] and (expert or not agent.queue):a['stop']='macro_budget';break
            if not expert:
                n=len(agent.macros);action=agent(raw,view,tick=tick)
                if action is None:a['stop']='student_decision_limit';break
                if len(agent.macros)==n:
                    raw,_,done,info=env.step(action);tick=int(info['survival_steps']);continue
            mem.ticks=tick;mem.observe(snapshot(raw,mem));s=snapshot(raw,mem);priv=extract(raw) or {};pov=pov_array(raw)
            if previous is not None:finish(previous,s,tick);previous=None
            if expert:
                student=None;condition='goal:gathering' if mode=='pickup' else 'combat/retreat';mask=action_mask(s);vec=vectorize(s,agent.task_index);actual=False
            else:
                log=agent.boundaries[-1];student=log.get('action',agent.pending);condition=log.get('actual_condition')
                mask=np.asarray(log.get('effective_mask') or action_mask(s),bool);mi=agent.model_input;actual=mi is not None
                vec=np.asarray(mi['vec'],np.float32).copy() if actual else vectorize(snapshot(raw,agent.mem),agent.task_index)
                if actual:assert condition==mi['condition'] and np.array_equal(mask,mi['effective_mask'])
            q=pickup(s,priv,pov,mask,condition,expert) if mode=='pickup' else retreat(s,priv,pov,mask,expert) if tick>=0 else dict(action=None,reason='daylight_rollin',kind='retreat',target=None,roi=None)
            if q.get('typed_drops',0) or q.get('visible_hostiles',0):a['candidate_opportunities']+=1
            failure=None
            if not expert:
                failure=pickup_failure(student,q,s,priv,history) if mode=='pickup' else retreat_failure(student,q,s,history)
                if failure:
                    expert=True;start_state=dict(s);agent.queue.clear();a['takeover_tick']=tick;a['takeover_condition']=condition;a['first_failure']=failure
            chosen=q['action'] if expert else student
            if expert and (not chosen or a['expert_macros']>=48):
                write(folder/'terminal_query.json',dict(tick=tick,state=s,priv=priv,query=q))
                a['stop']='expert_abstained' if not chosen else 'bounded_expert_window';break
            if expert and mode=='night' and a['expert_macros']>=4 and stationary_inspection_exhausted(history,chosen):
                write(folder/'terminal_query.json',dict(tick=tick,state=s,priv=priv,query=q));a['stop']='four_expert_macros_no_displacement';break
            idx=a['macros'];frames.append(pov.copy());vectors.append(vec);masks.append(mask);ticks.append(tick)
            row=dict(index=idx,tick_before=tick,state_before=s,condition=condition,student_action=student,action=chosen,
                source='expert' if expert else 'frozen_CBC1.1_M1.2',actual_policy_input=actual,query=q,failure=failure,priv=priv,
                raw={k:raw.get(k) for k in ('life_stats','location_stats','inventory','equipped_items')},
                pre_sha256=hashlib.sha256(pov.tobytes()+vec.tobytes()).hexdigest(),eligibility='controlled_student_validation_only_never_natural_training')
            append(folder/'queries.jsonl.gz',row);previous=row
            a['macros']+=1;ledger['macros']+=1;a['ticks']=tick
            if expert:
                a['expert_macros']+=1;queue=list(agent._emit(expand(chosen,s,TRAIN_REPEAT),1));action=merge_action(env.action_space.no_op(),queue.pop(0))
            write(lp,ledger)
            raw,_,done,info=env.step(action);tick=int(info['survival_steps'])
            while expert and queue and not done:
                raw,_,done,info=env.step(merge_action(env.action_space.no_op(),queue.pop(0)));tick=int(info['survival_steps'])
            mem.last_macro=chosen
            if expert:
                post=snapshot(raw,mem)
                if mode=='pickup' and post['log']>start_state['log']:a['stop']='expert_pickup_inventory_gain';break
                if mode=='night':
                    ep=extract(raw) or {};near=min([math.hypot(e['dx'],e['dz']) for e in ep.get('entities',[]) if e['name'] in HOSTILES] or [99])
                    safe_ticks=safe_ticks+tick-row['tick_before'] if near>=8 and post['life']>=s['life'] else 0
                    a['safe_ticks']=safe_ticks
                    if safe_ticks>=96 and math.hypot(post['x']-start_state['x'],post['z']-start_state['z'])>=2 and post['life']>0:
                        a['stop']='separated_8_blocks_and_stable_96_ticks';break
        mem.ticks=tick;after=snapshot(raw,mem)
        if previous is not None:
            previous['interrupted']=bool(queue if expert else agent.queue);finish(previous,after,tick);previous=None
        write(folder/'terminal.json',dict(tick=tick,state=after,priv=extract(raw)))
        a.update(status='closed',ticks=tick,final=after,stop=a.get('stop','terminal' if done else 'tick_cap'))
    except BaseException as exc:
        a.update(status='error',error=repr(exc),traceback=traceback.format_exc(),ticks=tick)
        if raw is not None and previous is not None:
            previous['interrupted']=True;finish(previous,snapshot(raw,mem),tick)
        fail=exc
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        np.savez_compressed(folder/'pre.npz',pov=np.asarray(frames),vec=np.asarray(vectors),mask=np.asarray(masks),ticks=np.asarray(ticks))
        if raw is not None:frames.append(pov_array(raw));ticks.append(tick)
        np.savez_compressed(folder/'pov.npz',pov=np.asarray(frames),ticks=np.asarray(ticks))
        a['ended']=time.time();write(lp,ledger);write(folder/'receipt.json',a)
        if env is not None:
            try:env.close()
            except Exception as exc:write(folder/'cleanup_error.json',dict(error=repr(exc)))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close();print(json.dumps(a,default=serial),flush=True)
        logging.getLogger('minerl').removeHandler(runtime_log);runtime_log.close()
    if fail:raise fail
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=['pickup','night'],required=True);p.add_argument('--kind',choices=['minerl','mock'],default='minerl');p.add_argument('--fixture-case',choices=['pickup_archived']);a=p.parse_args();run(a.seed,a.mode,a.kind,a.fixture_case)

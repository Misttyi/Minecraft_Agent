"""Agent2-only, bounded validation: unchanged student roll-in then expert window.

Does not use or alter Agent3's DAgger collector, validation, selection or mixture.
Each macro boundary is saved BEFORE execution; interrupted dispatch retained.
"""
import argparse,hashlib,json,math,os,signal,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
FROZEN=H.with_name('phase2_expert_repair')
sys.path.insert(0,str(FROZEN/'runtime_snapshot'))
import numpy as np

def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if hasattr(v,'__dict__'):return vars(v)
    raise TypeError(type(v).__name__)
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,default=serial,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8');tmp.replace(path)
def append(path,row):
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,default=serial,allow_nan=False)+'\n');f.flush()
def verify_inputs():
    r=json.loads((H/'registration.json').read_text(encoding='utf8'))
    assert r['status']=='confirmed_by_user_task_and_budget_waiver'
    for name,digest in r['source_hashes'].items():assert hashlib.sha256((H/name).read_bytes()).hexdigest()==digest,name
    for x in json.loads((FROZEN/'runtime_inputs.json').read_text()):
        assert hashlib.sha256((FROZEN/'runtime_snapshot'/x['path']).read_bytes()).hexdigest()==x['sha256']
    return r
def check():
    verify_inputs()
    from scripts.phase1_2_joint_eval import load_joint_agent
    from survive_day.survive_specs import require_java8
    from importlib.metadata import version
    agent=load_joint_agent();require_java8()
    assert version('minerl')=='0.4.4'
    print('CHECK_OK frozen CBC1.1+M1.2 loaded; no environment created',flush=True)
    write(H/'runtime_check.json',dict(status='passed',minerl=version('minerl'),new_starts=0,student='CBC1.1+M1.2'))

def run(seed,kind='minerl'):
    reg=verify_inputs();assert seed in reg['seeds']
    import fcntl
    lock=(H/'active.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger_path=H/('ledger.json' if kind=='minerl' else 'mock_ledger.json')
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(started=time.time(),starts=0,macros=0,attempts=[])
    caps=reg['batch_limits'];assert ledger['starts']<caps['starts']
    assert time.time()-ledger['started']<caps['wall_seconds']
    folder=H/('real' if kind=='minerl' else 'mock')/('%02d_%s'%(ledger['starts']+1,seed))
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'registration.json',reg)
    for name in reg['source_hashes']:
        dest=folder/'source_snapshot'/name;dest.parent.mkdir(exist_ok=True)
        dest.write_bytes((H/name).read_bytes())
    from scripts.phase1_2_joint_eval import load_joint_agent
    from mc_rl.features import EpisodeMemory,snapshot,vectorize,pov_array
    from mc_rl.macros import MACROS,MACRO_INDEX,expand,action_mask
    from mc_rl.agents import merge_action,TRAIN_REPEAT
    from mc_rl.privileged import extract,make_privileged_env
    from survive_day.eval import AgentEnvView
    from .typed_privileged import install
    from .corrections import CorrectionExpert
    from evidence.agent2.phase0_v2_supplement.controller import SupplementTeacher
    from mc_rl.tasks import get_task,TaskTracker
    agent=load_joint_agent();agent.decision_limit=600
    install();ex=CorrectionExpert();mem=EpisodeMemory()
    legacy=SupplementTeacher(seed);legacy.reset(get_task('survive_day'));tracker=TaskTracker(get_task('survive_day'))
    attempt=dict(seed=seed,status='start_reserved',started=time.time(),macros=0,ticks=0,corrections=0,folder=str(folder.relative_to(ROOT)))
    ledger['starts']+=1;ledger['attempts'].append(attempt);write(ledger_path,ledger)
    env=None;tick=0;frames=[];frame_ticks=[];expert_mode=False;expert_macros=0;previous_states=[];previous=None
    pending=None;own_queue=[];done=False;expert_start_log=None
    deadline=min(ledger['started']+caps['wall_seconds'],time.time()+1700)
    def timeout(*args):raise TimeoutError('registered validation wall limit')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,max(.1,deadline-time.time()))
    try:
        if kind=='minerl':env=make_privileged_env(seed,action_repeat=1,strip_reward=True,resolution=(64,64))
        else:
            from mc_rl.mock_env import MockSurviveEnv
            env=MockSurviveEnv(seed=seed,action_repeat=1,privileged=True)
        view=AgentEnvView(env);raw=env.reset()
        assert raw['pov'].shape==(64,64,3)
        assert all(float(v)==0 for v in raw.get('inventory',{}).values()),'nonempty initial inventory'
        attempt['status']='running';write(ledger_path,ledger)
        while tick<(6000 if kind=='minerl' else 600) and not done:
            capped=attempt['macros']>=(600 if kind=='minerl' else 48) or ledger['macros']>=caps['macros']
            if capped and (expert_mode or not agent.queue):break
            if expert_mode and own_queue:
                action=own_queue.pop(0)
            elif not expert_mode:
                n=len(agent.macros);action=agent(raw,view,tick=tick)
                if action is None:break
                boundary=len(agent.macros)>n
                if not boundary:
                    raw,_,done,info=env.step(action);tick=int(info['survival_steps']);continue
            else:action=None
            # This point is a real macro PRE-state, before any proposed action.
            mem.ticks=tick;s0=snapshot(raw,mem);mem.observe(s0);s=snapshot(raw,mem);priv=extract(raw)
            if previous is not None:
                if tracker.state is not None:tracker.update(s,previous['action'],tick-previous['tick_before'],privileged=priv)
                previous.update(tick_after=tick,state_after=s,log_delta=s['log']-previous['state_before']['log'])
                append(folder/'completed.jsonl',previous);previous=None
            pov=pov_array(raw);mask=action_mask(s)
            if not expert_mode:
                log=agent.boundaries[-1];condition=log.get('actual_condition');student=log.get('action',agent.pending)
                effective=np.asarray(log.get('effective_mask') or mask,dtype=bool)
                actual_input=getattr(agent,'model_input',None)
                # Capture before changing expert_mode. The first intervention
                # still labels the student's ACTUAL input, never our memory.
                student_vector=None if actual_input is None else np.asarray(actual_input['vec'],dtype=np.float32).copy()
                if actual_input is not None:
                    assert actual_input['condition']==condition
                    assert np.array_equal(effective,actual_input['effective_mask'])
            else:condition='goal:gathering';student=None;effective=mask;student_vector=None
            candidate=ex.query(s,priv,pov,effective,condition,diagnostic_continuation=expert_mode)
            # A disagreement alone is not a failure. Use a precise pre-action
            # predicate: air-chop despite visible reachable target, or a turn
            # whose known yaw change increases target error.
            failure=None
            if candidate['action'] and student and candidate['action']!=student:
                ray=(priv or {}).get('ray') or {}
                # Encoded "air" can be a HIT on tallgrass/flowers. Chopping may
                # clear those and then reach wood during the same 48-tick macro.
                # Only absence of a ray hit proves stationary air chopping here.
                if student=='chop' and not ray:failure='student_chop_no_ray_hit'
                turns={'turn_left':-15,'turn_right':15,'turn_left_big':-60,'turn_right_big':60}
                if student in turns:
                    from evidence.agent2.phase0_v2_supplement.controller import target_angles,wrap
                    yaw=target_angles(*candidate['target'])[0];error=wrap(yaw-s['yaw'])
                    if abs(wrap(error-turns[student]))>abs(error)+5:failure='student_turn_increases_current_visible_candidate_error'
            if failure and not expert_mode:
                expert_mode=True;expert_start_log=s['log'];agent.queue.clear()
            chosen=candidate['action'] if expert_mode else student
            if expert_mode and (not chosen or expert_macros>=48):
                write(folder/'terminal_query.json',dict(tick=tick,state=s,priv=priv,candidate=candidate,condition=condition))
                np.savez_compressed(folder/'terminal_query.npz',pov=pov,vec=vectorize(s,agent.task_index),mask=effective)
                attempt['stop']='expert_abstained' if not chosen else 'bounded_expert_window';break
            if chosen is None:chosen=agent.pending
            idx=attempt['macros'];frames.append(pov.copy());frame_ticks.append(tick)
            vector=vectorize(s,agent.task_index)
            if student_vector is not None:vector=student_vector
            np.savez_compressed(folder/('pre_%06d.npz'%idx),pov=pov,vec=vector,mask=effective)
            # Diagnostics contain full privilege and public raw fields at every
            # boundary, including rejected candidates; no missing-query repeat.
            legacy.mem=mem
            if tracker.state is None:tracker.start(s,mem)
            shadow=legacy.act(s,priv,mem,tracker)
            row=dict(index=idx,tick_before=tick,state_before=s,condition=condition,student_action=student,
                action=chosen,source='expert' if expert_mode else 'frozen_CBC1.1_M1.2',
                candidate=candidate,failure_predicate=failure,legacy_action=shadow,legacy_intent=legacy.intent,
                priv=priv,raw={k:raw.get(k) for k in ('life_stats','location_stats','inventory','equipped_items')},
                pre_sha256=hashlib.sha256(pov.tobytes()+vector.tobytes()).hexdigest(),
                vector_provenance='actual_frozen_policy_input' if student_vector is not None else 'diagnostic_memory_projection',
                eligibility='diagnostic_pending_visual_and_effect_review')
            append(folder/'boundaries.jsonl',row);previous=row
            ledger['macros']+=1;attempt['macros']+=1;attempt['ticks']=tick
            if expert_mode:
                expert_macros+=1;attempt['corrections']=expert_macros
                own_queue=list(agent._emit(expand(chosen,s,TRAIN_REPEAT),1))
                action=merge_action(env.action_space.no_op(),own_queue.pop(0))
            write(ledger_path,ledger)
            # Finish a whole expert macro before collecting another pre-state.
            raw,_,done,info=env.step(action);tick=int(info['survival_steps'])
            while expert_mode and own_queue and not done:
                raw,_,done,info=env.step(merge_action(env.action_space.no_op(),own_queue.pop(0)));tick=int(info['survival_steps'])
            mem.last_macro=chosen
            if expert_mode and snapshot(raw,mem)['log']>expert_start_log:
                attempt['stop']='expert_log_gain';break
        mem.ticks=tick;after=snapshot(raw,mem)
        write(folder/'terminal.json',dict(tick=tick,state=after,priv=extract(raw),
            raw={k:raw.get(k) for k in ('life_stats','location_stats','inventory','equipped_items')}))
        if previous is not None:
            previous.update(tick_after=tick,state_after=after,log_delta=after['log']-previous['state_before']['log'],
                interrupted=bool(own_queue if expert_mode else agent.queue));append(folder/'completed.jsonl',previous)
        frames.append(pov_array(raw));frame_ticks.append(tick)
        attempt.update(status='closed',ticks=tick,final=after,stop=attempt.get('stop','terminal' if done else 'tick_or_macro_cap'))
    except BaseException as exc:
        attempt.update(status='error',ticks=tick,error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        np.savez_compressed(folder/'pov.npz',pov=np.asarray(frames),ticks=np.asarray(frame_ticks))
        attempt['ended']=time.time();write(ledger_path,ledger);write(folder/'receipt.json',attempt)
        if env is not None:
            try:env.close()
            except Exception as exc:append(folder/'cleanup.jsonl',dict(error=repr(exc)))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        print(json.dumps(attempt,default=serial),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');parser.add_argument('--seed',type=int);parser.add_argument('--kind',default='minerl',choices=['minerl','mock']);args=parser.parse_args()
    check() if args.check else run(args.seed,args.kind)

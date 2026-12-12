"""Real controlled verification, with raw observations and bounded execution."""
import argparse,hashlib,json,math,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
FROZEN=H.with_name('phase2_expert_repair')/'runtime_snapshot'
sys.path.insert(0,str(FROZEN))
import numpy as np
from evidence.agent2.phase2_pickup_retreat.runtime import write,append
def run(case):
    import fcntl,signal
    from evidence.agent2.phase2_expert_followup.typed_privileged import install
    from scripts.phase1_2_joint_eval import load_joint_agent
    from mc_rl.features import EpisodeMemory,snapshot,pov_array,vectorize
    from mc_rl.privileged import extract
    from mc_rl.macros import action_mask,MACRO_INDEX,expand
    from mc_rl.agents import TRAIN_REPEAT,merge_action
    from survive_day.eval import AgentEnvView
    from .expert import pickup,retreat,HOSTILES
    from .fixtures import make_fixture
    reg=json.loads((H/'registration.json').read_text());lp=H/'ledger.json'
    lock=(H/'active.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger=json.loads(lp.read_text()) if lp.exists() else dict(started=time.time(),starts=0,macros=0,attempts=[])
    assert ledger['starts']<reg['limits']['starts']
    folder=H/'controlled'/('%02d_%s'%(ledger['starts']+1,case));folder.mkdir(parents=True,exist_ok=False)
    a=dict(case=case,source='controlled_real_fixture_validation_only',started=time.time(),status='reserved',macros=0,ticks=0)
    ledger['starts']+=1;ledger['attempts'].append(a);write(lp,ledger);write(folder/'registration.json',reg)
    for p in H.glob('*.py'):
        dst=folder/'source_snapshot'/p.name;dst.parent.mkdir(exist_ok=True);dst.write_bytes(p.read_bytes())
    install();agent=load_joint_agent();mem=EpisodeMemory();env=None;frames=[];vectors=[];masks=[];ticks=[];safe=0
    def timeout(*args):raise TimeoutError('controlled fixture 600second limit')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
    try:
        env=make_fixture(case);raw=env.reset();view=AgentEnvView(env);start=snapshot(raw,mem)
        for i in range(96):
            mem.ticks=a['ticks'];mem.observe(snapshot(raw,mem));s=snapshot(raw,mem);p=extract(raw);pov=pov_array(raw);mask=action_mask(s)
            q=pickup(s,p,pov,mask,'goal:gathering',i>0) if case=='pickup' else retreat(s,p,pov,mask,i>0)
            # Query frozen student for comparison. This synthetic environment
            # is explicitly excluded from natural student correction counts.
            student=None
            if i==0:
                agent(raw,view,tick=0);student=agent.pending
            chosen=q['action']
            if not chosen:a.update(stop='expert_abstained',terminal_query=q);break
            assert mask[MACRO_INDEX[chosen]]
            frames.append(pov.copy());vectors.append(vectorize(s,agent.task_index));masks.append(mask);ticks.append(a['ticks'])
            row=dict(index=i,tick_before=a['ticks'],state_before=s,priv=p,query=q,action=chosen,student_proposal=student,
                provenance='controlled_fixture_expert_validation_not_training',pre_sha256=hashlib.sha256(pov.tobytes()).hexdigest())
            a['macros']+=1;ledger['macros']+=1;assert ledger['macros']<=reg['limits']['macros'];write(lp,ledger)
            for act in agent._emit(expand(chosen,s,TRAIN_REPEAT),1):
                raw,_,done,info=env.step(merge_action(env.action_space.no_op(),act));a['ticks']=int(info['survival_steps'])
                if done:break
            mem.ticks=a['ticks'];post=snapshot(raw,mem);row.update(tick_after=a['ticks'],state_after=post)
            append(folder/'steps.jsonl.gz',row)
            near=min([math.hypot(e['dx'],e['dz']) for e in (extract(raw) or {}).get('entities',[]) if e['name'] in HOSTILES] or [99])
            safe=safe+a['ticks']-row['tick_before'] if near>=8 and post['life']>=s['life'] else 0
            if case=='pickup' and post['log']>start['log']:a['stop']='log_inventory_gain';break
            if case.startswith('night') and safe>=96 and math.hypot(post['x']-start['x'],post['z']-start['z'])>=2:a['stop']='separated_and_stable';break
            if done:a['stop']='environment_terminal';break
        a.update(status='closed',stop=a.get('stop','macro_cap'),final=snapshot(raw,mem),safe_ticks=safe)
        frames.append(pov_array(raw));ticks.append(a['ticks'])
    except BaseException as e:a.update(status='error',error=repr(e),traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
        np.savez_compressed(folder/'observations.npz',pov=np.asarray(frames),vec=np.asarray(vectors),mask=np.asarray(masks),ticks=np.asarray(ticks))
        a['ended']=time.time();write(folder/'receipt.json',a);write(lp,ledger)
        if env is not None:env.close()
        lock.close();print(json.dumps(a),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=['pickup','night','night_obstacle']);run(p.parse_args().case)

"""Offline regression and interface checks only. No MineRL launches."""
from collections import Counter
import math

import numpy as np
import torch
from mc_rl.agent3_final import load_agent, opening, Shelter, Target, Feedback, ROOT
from mc_rl.agent3_actions import distribution
from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.tasks import TASK_NAMES
from mc_rl.phase2_dagger.evaluate import write_json
from scripts.dagger14_diagnosis import traces, TOOLS, DAY, attempts, exits, seal
from survive_day.eval import AgentEnvView


def replay(limits):
    data = dict(traces())
    cases = data[TOOLS]
    before = list(attempts(cases))
    assert len(before)==16 and all(x["duration"]==96 for x in before)
    starts = [x for x in cases if x["grid"] and x["macro"]=="chop"]
    replayed = {}
    for match in (False,True):
        actions = [opening(x["grid"],x["pitch"],match) for x in starts]
        assert all(a==x["grid"][3] for a,x in zip(actions,starts)
                   if x["grid"][3]!="chop")
        replayed[str(match)] = dict(Counter(actions))
    assert replayed["False"]["chop"] == 1
    assert opening([1,0,0,"chop",.5,0,1],0,True)=="chop"
    windows = [x for rows in data.values() for x in exits(rows)]
    assert len(windows)==112 and sum(x["moved"] for x in windows)==82
    assert sum(x["gain"] for x in windows)==9
    resumed = 0
    # Replay public positions at each surface escape without predicting gains.
    from collections import deque
    from scripts.dagger14_diagnosis import prefix
    for history in data.values():
        for i in range(len(history)-10):
            if not prefix(history[i],history[i+1]):
                continue
            guard=Feedback()
            guard.origin=history[i]["pos"]
            guard.recovery=deque(["forward_jump"]*9)
            for prev in history[i:i+9]:
                inv=prev["inventory"]
                s=dict(inv,pos=prev["pos"],yaw=0,pitch=prev["pitch"])
                if guard.step(s,prev["macro"],0) is None:break
            resumed+=guard.reopened
    assert 0<resumed<=112
    day = data[DAY]
    old = seal(day)
    h = Shelter()
    def state(row):
        return dict(pos=tuple(row["pos"]),pitch=row["pitch"],sky=row["sky"])
    first = next(i for i,x in enumerate(day) if x["macro"]=="seal_above")
    # Use real pre-action coordinates, not the first quarry's global height.
    for prev,row in zip(day[:first],day[1:first]):
        s=state(prev)
        h.observe(s,prev["macro"],False,0)
        if row["macro"]=="dig_down":
            h.digging(s)
    end=state(day[first-1])
    h.observe(end,"chop",False,0)
    initial=h.choose(end,True,day[first]["start"],limits)
    assert initial[0]!="seal_above"
    # Force exactly the same failed site/feedback for the entire old loop.
    h=Shelter()
    x,y,z=end["pos"]
    h.m.shaft=(x,y+3,z)
    seq=[h.choose(end,True,q["start"],limits)[0] for q in day[first:]]
    assert seq[:5]==["seal_above"]*2+["sneak"]+["seal_above"]*2
    assert seq.count("seal_above")==4 and h.finished and all(a=="sneak" for a in seq[13:])
    h=Shelter()
    h.m.shaft=(x,y+3,z)
    h.observe(end,"seal_above",True,1)
    assert h.choose(end,True,0,limits)[1]=="survival/hold_night"
    # Earlier candidate wrongly skipped a valid local shaft after a second dig.
    h=Shelter()
    h.digging(dict(end,pos=(0.,64.177,0.)))
    local=dict(end,pos=(.5,63.,0.))
    h.observe(local,"dig_down",False,0)
    h.digging(local)
    bottom=dict(end,pos=(.25,60.,0.))
    h.observe(bottom,"dig_down",False,0)
    assert h.choose(bottom,True,288,limits)[0]=="seal_above" and h.local_rechecks==1
    h.observe(dict(end,pos=(32.,60.,0.)),"forward",False,0)
    assert h.m.shaft is None
    t=Target()
    p=np.full((64,64,3),80,np.uint8)
    sample=dict(end,yaw=0)
    for tick in (8,16):t.observe(p,sample,tick,[3,0,0,"chop",1,0])
    assert t.confirmed
    t.observe(255-p,sample,24,[3,0,0,"chop",1,0])
    assert not t.confirmed
    return dict(wood_openings=replayed,historical_exits=len(windows),earlier_sensing=resumed,
                old=old,first_divergence=initial,blocked_site_seals=seq.count("seal_above"))


def interface(sample):
    torch.manual_seed(3742)
    agent=load_agent("wood",sample_moves=sample)
    env=MockSurviveEnv(seed=502,action_repeat=8,privileged=False)
    try:
        obs=env.reset()
        view=AgentEnvView(env)
        tick=0
        calls=eligible=changed=0
        held=[]
        for i in range(80):
            cmd=agent(obs,view,tick=tick)
            step=agent.last_transition
            if step is not None:
                calls+=1
                idx=step.action
                assert step.boundary==len(agent.macros)-1 and agent.macros[-1]==MACROS[idx]
                assert step.support[idx] and step.effective[idx] and step.course[idx]
                assert not (step.support&~(step.course&step.effective)).any()
                assert step.vec.shape==(67,) and step.pov.shape==(64,64,3)
                assert step.probabilities.shape==(33,) and abs(float(step.probabilities.sum())-1)<1e-5
                if step.actor_eligible:
                    eligible+=1
                    held.append(step)
                    changed+=int(idx!=step.proposed)
                else:
                    assert step.old_logp==0 and step.probabilities[idx]==1.
            obs,_,done,info=env.step(cmd)
            tick=int(info["survival_steps"])
            if done:break
        assert calls==len(agent.macros)>0
        if sample:
            assert eligible>0
            for rec in held:
                dist=distribution(agent.actor,rec)
                logp=dist.log_prob(torch.tensor(rec.action))
                assert logp.requires_grad and abs(float(logp.detach())-rec.old_logp)<1e-5
                assert torch.allclose(dist.probs.detach(),rec.probabilities,atol=1e-6)
            assert not agent.temporal.training and agent.actor is not agent.temporal
        else:
            assert eligible==0
        agent.reset()
        assert not agent.frames and not agent.macros and agent.last_transition is None
        assert agent.target.previous is None and agent.hut.m.shaft is None and not agent.finish
        return dict(boundaries=calls,eligible=eligible,different_from_proposal=changed)
    finally:
        env.close()


def main():
    for task in TASK_NAMES:
        agent=load_agent(task)
        assert agent.task==task
    # Continuation ignores low contact while pickup or danger cancels it.
    agent=load_agent("wood")
    agent.pending="chop"
    agent.finish=True
    obs=dict(pov=np.zeros((64,64,3),np.uint8),mask=np.ones(33,bool))
    s=dict(pos=(1,64,1),pitch=0,yaw=0,x=1,y=64,z=1,log=0,coal=0,meat=0)
    assert agent.wood(s,obs,{})[0]=="chop" and not agent.finish
    from mc_rl.survival_manager import Decision
    agent.reset()
    agent.mem.ticks=608
    agent.boundaries=[dict(tick=600,requested=Decision("recovery","restore_air","air_recover"))]
    assert agent.shelter(s,obs)==("forward_jump","recovery/leave_water")
    agent.mem.ticks=728
    assert agent.shelter(s,obs)[0]=="dig_down"
    checks=dict(loads=list(TASK_NAMES),replays=replay(agent.routes["manager"]),
                deterministic=interface(False),sampling=interface(True))
    ROOT.mkdir(exist_ok=True)
    write_json(ROOT/"tests.json",checks)
    print(checks)


if __name__=="__main__":
    main()

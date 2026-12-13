"""DAgger1.4 closed-loop skill dispatch. No teacher, private state or seed."""
from collections import deque
import math

import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.dagger14_memory import describe,encoder,pose,Temporal,WINDOW
from mc_rl.phase32_final import FieldAgent
from mc_rl.phase31 import U,V
from mc_rl.phase32 import ROOT32,file_sha
from mc_rl.macros import MACROS,MACRO_INDEX
from mc_rl.skill_bc import route_mask
from scripts.dagger12_eval import load_dagger12

ROOT14=ROOT32.parent/"dagger14"
SHA="10e73914fbe0de71da8afb394693df231032ec004538c1fe7346b6a4bd19228f"


def wrap(a):
    return (a+180)%360-180


class Progress:
    """Movement within one patch cannot erase repeated failed interactions."""
    def __init__(self):
        self.history=deque(maxlen=32)
        self.recovery=deque()
        self.failures=0
        self.stock=None

    def step(self,s,previous,route):
        stock=(s["log"],s["meat"],s["coal"])
        gained=self.stock is not None and any(a>b for a,b in zip(stock,self.stock))
        self.stock=stock
        if gained:
            self.history.clear()
            self.recovery.clear()
            self.failures=0
        p=s["pos"]
        if self.recovery:
            return self.recovery.popleft()
        here=[h for h in self.history if math.dist(h[0],p)<3.5 and h[1]==route]
        repeat=sum(math.dist(h[0],p)<.45 and abs(wrap(h[2]-s["yaw"]))<6 and
                   abs(h[3]-s["pitch"])<6 for h in here)
        hits=sum(h[4] in ("chop","attack") for h in here)
        self.history.append((p,route,s["yaw"],s["pitch"],previous))
        if route==0 and previous=="chop" and hits<6:return None
        if repeat>=3 or len(here)>=22 or (hits>=6 and len(here)>=9):
            self.history.clear()
            self.failures+=1
            # A change of view alone does not end a failed encounter.
            turn="turn_right_big" if self.failures%2 else "turn_left_big"
            if route==2:
                self.recovery.extend([turn,"chop","look_down","look_down","chop","forward"])
            else:
                self.recovery.extend(["back",turn,turn]+["forward_jump"]*3+["sprint_jump"]*3)
            return "look_level"
        return None


class Agent14(FieldAgent):
    def reset(self):
        super().reset()
        self.frames=deque(maxlen=WINDOW)
        self.guard=Progress()
        self.trace=None
        self.lock=None
        self.visits=0
        self.aborts=0
        self.lost=0

    def _choose_phase1(self,d,obs,s,log):
        if d.skill_id=="combat" or d.phase_id in ("restore_air","leave_water") or s["air"]<290:
            self.frames.clear()
            self.guard.recovery.clear()
            self.lock=None
        return super()._choose_phase1(d,obs,s,log)

    @torch.inference_mode()
    def enter(self,s,obs,log,route):
        if self.frames and (self.frames[-1][0]+1!=self.mem.decisions or self.frames[-1][1]!=route):
            self.frames.clear()
            self.lock=None
            self.guard.recovery.clear()
        fields,acts,hits=describe(self.spatial,torch.from_numpy(obs["pov"].copy())[None])
        self.frames.append((self.mem.decisions,route,fields[0,route],acts[0,route],hits[0],
                            torch.tensor(pose(s),dtype=torch.float32),MACRO_INDEX.get(self.pending,0)))
        action=self.guard.step(s,self.pending,route)
        if action:
            if action=="look_level":
                self.aborts+=1
                self.lock=None
                self.finish=False
                self.exit_plan.clear()
                self.reorient.clear()
                self.focus=self.budget=self.misses=self.turns_at_target=0
                self.hit_time=-1000
                self.excavated=self.loose=self.mine_stage=0
            log["grid"]=[0.,0.,0.,action,0.,route,0.,len(self.frames),"escape"]
            # Keep controller decisions separate from actual model calls.
            log["feedback"]=log.pop("grid")
            return action,"gathering/harvest" if route==2 else "goal:navigation"
        self.trace=None
        self.state14=s
        return None

    @torch.inference_mode()
    def infer(self,obs,log,route):
        if self.trace is not None:return self.trace
        assert self.frames[-1][1]==route
        self.visits+=1
        n=len(self.frames)
        seq=[self.frames[0]]*(WINDOW-n)+list(self.frames)
        maps,acts,hits,poses=[torch.stack([r[k] for r in seq])[None] for k in range(2,6)]
        prev=torch.tensor([[r[6] for r in seq]])
        valid=torch.arange(WINDOW)[None]>=WINDOW-n
        logits,adjusted,contact=self.temporal(maps,acts,hits,poses,prev,valid,torch.tensor([route]))
        # Preserve the stronger per-frame spatial model for small targets.
        raw=maps[0,-1]
        q=raw if route==1 else .75*raw+.25*adjusted[0]
        if route!=1:q=F.avg_pool2d(q[None,None],3,1,1,count_include_pad=False)[0,0]
        score=q.numpy()
        mask=route_mask("goal:hunting" if route==1 else "goal:gathering",obs["mask"],self.routes)
        action=MACROS[int(logits[0].masked_fill(~torch.from_numpy(mask),-1e6).argmax())]
        ranked=score-(.02 if route==1 else .075)*(np.abs(U)+np.abs(V))
        s=self.state14
        t=self.mem.ticks
        assoc=False
        if self.lock:
            yaw,pitch,position,when=self.lock
            dyaw=wrap(yaw-s["yaw"])
            dp=pitch-s["pitch"]
            if t-when<=48 and math.dist(position,s["pos"])<2.6 and max(abs(dyaw),abs(dp))<64:
                dx,dy=[7.46*math.tan(math.radians(a)) for a in (dyaw,dp)]
                dist=(U-dx)**2+(V-dy)**2
                ranked=ranked+1.4*np.exp(-dist/12)
                assoc=True
        iy,ix=np.unravel_index(ranked.argmax(),score.shape)
        x,y=float(U[iy,ix]),float(V[iy,ix])
        val=float(score[iy,ix])
        mid=float(score[15:17,15:17].mean())
        if val>(2.85 if route==1 else 1.2):
            self.lock=(s["yaw"]+math.degrees(math.atan(x/7.46)),
                       s["pitch"]+math.degrees(math.atan(y/7.46)),s["pos"],t)
        elif assoc and t-when<=24 and route==1 and val<1.5 and self.pending!="attack":
            # One short reorientation is allowed on lost contact. Never
            # fabricate an attack from the extrapolated bearing.
            self.lost+=1
            self.lock=None
            if abs(dx)>1 or abs(dy)>1:
                self.reorient=["turn_right" if dx>0 else "turn_left"] if abs(dx)>=abs(dy) else [
                    "look_down" if dy>0 else "look_up"]
        log["grid"]=[round(val,3),x,y,action,round(mid,3),route,round(float(contact),3),n,int(assoc)]
        if route==0 and float(contact)>0 and mid>-.9 and val>.25:
            mid=max(mid,.2)
            val=max(val,.8)
        self.trace=(val,x,y,action,mid)
        return self.trace

    def aim(self,s,obs,log):
        val,x,y,a,mid=self.infer(obs,log,0)
        if abs(x)<=2.5 and ((self.pending=="turn_right" and x<0) or
                            (self.pending=="turn_left" and x>0)):
            x=0.
        return val,x,y,a,mid

    def wood(self,s,obs,log):
        return self.enter(s,obs,log,0) or super().wood(s,obs,log)

    def quarry(self,s,obs,log):
        return self.enter(s,obs,log,2) or super().quarry(s,obs,log)

    def hunt(self,s,obs,log):
        fallback=self.enter(s,obs,log,1)
        if fallback:return fallback
        val,x,y,a,mid=self.infer(obs,log,1)
        if val>2.85 and abs(x)<=2.5 and abs(y)<=2.5:
            if self.pending=="attack" and self._same_macro>=2:
                self.hit_time=-1000
                return "forward","hunting/pickup"
            if a in ("forward","forward_jump") and mid<3.25:
                return a,"hunting/approach"
            if a=="attack" and mid>1.45 and abs(x)<=1.5 and abs(y)<=1.5:
                self.hit_time=self.mem.ticks
                return a,"hunting/strike"
        return super().hunt(s,obs,log)


def load_dagger14(task="survive_day"):
    from mc_rl.tasks import TASK_NAMES
    if task not in TASK_NAMES:raise ValueError(task)
    path=ROOT14/"bc.pt"
    if file_sha(path)!=SHA:raise ValueError("DAgger1.4 fingerprint mismatch")
    base=load_dagger12()
    agent=Agent14(base.policy,task=task,dispatch=base.dispatch,routes=base.routes)
    agent.spatial=encoder()
    agent.temporal=Temporal()
    agent.temporal.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    agent.temporal.eval()
    agent.decision_limit=4000
    return agent

"""Single spatial BC checkpoint plus the frozen DAgger1.2 safety policy."""
import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.phase32 import Harvest, ROOT32, file_sha
from mc_rl.phase31 import U,V
from mc_rl.phase32_bc import ContactBC
from mc_rl.macros import MACROS
from mc_rl.skill_bc import route_mask
from scripts.dagger12_eval import load_dagger12

SHA="1371fd6ed8470c1f717f0d4928f2a613b6379d4a0f3cd5e4841d3ad8a8881bd4"


class FieldAgent(Harvest):
    def reset(self):
        super().reset()
        self.scans=0
        self.hit_time=-1000
        self.focus=0

    @torch.inference_mode()
    def aim(self,s,obs,log):
        mask=route_mask("goal:gathering",obs["mask"],self.routes)
        logits,maps,reach=self.spatial.predict(torch.from_numpy(obs["pov"].copy())[None],
                  torch.tensor([0]),torch.from_numpy(mask)[None])
        score=F.avg_pool2d(maps[:,:1],3,1,1,count_include_pad=False)[0,0].numpy()
        y,x=np.unravel_index((score-.075*(np.abs(U)+np.abs(V))).argmax(),score.shape)
        value=float(score[y,x])
        center=float(score[15:17,15:17].mean())
        action=MACROS[int(logits.argmax())]
        # An independent contact estimate can rescue a weak centre response.
        q=float(reach[0])
        log["grid"]=[round(value,3),float(U[y,x]),float(V[y,x]),action,round(center,3),0,round(q,3)]
        if q>0 and center>-.9 and value>.25:
            center=max(center,.2)
            value=max(value,.8)
        dx=U[y,x]
        # Avoid overshooting on repeated opposing 15 degree corrections.
        if abs(dx)<=2.5 and ((self.pending=="turn_right" and dx<0) or
                            (self.pending=="turn_left" and dx>0)):
            dx=0.
        return value,dx,V[y,x],action,center

    def wood(self,s,obs,log):
        a,c=super().wood(s,obs,log)
        if c=="goal:navigation" and a=="turn_left_big":
            # Alternate offsets with long straight segments, never close
            # a six-turn polygon in an open biome.
            self.scans+=1
            if self.scans%3:
                a="sprint_jump"
            elif self.scans%2:
                a="turn_right_big"
        return a,c

    def hunt(self,s,obs,log):
        t=self.mem.ticks
        val,x,y,pred,mid=self.infer(obs,log,1)
        pitch=s.get("pitch") or 0
        recent=t-self.hit_time<=72
        if val<(1.55 if recent else 2.85):
            self.focus=0
            if self.pending=="attack":
                return "forward","hunting/pickup"
            if recent and t-self.hit_time<36 and pitch<20:
                return "look_down","hunting/pickup"
            return self.travel(s,True),"goal:hunting"
        self.last_contact=t
        self.reorient.clear()
        self.focus+=1
        if self.focus>9:
            self.focus=0
            return "forward_jump","hunting/approach"
        if abs(x)<=1.5 and abs(y)<=1.5 and mid>1.45 and (
                pred=="attack" or recent or mid>3.25 or self.blocked):
            self.hit_time=t
            return "attack","hunting/strike"
        if abs(x)>1 and abs(x)>=abs(y)-.5:
            return ("turn_right" if x>0 else "turn_left"),"hunting/track"
        if abs(y)>1 and ((y>0 and pitch<60) or (y<0 and pitch>-30)):
            return ("look_down" if y>0 else "look_up"),"hunting/track"
        return ("forward_jump" if self.blocked else "forward"),"hunting/approach"

    def quarry(self,s,obs,log):
        # Limit discretionary work during a full day. In the dedicated
        # task sample a side face before moving to the next stratum.
        if self.task=="torch" and self.take and self.take==3 and not self.loose:
            self.take-=1
            val,x,y,a,center=self.infer(obs,log,2)
            if val<=1.2 and abs(s.get("pitch") or 0)<10:
                return "chop","gathering/harvest"
        return super().quarry(s,obs,log)


def load_phase32(task="survive_day"):
    from mc_rl.tasks import TASK_NAMES
    if task not in TASK_NAMES:
        raise ValueError(task)
    path=ROOT32/"bc.pt"
    if file_sha(path)!=SHA:
        raise ValueError("Invalid Phase 3.2 weights")
    base=load_dagger12()
    agent=FieldAgent(base.policy,task=task,dispatch=base.dispatch,routes=base.routes)
    agent.spatial=ContactBC()
    agent.spatial.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    agent.spatial.eval()
    agent.decision_limit=4000
    return agent

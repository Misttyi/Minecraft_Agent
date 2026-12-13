"""Phase 3.1 runtime. No training environment, hidden observations or world IDs."""
import math
import numpy as np
import torch
import torch.nn.functional as F

from mc_rl.phase3 import Skills
from mc_rl.phase31_bc import LocalBC
from mc_rl.macros import MACRO_INDEX, MACROS
from mc_rl.phase2_dagger.evaluate import file_sha,read_json
from mc_rl.skill_bc import route_mask
from scripts.dagger12_eval import load_dagger12,PATHS

U,V=np.meshgrid(np.arange(32)-15.5,np.arange(32)-15.5)


class Equipped(Skills):
    def reset(self):
        super().reset()
        self.dry=0
        self.chase_end=None
        self.seeking=self.sweep=self.escape=0
        self.bore=0
        self.take=0
        self.scouting=0
        self.last_contact=-999
        self.pickup=0
        self.turn_count=0
        self.shaft_start=None
        self.reorient=[]
        self.last_reward=0
        self.excavated=0
        self.loose=0
        self.places=0

    def _choose_phase1(self,d,obs,s,log):
        if s["air"]<300 or d.phase_id in ("restore_air","leave_water"):
            self.dry=self.mem.ticks+120
        if d.skill_id=="combat":
            self.reorient.clear()
            self.pickup=0
        if s["log"]>self.last_log:
            self.last_reward=self.mem.ticks
            self.seeking=self.turn_count=0
        return super()._choose_phase1(d,obs,s,log)

    @torch.inference_mode()
    def infer(self,obs,log,route):
        mask=route_mask("goal:hunting" if route==1 else "goal:gathering",obs["mask"],self.routes)
        logits,fields=self.spatial(torch.from_numpy(obs["pov"].copy())[None],
                                  torch.tensor([route]),torch.from_numpy(mask)[None])
        q=fields[0,route]
        action=MACROS[int(logits[0].argmax())]
        score=q.numpy()
        if route!=1:
            score=F.avg_pool2d(q[None,None],3,1,1,count_include_pad=False)[0,0].numpy()
        adjusted=score-(.075 if route!=1 else .02)*(np.abs(U)+np.abs(V))
        y,x=np.unravel_index(adjusted.argmax(),score.shape)
        center=float(score[15:17,15:17].mean())
        value=float(score[y,x])
        log["grid"]=[round(value,3),float(U[y,x]),float(V[y,x]),action,round(center,3),route]
        return value,U[y,x],V[y,x],action,center

    def travel(self,s,hunt=False):
        pitch=s["pitch"] or 0
        if abs(pitch)>18:
            return "look_level"
        if self.reorient:
            return self.reorient.pop(0)
        if self.blocked:
            self.blocked=0
            self.escape+=1
            if self.escape%3==0:
                self.reorient=["turn_right_big","turn_right_big","sprint_jump"]
                return "back"
            return "turn_right_big"
        self.sweep+=1
        # Pause and scan around each new patch, then maintain heading.
        if self.sweep%(10 if hunt else 8)==0 and self.mem.ticks>=self.dry:
            self.reorient=["turn_right_big"]*5
            return "turn_right_big"
        return "sprint_jump"

    def wood(self,s,obs,log):
        val,dx,dy,a,mid=self.infer(obs,log,0)
        self.seeking+=1
        pitch=s["pitch"] or 0
        if self.seeking>19 or self.swings>=5:
            self.seeking=self.swings=self.turn_count=0
            self.reorient=["sprint_jump"]
            return ("look_level" if abs(pitch)>20 else "turn_right_big"),"goal:navigation"
        if self.pending=="chop" and self.mem.ticks-self.last_reward>56:
            if self._same_macro>=2 or mid<-.5:
                self.turn_count=0
                return "forward","gathering/pickup"
        if mid>-.2 and val>.4:
            self.swings+=1
            self.turn_count=0
            return "chop","gathering/harvest"
        if val>.65 and self.turn_count<5:
            self.reorient.clear()
            self.turn_count+=1
            if abs(dx)>1 and abs(dx)>=abs(dy)-.5:
                return ("turn_right" if dx>0 else "turn_left"),"goal:gathering"
            if abs(dy)>1 and ((dy>0 and pitch<72) or (dy<0 and pitch>-72)):
                return ("look_down" if dy>0 else "look_up"),"goal:gathering"
            if a=="chop" and mid>-1.1:
                self.swings+=1
                return "chop","gathering/harvest"
            return "forward","goal:gathering"
        self.turn_count=0
        if self.pending=="chop" and self.mem.ticks==self.last_reward:
            return ("look_up" if pitch>-40 else "look_down"),"goal:gathering"
        if val<0:
            self.seeking=0
        return self.travel(s),"goal:navigation"

    def hunt(self,s,obs,log):
        t=self.mem.ticks
        val,dx,dy,a,mid=self.infer(obs,log,1)
        pitch=s["pitch"] or 0
        if self.pickup:
            self.pickup-=1
            return "forward","hunting/pickup"
        if self.strikes>=4:
            self.strikes=0
            self.pickup=1
            return "forward","hunting/pickup"
        self.scouting+=1
        if self.scouting%16==0:
            self.reorient.clear()
            return "sprint_jump","goal:hunting"
        if val>HUNT_THRESHOLD or (t-self.last_contact<40 and val>HUNT_THRESHOLD-1):
            self.reorient.clear()
            self.last_contact=t
            self.turn_count+=1
            if self.turn_count>6:
                self.turn_count=0
                return "forward_jump","hunting/approach"
            # A 15 degree turn moves a central target about four pixels.
            if abs(dx)>1 and abs(dx)>=abs(dy)-.5:
                return ("turn_right" if dx>0 else "turn_left"),"hunting/track"
            if abs(dy)>1 and ((dy>0 and pitch<57) or (dy<0 and pitch>-35)):
                return ("look_down" if dy>0 else "look_up"),"hunting/track"
            if self.pending!="attack" and (a=="attack" or mid>HUNT_THRESHOLD or self.blocked):
                self.strikes+=1
                return "attack","hunting/strike"
            return ("forward_jump" if self.blocked else "forward"),"hunting/approach"
        self.turn_count=0
        if self.pending=="attack":
            self.pickup=1
            return "forward","hunting/pickup"
        if self.pending=="forward" and t-self.last_contact<=24:
            return "attack","hunting/strike"
        if t-self.last_contact>80:
            self.strikes=0
        return self.travel(s,True),"goal:hunting"

    def quarry(self,s,obs,log):
        val,dx,dy,a,mid=self.infer(obs,log,2)
        pitch=s["pitch"] or 0
        if self.shaft_start is None:
            self.shaft_start=s["y"]
        if self.loose:
            self.loose-=1
            return "forward","gathering/pickup"
        if val>1.2 and self.excavated<8:
            self.excavated+=1
            if mid>0:
                if self.pending=="chop":
                    self.loose=1
                return "chop","gathering/harvest"
            if abs(dx)>1 and abs(dx)>=abs(dy):
                return ("turn_right" if dx>0 else "turn_left"),"gathering/locate"
            if abs(dy)>1 and abs(pitch)<75:
                return ("look_down" if dy>0 else "look_up"),"gathering/locate"
            return "chop","gathering/harvest"
        if self.pending=="chop" and self.excavated:
            self.excavated=0
            return "forward","gathering/pickup"
        self.excavated=0
        # Survey exposed faces at successive layers. Avoid sinking forever
        # when a pick wears out or inventory gains stop.
        if self.bore<10 and s["y"]>30 and self.shaft_start-s["y"]<30:
            if self.pending=="dig_down":
                self.take=5
                return "look_level","gathering/locate"
            if self.take:
                self.take-=1
                return "turn_right_big","gathering/locate"
            self.bore+=1
            return "dig_down","gathering/harvest"
        self.mine_steps=max(self.mine_steps,10)
        return self.mine(s)

    def schedule(self,s,obs,log):
        t=self.mem.ticks
        task=self.task
        day=task in ("nightfall","survive_day")
        hunting=task in ("hunt","eat")
        can=lambda a: bool(obs["mask"][MACRO_INDEX[a]])
        if task in ("explore","shelter") or (s["meat"] and
                (task=="eat" or (day and s["food"]<=18))):
            return super().schedule(s,obs,log)
        if day and (self.site is not None or t>=8400):
            if self.site is None and t<self.dry and t<11300:
                return self.move(),"recovery/leave_water"
            return self.shelter(s,obs)
        if task=="torch" or day:
            if s["torch"] and not self._torch_placed:
                if self.pending=="place_torch":
                    self.places+=1
                    return ("back" if self.places%3==0 else "turn_right_big"),"crafting/make_supplies"
                return "place_torch","crafting/make_supplies"
            if can("craft_torch") and not self._torch_placed:
                return "craft_torch","crafting/make_supplies"
        if task=="torch" and s["wooden_pickaxe"]:
            if can("equip_pickaxe"):return "equip_pickaxe","crafting/make_tools"
            if t<self.dry:return self.move(),"recovery/leave_water"
            return self.quarry(s,obs,log)
        if hunting and s["wooden_sword"]:
            if can("equip_sword"):return "equip_sword","crafting/make_tools"
            return self.hunt(s,obs,log)
        if day and s["wooden_sword"] and s["wooden_pickaxe"]:
            if self.chase_end is None:self.chase_end=min(7600,t+2800)
            if t<self.chase_end and not s["meat"]:
                if can("equip_sword"):return "equip_sword","crafting/make_tools"
                return self.hunt(s,obs,log)
            if t<self.dry:return self.move(),"recovery/leave_water"
            if (task=="survive_day" and t<min(7900,self.chase_end+1500) and
                    not self._torch_placed and s["food"]>=16 and s["life"]>=16):
                if can("equip_pickaxe"):return "equip_pickaxe","crafting/make_tools"
                if self.shaft_start is None or self.shaft_start-s["y"]<12:
                    return self.quarry(s,obs,log)
            if (self.shaft_start is not None and self.shaft_start-s["y"]>=2.75
                    and self.site is None and can("seal_above")):
                self.site=(s["x"],self.shaft_start,s["z"])
            return self.shelter(s,obs)
        if self.wood_count < (2 if hunting else 3) or task=="wood":
            if hunting and t>get_hunt_limit(task):
                return self.hunt(s,obs,log)
            if t<self.dry:return self.move(),"recovery/leave_water"
            return self.wood(s,obs,log)
        return self.craft(s,obs,log)

    def local(self,s,obs,log,hunt):
        return self.hunt(s,obs,log) if hunt else self.wood(s,obs,log)


HUNT_THRESHOLD=2.7


def get_hunt_limit(task):
    return 4300 if task=="hunt" else 5050


def load_phase31(task="survive_day"):
    root=PATHS["dagger12"].parents[1]/"phase3_1"
    if file_sha(root/"bc.pt")!=read_json(root/"training.json")["sha256"]:
        raise ValueError("Phase 3.1 checkpoint mismatch")
    base=load_dagger12()
    agent=Equipped(base.policy,task=task,dispatch=base.dispatch,routes=base.routes)
    agent.spatial=LocalBC()
    agent.spatial.load_state_dict(torch.load(root/"bc.pt",map_location="cpu",weights_only=True)["model"])
    agent.spatial.eval()
    agent.decision_limit=4000
    return agent

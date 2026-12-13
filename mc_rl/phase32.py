"""Phase 3.2 controller. Only the standard observation and agent history."""
import math

from mc_rl.phase31 import Equipped, load_phase31
from mc_rl.phase2_dagger.evaluate import file_sha, read_json
from scripts.dagger12_eval import PATHS

ROOT32=PATHS["dagger12"].parents[1]/"phase3_2"
HARVEST="gathering/harvest"
LOCATE="goal:gathering"


class Harvest(Equipped):
    def reset(self):
        super().reset()
        self.finish=False
        self.patch=None
        self.budget=0
        self.misses=0
        self.exit_plan=[]
        self.cut_tick=-1000
        self.last_gain=-1000
        self.vertical=0
        self.ground=None
        self.turns_at_target=0
        self.stride=0

    def _choose_phase1(self,d,obs,s,log):
        if s["log"]>self.last_log:
            self.last_gain=self.mem.ticks
            self.misses=self.budget=self.turns_at_target=0
            self.exit_plan.clear()
        if (d.skill_id=="combat" or d.phase_id in ("restore_air","leave_water")
                or s["air"]<290 or self.pending!="chop"):
            self.finish=False
        return super()._choose_phase1(d,obs,s,log)

    def aim(self,s,obs,log):
        return self.infer(obs,log,0)

    def begin(self):
        self.finish=True
        self.turns_at_target=0
        return "chop",HARVEST

    def wood(self,s,obs,log):
        t=self.mem.ticks
        pitch=s["pitch"] or 0
        here=s["x"],s["z"]
        if self.finish:
            self.finish=False
            if self.last_gain!=t:
                self.cut_tick=t+48
                return "chop",HARVEST
        if not self.patch or math.dist(self.patch,here)>2.8:
            self.patch=here
            self.budget=0
        self.budget+=1
        if self.exit_plan:
            return self.exit_plan.pop(0),"goal:navigation"
        if self.budget>14 or self.misses>=3 or self.turns_at_target>=6:
            self.budget=self.misses=self.turns_at_target=0
            self.exit_plan=["turn_right_big","forward_jump","forward_jump"]
            return "look_level","goal:navigation"
        val,x,y,a,center=self.aim(s,obs,log)
        near=t-self.last_gain<240
        if self.pending=="chop" and self.last_gain!=t:
            self.misses+=1
            # Allow a pickup step even when the broken face has disappeared.
            return "forward","gathering/pickup"
        if center>.15 and val>.7 and (abs(pitch)<=22 or near or center>2):
            return self.begin()
        if near and self.pending in ("chop","forward") and pitch>=-45 and center<.15:
            return "look_up",LOCATE
        if val>1.15 or (near and val>.25):
            self.turns_at_target+=1
            if abs(x)>1 and (abs(pitch)<45 or abs(x)>abs(y)):
                return ("turn_right" if x>0 else "turn_left"),LOCATE
            if abs(y)>1 and ((y>0 and pitch<(58 if near else 15)) or
                             (y<0 and pitch>(-80 if near else -15))):
                return ("look_down" if y>0 else "look_up"),LOCATE
            if a=="chop" and center>-.5 and abs(pitch)<35:
                return self.begin()
            if abs(pitch)<28:
                return ("forward_jump" if self.blocked else "forward"),LOCATE
        self.turns_at_target=0
        if near and -72<pitch<=0:
            return "look_up",LOCATE
        if abs(pitch)>15:
            return "look_level",LOCATE
        self.stride+=1
        if self.blocked:
            self.blocked=0
            return "turn_right_big","goal:navigation"
        if self.stride%9==0:
            return "turn_left_big","goal:navigation"
        return ("sprint_jump" if self.stride%3==0 else "forward_jump"),"goal:navigation"


def load_pilot(task="wood"):
    old=load_phase31(task)
    agent=Harvest(old.policy,task=task,dispatch=old.dispatch,routes=old.routes)
    agent.spatial=old.spatial
    agent.decision_limit=4000
    return agent

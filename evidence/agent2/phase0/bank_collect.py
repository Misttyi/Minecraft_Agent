"""Natural-bank lesson. Setup approaches water; only the dry avoidance and subsequent real task can enter BC."""
import argparse
import hashlib
import math
from pathlib import Path
import numpy as np
from evidence.agent2.phase0 import collect_v2 as rec
from evidence.agent2.phase0.shore_collect import ShoreEnv,persist_with_retry
from mc_rl.expert import Expert,wrap

REV=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
base_extra=rec.extras


def wet_ahead(g,st,yaw):
    angle=math.radians(yaw)
    for d in (1.,2.,3.,4.):
        x=math.floor(st['x']-math.sin(angle)*d)-math.floor(st['x'])+10
        z=math.floor(st['z']+math.cos(angle)*d)-math.floor(st['z'])+10
        if np.any(g[2:4,z,x]==7): return True
    return False


class BankTeacher(Expert):
    def reset(self,task):
        super().reset(task)
        self.mode='setup';self.heading=None;self.anchor=None;self.steps=0
        self.arranging=False;self.avoiding=False;self.hazard=False

    def act(self,st,priv,mem,tracker):
        self.mem=mem;self.steps+=1;self.avoiding=False;self.arranging=False;self.hazard=False
        if not priv or priv.get('grid') is None:
            return super().act(st,priv,mem,tracker)
        g=np.asarray(priv['grid']).reshape(9,21,21)
        land=g[3,10,10]==1 and g[2,10,10] in (2,3,4,5,6,9) and st['air']==300
        self.hazard=wet_ahead(g,st,st['yaw'])
        if self.mode=='setup' and self.steps<=65 and land:
            if self.hazard:
                opts=[(ang,st['yaw']+ang) for ang in (45,-45,60,-60,90,-90,120,-120) if not wet_ahead(g,st,st['yaw']+ang)]
                if opts:
                    direction=lambda q: abs(q[0])
                    logs=priv.get('logs',[])
                    if logs:
                        target=min(logs,key=lambda t:math.hypot(t[0],t[2]))
                        aim=math.degrees(math.atan2(-target[0],target[2]))
                        direction=lambda q:abs(wrap(q[1]-aim))+.2*abs(q[0])
                    self.heading=min(opts,key=direction)[1]
                    self.anchor=(st['x'],st['z'],self.steps);self.mode='avoid'
            if self.mode=='setup':
                self.arranging=True
                water=np.argwhere((g[2]==7)|(g[3]==7))
                if len(water):
                    dz,dx=min(water-10,key=lambda x:int(x[0])**2+int(x[1])**2)
                    yaw=math.degrees(math.atan2(-dx,dz))
                    return self._turn_towards(st,yaw) or 'forward'
                return self.explore_land(st,priv)
        elif self.mode=='setup':
            self.mode='task'
        if self.mode=='avoid':
            x,z,s=self.anchor
            if land and math.hypot(st['x']-x,st['z']-z)<3 and self.steps-s<14:
                turn=self._turn_towards(st,self.heading)
                if turn or not self.hazard:
                    self.avoiding=True
                    return turn or 'forward_jump'
            self.mode='task'
        return super().act(st,priv,mem,tracker)


def details(env,packet):
    d=base_extra(env,packet); exp=env.expert
    d.update(lesson_stage='setup_departure' if exp.arranging else 'teacher',
             bank_avoid_action=exp.avoiding,water_ahead_before_action=exp.hazard,bank_controller_sha256=REV)
    return d

def run(kind,seed,folder):
    old=rec.Expert,rec.TaskEnv,rec.extras,rec.commit
    rec.Expert,rec.TaskEnv,rec.extras=BankTeacher,ShoreEnv,details
    rec.commit=lambda p,state:persist_with_retry(old[3],p,state)
    try: rec.run(kind,seed,folder)
    finally: rec.Expert,rec.TaskEnv,rec.extras,rec.commit=old

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['minerl','mock']);p.add_argument('seed',type=int)
    a=p.parse_args();run(a.kind,a.seed,rec.REAL if a.kind=='minerl' else rec.HERE/'bank_mock')

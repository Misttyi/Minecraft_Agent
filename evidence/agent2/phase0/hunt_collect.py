"""One natural hunt per inherited split. Initial search uses an explicit visible sector, then the base teacher."""
import argparse
import hashlib
import math
from pathlib import Path
from mc_rl.expert import Expert,wrap
from evidence.agent2.phase0 import collect_v2 as rec
from evidence.agent2.phase0.shore_collect import persist_with_retry

REV=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
base_extra=rec.extras

class SearchTeacher(Expert):
    def reset(self,task):
        super().reset(task)
        self.acquired=False;self.search_actions=0;self.intent=None
    def act(self,*args):
        self.intent=None
        return super().act(*args)
    def hunt(self,st,priv):
        if st['hand']=='wooden_sword' and not self.acquired:
            prey=[e for e in (priv or {}).get('entities',[]) if e['name'] in ('Cow','Pig')]
            near=min(prey,key=lambda e:math.hypot(e['dx'],e['dz'])) if prey else None
            ray=(priv or {}).get('ray') or {}
            if near:
                ang=math.degrees(math.atan2(-near['dx'],near['dz']))
                facing=abs(wrap(ang-st['yaw']))
                if ray.get('type') in ('Cow','Pig') or facing<=18:
                    self.acquired=True
                else:
                    self.intent='find'
                    self.search_actions+=1
                    return self._turn_towards(st,ang)
            else:
                self.intent='find';self.search_actions+=1
                return self.explore_land(st,priv)
        return super().hunt(st,priv)

def details(env,packet):
    d=base_extra(env,packet)
    d.update(hunt_controller_sha256=REV,hunt_pre_intent=env.expert.intent,
             target_sector_acquired=env.expert.acquired)
    return d

def run(kind,seed,folder):
    old=rec.Expert,rec.extras,rec.commit
    rec.Expert,rec.extras=SearchTeacher,details
    rec.commit=lambda p,state:persist_with_retry(old[2],p,state)
    try: rec.run(kind,seed,folder)
    finally: rec.Expert,rec.extras,rec.commit=old

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['minerl','mock']);p.add_argument('seed',type=int)
    a=p.parse_args();run(a.kind,a.seed,rec.REAL if a.kind=='minerl' else rec.HERE/'hunt_mock')

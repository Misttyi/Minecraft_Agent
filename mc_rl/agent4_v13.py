"""Task-local V13. V12 remains the fallback for every ordinary sword attack."""
from collections import deque
import math
from types import MappingProxyType

import numpy as np

from mc_rl import agent4_v12 as old
from mc_rl.agent4_v5 import angle,bearing
from mc_rl.agent4_v13_vision import bodies,ground_score,solid
from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import MACRO_INDEX

WEIGHT,SHA256,resolution=old.WEIGHT,old.SHA256,old.resolution
CHANGED=('hunt','eat')
BASE=old.ROUTES
ROUTES=MappingProxyType({k:'v13' if k in CHANGED else v for k,v in BASE.items()})


def load_agent(task='survive_day'):
    agent=old.load_agent(task)
    if task in CHANGED:
        if type(agent) is not old.Food:
            raise TypeError('Expected V12 food controller')
        agent.__class__=Food
        agent.reset()
    return agent


class Food(old.Food):
    def reset(self):
        super().reset()
        self.prey=None
        self.chase_end=self.scan_after=-1
        self.stale_patch=None
        self.chase_type=None
        self.prey_misses=0
        self.impact_at=-1000
        self.empty_swings=deque(maxlen=6)
        self.meal_turns=0
        self.meal_views=deque(maxlen=5)
        self.shore_tries=0
        self.shore_origin=None
        self.shore_commit=0

    def clear_pursuit(self):
        self.prey=None
        self.chase_end=-1
        self.chase_type=None
        self.prey_misses=0

    def _choose_phase1(self,d,obs,s,log):
        if (d.skill_id=='combat' or d.phase_id in ('restore_air','leave_water')
                or s['air']<300 or (self.prev_stock is not None and s['meat']>self.prev_stock)):
            self.clear_pursuit()
            self.empty_swings.clear()
        return super()._choose_phase1(d,obs,s,log)

    def roam(self,s,obs,log):
        # Only intervene after V12 has equipped meat and cannot eat yet.
        if not (self.task=='eat' and s['meat'] and s['hand'] in MEAT_ITEMS and s['food']>=20):
            return super().roam(s,obs,log)
        if self.shore_origin is None or math.dist(self.shore_origin,s['pos'])>1.75:
            self.meal_views.clear()
            self.shore_origin=tuple(s['pos'])
            self.shore_tries=self.meal_turns=self.shore_commit=0
        score,lava=ground_score(obs['pov'])
        self.meal_views.append((score,s['yaw']))
        if lava>.035 or s['air']<300:
            self.shore_commit=0
            return 'turn_right_big','goal:navigation'
        if self.meal_turns>=3 or self.shore_commit:
            if not self.shore_commit:
                self.shore_tries+=1
                self.shore_commit=3
                self.shore_bearing=max(self.meal_views,key=lambda p:p[0])[1]
                if self.shore_tries>1:
                    self.shore_bearing=s['yaw']+(74 if self.shore_tries%2==0 else -107)
            delta=angle(self.shore_bearing-s['yaw'])
            self.fine=(float(np.clip(-s['pitch']-7,-30,30)),float(np.clip(delta,-85,85)))
            self.shore_commit-=1
            self.meal_turns=0
            log['v13']='leave_spin'
            return 'forward_jump','goal:navigation'
        result=super().roam(s,obs,log)
        if result[0] in ('forward','forward_jump','sprint_jump'):
            self.meal_turns=0
        else:
            self.meal_turns+=1
        return result

    def observe_prey(self,s,log):
        t=self.mem.ticks
        prev=self.prey
        if prev and (t-prev['time']>40 or math.dist(prev['pos'],s['pos'])>8):
            self.prey=prev=None
        if self.pending=='attack' and 0<t-self.strike_tick<=24:
            if self.flash:
                self.impact_at=self.strike_tick
                self.chase_end=t+56
                self.chase_type=prev['kind'] if prev and abs(prev['x'])<10 else None
                self.empty_swings.clear()
            else:
                self.empty_swings.append((t,tuple(s['pos']),s['yaw']))
        chasing=t<self.chase_end
        candidates=[]
        for c in bodies(self.native):
            az,el=bearing(s,c['x'],c['y'])
            paired=False
            lead=0.
            if prev:
                change=angle(az-prev['az'])
                same=c['kind']==prev['kind']
                paired=(same and abs(change)<(64 if chasing else 33)
                        and abs(el-prev['el'])<(48 if chasing else 28))
                if paired:
                    lead=float(np.clip(change*.22,-5,5))
            if chasing and self.chase_type and c['kind']!=self.chase_type:
                continue
            rank=c['strength']+2.3*paired
            if rank< (3.0 if chasing else 3.42):continue
            if c['kind']=='sheep' and c['w']>=2.8*c['h'] and not paired:continue
            if not paired and not chasing and c['kind']=='sheep' and c['n']<19:continue
            if chasing and not paired and math.hypot(c['x'],c['y'])>13:continue
            candidates.append((rank,dict(c,az=az,el=el,time=t,pos=tuple(s['pos']),
                                        paired=paired,lead=lead,
                                        seen=prev['seen']+1 if paired else 1)))
        if not candidates:
            self.prey_misses+=1
            return None
        q=max(candidates,key=lambda z:z[0])[1]
        self.prey=q
        self.prey_misses=0
        log['visual_target']={k:q[k] for k in ('kind','x','y','w','h','seen','paired')}
        return q

    def pursue_item(self,s,obs,log):
        # A moving body after impact is stronger evidence than white particles.
        # XP and collected meat always take priority over pursuit.
        t=self.mem.ticks
        if (t<self.chase_end and self.prey and self.prey['time']==t and
                (self.prey['paired'] or self.prey['strength']>3.5)
                and not (self.cue=='xp' and t<self.confirm_until)):
            self.drop_az=None
            self.drop_until=-1
            if self.cue=='particles':
                self.confirm_until=-1
                self.cue=None
            return None
        return super().pursue_item(s,obs,log)

    def swing(self,s,log,q):
        h=len(self.native)
        t=self.mem.ticks
        self.last_contact_rgb=self.native[h*3//8:h*5//8,h*3//8:h*5//8,0].astype(np.int16)
        self.contact_white=old.white_count(self.native)
        self.contact_pig=q['kind']=='pig'
        self.flash=False
        self.pick_steps=0
        self.strike_tick=self.last_attack=t
        self.strike_positions.append((t,tuple(s['pos'])))
        self.fine=None
        log.update(v13='followup_strike' if t<self.chase_end else 'extra_strike',
                   gate='allow',veto='visual_contact')
        return 'attack','hunting/strike'

    def refine(self,s,obs,log,base,q):
        t=self.mem.ticks
        if base[0]=='attack':
            # No new veto on any V12 strike. Keep the first contact opportunity.
            log['v13']='keep_strike'
            return base
        if (s['air']<300 or t<self.dry or s['hand']!='wooden_sword' or s['life']<6
                or (self.cue=='xp' and t<self.confirm_until)
                or log.get('v12') in ('face_drop','collect','inspect_pair')):
            return base
        chasing=t<self.chase_end
        if not chasing and log.get('feedback'):
            return base
        if q is None:
            if chasing and self.prey and self.prey_misses<=2 and t-self.prey['time']<=24:
                # One or two short steps towards the last bearing after occlusion.
                q=self.prey
                dx=angle(q['az']+q['lead']-s['yaw'])
                if abs(dx)<55 and ground_score(obs['pov'])[1]<.025:
                    self.fine=(float(np.clip(q['el']-s['pitch'],-15,15)),dx)
                    log.update(v13='reacquire',veto='short_search')
                    return 'forward','hunting/approach'
            if (not chasing and t>=self.scan_after and not s['sky'] and
                    sum(t-time<=420 and math.dist(pos,s['pos'])<7
                        for time,pos,_ in self.empty_swings)>=3 and solid(self.native)):
                self.scan_after=t+96
                self.empty_swings.clear()
                self.fine=(float(np.clip(-s['pitch']-10,-35,35)),72.)
                log.update(v13='leave_rock',veto='stalled')
                return 'forward_jump','goal:navigation'
            return base
        if not chasing:
            if self.stale_patch:
                until,az,kind=self.stale_patch
                if t<until and abs(angle(az-q['az']))<12 and q['kind']==kind:
                    return base
            # Do not punish a side target for misses at the old crosshair.
            misses=sum(t-time<100 and math.dist(pos,s['pos'])<2 and
                       abs(angle(q['az']-yaw))<18 for time,pos,yaw in self.empty_swings)
            if (q['seen']>9 and abs(q['lead'])<1) or misses>=2:
                self.prey=None
                self.stale_patch=(t+24,q['az'],q['kind'])
                return base
        dx=angle(q['az']-s['yaw'])
        dy=q['el']-s['pitch']
        centered=abs(q['x'])<=max(1.25,q['w']*.30) and abs(q['y'])<=max(1.35,q['h']*.33)
        close=q['n']>=12 and q['w']>=4 and q['h']>=3
        if (centered and close and (chasing or q['paired'] or q['strength']>=4.7)
                and t-self.strike_tick>=16 and obs['mask'][MACRO_INDEX['attack']]):
            return self.swing(s,log,q)
        if not chasing and not q['paired'] and q['strength']<3.7 and q['kind']!='cow':
            return base
        self.fine=None
        log['veto']='pursuit'
        if abs(dx)>27 or abs(dy)>27 or (close and not centered and not chasing):
            log['v13']='reaim' if chasing else 'turn_target'
            return self.aim_delta(s,dx*.92+q['lead'],dy*.9,'hunting/track',55)
        if ground_score(obs['pov'])[1]>.025:
            log['v13']='avoid_lava'
            return 'turn_right_big','goal:navigation'
        self.fine=(float(np.clip(dy,-25,25)),float(np.clip(dx+q['lead'],-30,30)))
        log['v13']='pursue_hit' if chasing else 'approach_body'
        if q['n']<11 and abs(dx)<14 and not self.blocked:
            return 'sprint_jump','hunting/approach'
        return ('forward_jump' if self.blocked else 'forward'),'hunting/approach'

    def hunt(self,s,obs,log):
        if self.cue=='xp' and self.mem.ticks<self.confirm_until:
            self.clear_pursuit()
            return super().hunt(s,obs,log)
        q=self.observe_prey(s,log)
        base=super().hunt(s,obs,log)
        log['base_action']=base[0]
        result=self.refine(s,obs,log,base,q)
        if self.mem.ticks<self.chase_end:log['hit_age']=self.mem.ticks-self.impact_at
        return result

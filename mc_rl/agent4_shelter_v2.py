"""Daytime side mining, dry-site selection and bounded relocation for Agent 4."""
from collections import deque
import math

import numpy as np

from mc_rl.agent3_final import Final
from mc_rl.agent4_shelter import RevisedFinal, VerifiedShelter, DAY, PREPARE
from mc_rl.macros import MACRO_INDEX
from mc_rl.survival_manager import CONFIG, depth, distance


def water_view(pov):
    # Ignore sky, hotbar and the hand. A blue patch is supporting evidence only.
    pixels = np.asarray(pov)
    if pixels.ndim != 3 or pixels.shape[-1] != 3:
        return False
    r,g,b = pixels[34:54,12:46].astype(np.float32).transpose(2,0,1)
    return bool(((b > 65) & (b > 1.38*g) & (b > 1.65*r)).mean() > .33)


def level_ground(y):
    return abs(y-round(y)) < .015


class StableShelter(VerifiedShelter):
    MAX_REPLANS = 4

    def __init__(self):
        super().__init__()
        self.blocked_moves = 0
        self.last_move = None
        self.rejected = deque(maxlen=4)
        self.rescue = False
        self.last_rescue = -1000
        self.rescue_origin = None
        self.local_attempts = 0

    def relocate(self, s, limits):
        # If the old shaft is viable, exhaust local wall alternatives first.
        if self.replans >= self.MAX_REPLANS or self.blocked_moves >= 2:
            self.rescue = True
            self.replan.clear()
            self.m.rejected_site = None
            return self.fallback(s)
        self.replans += 1
        self.m.rejected_site = tuple(s['pos'])
        self.rejected.append(self.m.rejected_site)
        # A second identical turn from the same spot should not undo the first.
        turn = 'turn_right_big' if self.blocked_moves or self.replans%2 else 'turn_left_big'
        self.replan.extend(['look_level',turn])
        if self.blocked_moves:
            self.replan.append(turn)
        if (depth(self.m,s) or 0) >= 1.5:
            self.replan.extend(['chop','look_down','look_down','chop','look_level'])
        self.replan.extend(['forward_jump','forward_jump','forward'])
        return self.replan.popleft(),'recovery/reorient'

    def movement_result(self,s):
        if self.m.rejected_site is None:
            return
        moved = distance(self.m.rejected_site,s['pos'])
        if moved >= 1.5:
            self.last_move=moved
            self.replan.clear()
            self.m.rejected_site=None
            self.m.shaft=None
            self.blocked_moves=0
            self.digs=self.attempts=0
            self.active=False
        elif not self.replan:
            self.last_move=moved
            self.blocked_moves+=1
            self.m.rejected_site=None

    def fallback(self,s):
        # Stop repeated tunnelling. Inspect a wall, then seek cover; never
        # declare a successful roof just because relocation failed.
        self.reason='fallback'
        if self.m.tick-self.last_rescue >= 80:
            self.last_rescue=self.m.tick
            stuck=self.rescue_origin is not None and distance(self.rescue_origin,s['pos'])<.4
            self.rescue_origin=tuple(s['pos'])
            return ('turn_right_big' if stuck else 'look_level'),'recovery/reorient'
        if not s['sky'] and (depth(self.m,s) or 0)>=1.5:
            return 'sneak','shelter/verify'
        return 'forward_jump','recovery/unstick'

    def choose(self,s,can_seal,tick,limits):
        self.m.tick=tick
        if self.rescue and self.sealed_at is None:
            return self.fallback(s)
        d=depth(self.m,s)
        if not self.replan and self.sealed_at is None and d is not None:
            # Wait briefly for mined blocks or for the fall to settle.
            if d>=CONFIG['depth_min'] and not can_seal and self.local_attempts<3:
                self.local_attempts+=1
                return 'sneak','shelter/verify'
            if 2<=d<CONFIG['depth_min'] and self.digs>=6 and can_seal and self.attempts<4:
                self.attempts+=1
                return 'seal_above','shelter/seal'
        return super().choose(s,can_seal,tick,limits)


class SiteAwareFinal(RevisedFinal):
    def reset(self):
        super().reset()
        self.hut=StableShelter()
        self.site_probe=None
        self.stable=0
        self.site_checks=0
        self.dry_anchor=None
        self.shore_steps=0
        self.wet_until=-1
        self.wet_view=False
        self.side_plan=deque()
        self.side_start=None
        self.side_stock=None
        self.side_probes=0
        self.side_misses=0
        self.side_skip_until=0

    def _choose_phase1(self,d,obs,s,log):
        if self.task in DAY and s['pos'] is not None:
            t=self.mem.ticks
            self.wet_view=water_view(obs['pov'])
            if s['air']<300 or s.get('wet') is True or d.phase_id in ('restore_air','leave_water'):
                self.wet_until=t+120
                self.stable=0
                self.site_probe=None
            elif (level_ground(s['y']) and not self.wet_view and t>self.wet_until
                  and not self.hut.active and s['sky']):
                self.dry_anchor=tuple(s['pos'])
        return super()._choose_phase1(d,obs,s,log)

    def seek_ground(self,s):
        self.shore_steps+=1
        self.stable=0
        self.site_probe=None
        if abs(s.get('pitch') or 0)>25:
            return 'look_level','recovery/leave_water'
        if self.blocked>=2 or self.shore_steps%12==0:
            self.blocked=0
            return 'turn_right_big','recovery/leave_water'
        if self.dry_anchor and self.shore_steps%12<6 and distance(self.dry_anchor,s['pos'])>2:
            dx=self.dry_anchor[0]-s['x']
            dz=self.dry_anchor[2]-s['z']
            angle=(math.degrees(math.atan2(-dx,dz))-s['yaw']+180)%360-180
            if abs(angle)>40:
                return ('turn_right_big' if angle>0 else 'turn_left_big'),'recovery/leave_water'
        return 'forward_jump','recovery/leave_water'

    def schedule(self,s,obs,log):
        if self.task in DAY and self.mem.ticks>=PREPARE:
            if s['air']<300 or self.mem.ticks<max(self.wet_until,self.dry):
                return self.seek_ground(s)
        return super().schedule(s,obs,log)

    def shelter(self,s,obs):
        if self.task not in DAY:
            self.hut.movement_result(s)
            return super().shelter(s,obs)
        if self.mem.ticks<PREPARE and not self.hut.active and s['life']>CONFIG['life_enter']:
            return super().shelter(s,obs)
        if s['air']<300 or self.mem.ticks<max(self.wet_until,self.dry):
            return self.seek_ground(s)
        h=self.hut
        h.movement_result(s)
        if h.active and h.m.shaft is None and not h.replan and not h.rescue:
            h.active=False
            h.digs=h.attempts=0
        if not h.active:
            self.site=None
            self.site_checks+=1
            p=tuple(s['pos'])
            # Brake before committing the course's single first-dig anchor.
            if self.site_probe is None:
                self.site_probe=p
                return 'sneak','shelter/site'
            settled=math.dist(self.site_probe,p)<.14 and level_ground(p[1])
            self.site_probe=p
            self.stable=self.stable+1 if settled else 0
            if not settled and self.site_checks%4:
                return 'sneak','shelter/site'
            if (not settled or s.get('wet') is True or self.wet_view
                    or any(distance(b,p)<1.25 for b in h.rejected)):
                return self.seek_ground(s)
            if self.stable<2:
                return 'sneak','shelter/site'
            self.site_probe=None
            self.stable=self.shore_steps=0
            h.local_attempts=0
        return super().shelter(s,obs)

    def quarry(self,s,obs,log):
        if self.task not in DAY:
            return super().quarry(s,obs,log)
        t=self.mem.ticks
        # Keep the visual coal detector. Where it requested a vertical bore,
        # inspect a shallow forward face, leaving the player's floor intact.
        if self.side_start is not None and s['y'] < self.side_start-1.25:
            self.side_plan.clear()
            self.side_skip_until=t+160
            self.side_start=None
        if self.wet_view or s['air']<300 or t<self.wet_until or t>=7800:
            self.side_plan.clear()
            return self.travel(s),'goal:navigation'
        if self.side_plan:
            if abs(s['pitch'] or 0)>48 or s['coal']:
                self.side_plan.clear()
                return 'look_level','gathering/locate'
            action=self.side_plan.popleft()
            return action,('gathering/harvest' if action=='chop' else 'gathering/locate')
        if self.side_stock is not None:
            gained=(s['coal']>self.side_stock[0] or s['cobblestone']>self.side_stock[1])
            self.side_misses=0 if gained else self.side_misses+1
            self.side_stock=None
            if self.side_misses>=2:
                self.side_skip_until=t+180
                self.side_misses=0
        result=Final.quarry(self,s,obs,log)
        if result[0]!='dig_down':
            if result[0]=='chop' and (s['pitch'] or 0)>48:
                return 'look_level','gathering/locate'
            return result
        self.shaft_start=None
        self.bore=0
        if (self.side_probes>=5 or t<self.side_skip_until or not level_ground(s['y'])
                or self.side_start is not None and s['y'] < self.side_start-1):
            return self.travel(s),'goal:navigation'
        self.side_start=s['y']
        self.side_probes+=1
        self.side_stock=(s['coal'],s['cobblestone'])
        self.side_plan.extend(['look_down','look_down','chop','look_level','chop','forward'])
        return 'look_level','gathering/locate'


def optimized(agent):
    if not isinstance(agent,Final):
        raise TypeError('Expected Agent 3 Final')
    agent.__class__=SiteAwareFinal
    agent.reset()
    return agent

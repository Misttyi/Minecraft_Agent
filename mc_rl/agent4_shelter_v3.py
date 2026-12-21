"""Frozen Agent 4 V3. All feedback comes from the public observation stream."""
from collections import deque

import numpy as np

from mc_rl.agent3_actions import resolve
from mc_rl.agent3_final import Final, Target
from mc_rl.agent4_shelter import DAY, PREPARE
from mc_rl.agent4_shelter_v2 import SiteAwareFinal, water_view
from mc_rl.features import MEAT_ITEMS, _scalar
from mc_rl.macros import MACRO_INDEX
from mc_rl.skill_bc import route_mask
from mc_rl.survival_manager import CONFIG, depth, distance

MOVES = ('forward', 'forward_jump', 'sprint_jump', 'back')
WALL = ('look_level', 'look_level', 'chop', 'turn_right_big', 'chop',
        'turn_right_big', 'chop', 'sneak')


def stone_patch(pov, x, y):
    """Weak texture evidence at a learned coal peak. Never an ore label."""
    u, v = round(31.5 + 2*x), round(31.5 + 2*y)
    if not (6 <= u <= 56 and 10 <= v <= 50) or (u > 41 and v > 37):
        return False
    patch = np.asarray(pov)[v-5:v+6, u-5:u+6].astype(float)
    gray = patch.mean(axis=2)
    mid = np.median(gray)
    return bool(42 < mid < 190 and (np.ptp(patch,axis=2)<24).mean()>.64
                and .05 < (gray < mid*.65).mean() < .44)


class AdaptiveFinal(SiteAwareFinal):
    def reset(self):
        super().reset()
        self.recent = deque(maxlen=8)
        self.brake = False
        self.braked_at = self.hurt_at = -1000
        self.escape_pos = None
        self.escape_tick = -1000
        self.precheck = self.wall_step = 0
        self.last_meat = self.food_before = None
        self.food_fail = self.food_until = 0
        self.strike_positions = deque(maxlen=4)
        self.last_attack = -1000
        self.extra_pickup = False
        self.ore_steps = self.ore_until = 0
        self.note = None

    def _receive_tick(self, raw, tick):
        super()._receive_tick(raw, tick)
        loc, stats = raw.get('location_stats') or {}, raw.get('life_stats') or {}
        if loc.get('ypos') is None or stats.get('life') is None:
            return
        t = self.mem.ticks
        y, life = _scalar(loc['ypos']), _scalar(stats['life'])
        self.recent.append((t,y,life))
        falling = any(h-y>2.15 for when,h,_ in self.recent if t-when<=6)
        hurt = len(self.recent)>1 and self.recent[-2][2]-life>=CONFIG['damage_drop']
        if hurt:
            self.hurt_at=t
        if (self.pending not in MOVES or self.hut.active or _scalar(stats.get('air'),300)<300
                or self._decision is None or self._decision.phase_id in ('restore_air','leave_water')):
            return
        if falling and t-self.braked_at>24:
            self.brake=True
        if self.queue and (self.brake or (hurt and self.pending=='sprint_jump')):
            self.boundaries[-1]['interrupted']='drop_brake' if self.brake else 'danger_preempted'
            self.queue.clear()

    def emergency(self,d,s):
        t = self.mem.ticks
        if (s['pos'] is None or s['air']<300 or d.phase_id in ('restore_air','leave_water')
                or self.hut.active or t<self.dry):
            self.brake=False
            self.escape_pos=None
            return None
        if self.brake:
            self.brake=False
            self.braked_at=t
            self.escape_pos=None
            return 'sneak','recovery/unstick','drop_brake'
        retreat = d.skill_id=='combat' and d.phase_id=='retreat'
        if not retreat and t-self.hurt_at>16:
            self.escape_pos=None
            return None
        prev = self.escape_pos if t-self.escape_tick<=32 else None
        self.escape_pos, self.escape_tick = tuple(s['pos']),t
        # Allow one ordinary evasive turn, then require a displacement attempt.
        if prev is not None and distance(prev,s['pos'])<.4:
            if self.pending in MOVES:
                return 'turn_right_big','combat/retreat','blocked_exit'
            return 'forward_jump','combat/retreat','exit_after_turn'
        if not retreat:
            return ('forward' if t-self.braked_at<=24 else 'forward_jump'),'combat/retreat','damage_exit'
        return None

    def _choose_phase1(self,d,obs,s,log):
        self.note=None
        if self.last_meat is not None and s['meat'] is not None and s['meat']>self.last_meat:
            self.strike_positions.clear()
            self.extra_pickup=False
            self.food_fail=self.food_until=0
        self.last_meat=s['meat']
        if self.food_before is not None:
            meat,food=self.food_before
            self.food_before=None
            ok=((s['meat'] is not None and s['meat']<meat)
                or (s['food'] is not None and s['food']>food))
            log['meal_verified']=ok
            self.food_fail=0 if ok else self.food_fail+1
        elif self.pending=='equip_meat':
            ok=s.get('hand') in MEAT_ITEMS and (s.get(s['hand']) or 0)>0
            log['equipped_meat']=ok
            self.food_fail=0 if ok else self.food_fail+1
        if self.food_fail>=2:
            self.food_until=self.mem.ticks+64
            self.food_fail=0
        forced=self.emergency(d,s)
        if forced:
            action,route,why=forced
            self.frames.clear()
            self.guard.recovery.clear()
            self.reorient.clear()
            self.side_plan.clear()
            self.lock=None
            self.target=Target()
            self.finish=self.extra_pickup=False
            self.strike_positions.clear()
            self.hit_time=-1000
            mask=route_mask(route,obs['mask'],self.routes)
            log.update(course_mask=obs['mask'].tolist(),effective_mask=mask.tolist(),
                       actual_condition=route,candidate_condition=route,bc_called=False,
                       bc_selected=None,veto=why,v3=why,stage='safety')
            return resolve(self,obs,log,action),'controller'
        result=super()._choose_phase1(d,obs,s,log)
        log['v3']=self.note
        return result

    def shelter(self,s,obs):
        h=self.hut
        ready=bool(obs['mask'][MACRO_INDEX['seal_above']])
        eligible=(self.task=='shelter' or self.task in DAY and
                  (self.mem.ticks>=PREPARE or h.active or s['life']<=CONFIG['life_enter']))
        if (eligible and not ready and s['air']>=300 and self.mem.ticks>=max(self.wet_until,self.dry)
                and not h.rescue and not h.replan and h.sealed_at is None):
            if not h.active and not h.replans:
                if self.precheck==0:
                    self.precheck=1
                    self.note='roof_stock_check'
                    if obs['mask'][MACRO_INDEX['equip_pickaxe']]:
                        return 'equip_pickaxe','crafting/make_tools'
                    return 'look_down','shelter/site'
                if self.precheck<3 and water_view(obs['pov']):
                    self.precheck+=1
                    self.note='wet_mouth'
                    return 'turn_right_big','shelter/site'
            if (h.active and (depth(h.m,s) or 0)>=CONFIG['depth_min']
                    and h.local_attempts>=3 and self.wall_step<len(WALL)):
                action=WALL[self.wall_step]
                self.wall_step+=1
                self.note='in_place_stock'
                return action,'shelter/verify'
        return super().shelter(s,obs)

    def schedule(self,s,obs,log):
        t=self.mem.ticks
        if (self.task=='eat' or self.task in DAY) and s['meat'] and s['air']>=300 and t>=self.dry:
            if t<self.food_until:
                self.note='meal_retry_pause'
                if self.task in DAY and (self.hut.active or t>=PREPARE):
                    return self.shelter(s,obs)
                return ('look_level' if self.pending!='look_level' else 'turn_right'),'goal:navigation'
            if s['food']<20 or self.task=='eat':
                if obs['mask'][MACRO_INDEX['equip_meat']]:
                    self.note='hold_meat'
                    return 'equip_meat','food/equip'
                if obs['mask'][MACRO_INDEX['eat']]:
                    self.note='meal'
                    self.food_before=(s['meat'],s['food'])
                    return 'eat','food/consume'
                if self.task=='eat' and s['food']>=20:
                    self.note='full_travel'
                    return self.travel(s),'goal:navigation'
        return super().schedule(s,obs,log)

    def hunt(self,s,obs,log):
        action,route=super().hunt(s,obs,log)
        grid=log.get('grid')
        t=self.mem.ticks
        if not grid or grid[5]!=1 or s['air']<300 or t<self.dry:
            self.extra_pickup=False
            return action,route
        val,x,y,_,mid=grid[:5]
        recent=t-self.last_attack<=56
        near=sum(t-when<=112 and distance(pos,s['pos'])<1.2
                 for when,pos in self.strike_positions)
        was_pickup=self.extra_pickup
        self.extra_pickup=False
        if action=='attack':
            if near>=2 or (not self.target.confirmed and mid<3.25 and max(abs(x),abs(y))>1):
                self.hit_time=self.last_attack
                self.note='reacquire_prey'
                if abs(x)>1 and abs(x)>=abs(y):
                    return ('turn_right' if x>0 else 'turn_left'),'hunting/track'
                if abs(y)>1 and -35<(s.get('pitch') or 0)<55:
                    return ('look_down' if y>0 else 'look_up'),'hunting/track'
                log['veto']='short_approach'
                return ('forward_jump' if self.blocked else 'forward'),'hunting/approach'
            self.last_attack=t
            self.strike_positions.append((t,tuple(s['pos'])))
            self.note='strike_attempt'
        elif route=='hunting/pickup' and action=='forward' and recent:
            self.extra_pickup=True
            self.note='pickup_check'
        elif (was_pickup and recent and val<1.55 and not self.blocked
              and not water_view(obs['pov']) and s['life']>CONFIG['life_enter']):
            self.note='pickup_follow'
            return 'forward','hunting/pickup'
        elif route=='hunting/approach' and val>2.85 and mid>1.45 and action=='forward':
            log['veto']=self.note='short_approach'
        return action,route

    def quarry(self,s,obs,log):
        result=super().quarry(s,obs,log)
        grid=log.get('grid')
        t=self.mem.ticks
        if (self.task not in DAY or not grid or grid[5]!=2 or self.wet_view or t>=7800
                or s['air']<300 or s.get('hand')!='wooden_pickaxe' or s['coal']
                or t<max(self.ore_until,self.wet_until) or abs(s['pitch'] or 0)>45
                or result[1]=='gathering/pickup'):
            return result
        val,x,y,_,mid=grid[:5]
        texture=stone_patch(obs['pov'],x,y)
        log['ore_texture']=texture
        if self.ore_steps>=4:
            self.ore_steps=0
            self.ore_until=t+128
            self.lock=None
            self.side_plan.clear()
            self.note='ore_relocate'
            return self.travel(s),'goal:navigation'
        if not (texture and val>.5 and (val>1.2 or self.target.confirmed)):
            return result
        self.side_plan.clear()
        self.ore_steps+=1
        self.note='ore_align'
        if abs(x)>1 and abs(x)>=abs(y):
            return ('turn_right' if x>0 else 'turn_left'),'gathering/locate'
        if abs(y)>1:
            if y>0 and (s['pitch'] or 0)>30:
                return 'look_level','gathering/locate'
            return ('look_down' if y>0 else 'look_up'),'gathering/locate'
        if mid>0 and self.target.confirmed:
            self.note='ore_probe'
            return 'chop','gathering/harvest'
        return result


def upgraded(agent):
    if not isinstance(agent,Final):
        raise TypeError('Expected Agent 3 Final')
    agent.__class__=AdaptiveFinal
    agent.reset()
    return agent

"""Opt-in Agent 4 controller. Public observations only, no model changes."""
from collections import deque
import math

from mc_rl.agent3_final import Final, Shelter
from mc_rl.macros import MACRO_INDEX
from mc_rl.survival_manager import CONFIG, depth, distance

DAY = ('survive_day', 'nightfall')
PREPARE = 9000


class VerifiedShelter(Shelter):
    def __init__(self):
        super().__init__()
        self.active = False
        self.replan = deque()
        self.replans = 0
        self.confirmations = 0
        self.reason = None

    def digging(self, s):
        # Final also calls this for a mining dig. Only remember a shelter mouth.
        if self.active and not self.replan:
            super().digging(s)

    def observe(self, s, pending, consumed, count):
        if not self.active or not s.get('pos'):
            return
        d = depth(self.m, s)
        if d is None or s['sky'] is not False or d < 2:
            self.sealed_at = None
            self.confirmations = 0
            if d is None:
                self.m.shaft = None
            return
        if pending == 'seal_above' and consumed and count:
            self.sealed_at = tuple(s['pos'])
            self.confirmations = 0
        if self.sealed_at is not None:
            if math.dist(self.sealed_at, s['pos']) <= CONFIG['shaft_radius']:
                self.confirmations += 1
            else:
                self.sealed_at = None
                self.confirmations = 0

    def relocate(self, s, limits):
        # A failed move is not evidence of a roof. Try a different direction
        # and clear a side exit if trapped below the mouth. Never dig deeper.
        self.replans += 1
        self.m.rejected_site = tuple(s['pos'])
        turn = 'turn_right_big' if self.replans % 2 else 'turn_left_big'
        self.replan.extend(('look_level', turn))
        if (depth(self.m, s) or 0) >= 1.5:
            self.replan.extend(('chop','look_down','look_down','chop','look_level'))
        self.replan.extend(('forward_jump','forward_jump','forward'))
        return self.replan.popleft(), 'recovery/reorient'

    def choose(self, s, can_seal, tick, limits):
        self.active = True
        self.m.tick = tick
        if self.sealed_at is not None and s['sky'] is False:
            if self.confirmations >= CONFIG['seal_confirm_boundaries']:
                self.reason = 'verified_roof'
                return 'sneak','survival/hold_night'
            return 'sneak','shelter/verify'
        self.reason = None
        if self.replan:
            return self.replan.popleft(),'recovery/reorient'
        if self.m.rejected_site is not None:
            if distance(self.m.rejected_site,s['pos']) < CONFIG['shaft_radius']:
                # Retry placement after changing the viewing direction at depth.
                if (depth(self.m,s) or 0) < 2 or not can_seal:
                    return self.relocate(s,limits)
            else:
                self.m.shaft = None
            self.m.rejected_site = None
            self.digs = self.attempts = 0
        d = depth(self.m,s)
        # A small overshoot is still a viable shaft. Do not sink further.
        if d is not None and d >= CONFIG['depth_min']:
            if can_seal and self.attempts < 4:
                self.attempts += 1
                return 'seal_above','shelter/seal'
            return self.relocate(s,limits)
        if self.digs >= 6:
            return self.relocate(s,limits)
        self.digging(s)
        self.digs += 1
        return 'dig_down','shelter/dig'


class RevisedFinal(Final):
    def reset(self):
        super().reset()
        self.hut = VerifiedShelter()

    def _shaft_depth(self, state):
        if self.hut.active and self.hut.m.shaft is not None:
            return depth(self.hut.m,state)
        return super()._shaft_depth(state)

    def quarry(self,s,obs,log):
        result = super().quarry(s,obs,log)
        if self.task in DAY and result[0]=='dig_down':
            # Keep searching exposed faces. A vertical mine can trap the player
            # and also consumes the course tracker's first dig anchor.
            self.shaft_start = None
            self.bore = 0
            return self.travel(s),'goal:navigation'
        return result

    def schedule(self,s,obs,log):
        if self.task not in DAY:
            return super().schedule(s,obs,log)
        self.day_log = log
        try:
            if self.mem.ticks >= PREPARE or self.hut.active:
                if s['air'] < 300 or self.mem.ticks < self.dry:
                    return self.move(),'recovery/leave_water'
                if s['meat'] and s['food'] <= 18:
                    for action,route in (('equip_meat','food/equip'),('eat','food/consume')):
                        if obs['mask'][MACRO_INDEX[action]]:
                            return action,route
                return self.shelter(s,obs)
            return super().schedule(s,obs,log)
        finally:
            self.day_log = None

    def shelter(self,s,obs):
        if self.task in DAY and self.mem.ticks < PREPARE and not self.hut.active:
            self.site = None
            if s['air'] < 300 or self.mem.ticks < self.dry:
                return self.move(),'recovery/leave_water'
            if s['life'] > CONFIG['life_enter']:
                if s['wooden_sword'] and s['wooden_pickaxe']:
                    if obs['mask'][MACRO_INDEX['equip_sword']]:
                        return 'equip_sword','crafting/make_tools'
                    return self.hunt(s,obs,self.day_log)
                if self.wood_count < 3:
                    return self.wood(s,obs,self.day_log)
                return self.craft(s,obs,self.day_log)
        self.site = self.hut.m.shaft or s['pos']
        self.mode = 'shelter'
        return self.hut.choose(s,bool(obs['mask'][MACRO_INDEX['seal_above']]),
                               self.mem.ticks,self.routes['manager'])


def revised(agent):
    if not isinstance(agent,Final):
        raise TypeError('Expected Agent 3 Final')
    agent.__class__ = RevisedFinal
    agent.reset()
    return agent

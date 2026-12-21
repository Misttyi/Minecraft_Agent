"""V11: task-specific inference only. No changes to V8, training, or scoring."""
import math
from types import MappingProxyType

import numpy as np

from mc_rl import agent4_v8 as v8
from mc_rl.agent4_shelter_v2 import SiteAwareFinal, level_ground, water_view
from mc_rl.agent4_v5 import Specialist, angle
from mc_rl.agent4_v5_vision import blocks, components
from mc_rl.agent4_v6 import P0, PICK
from mc_rl.macros import MACRO_INDEX
from mc_rl.survival_manager import depth, distance

WEIGHT, SHA256 = v8.WEIGHT, v8.SHA256
resolution = v8.resolution
CHANGED = ('hunt', 'eat', 'nightfall', 'torch')
ROUTES = MappingProxyType({k: ('v11' if k in CHANGED else r) for k, r in v8.ROUTES.items()})


def load_agent(task='survive_day'):
    agent = v8.load_agent(task)
    if task not in CHANGED:
        return agent
    cls = {'hunt': Food, 'eat': Food, 'nightfall': Dusk, 'torch': Ore}[task]
    if type(agent) is not cls.__bases__[0]:
        raise TypeError('Unexpected V8 base')
    agent.__class__ = cls
    agent.reset()
    return agent


def loot_candidate(rgb, recent):
    """Small ground-level meat coloured components. Side hits justify a glance only."""
    a = blocks(rgb)
    r, g, b = a.transpose(2, 0, 1)
    red = (r > 85) & (r > 1.48*g) & (r > 1.32*b) & (b > 20)
    pale = (np.ptp(a, axis=2) < 38) & (a.mean(2) > 112)
    found = []
    for x, y, u, v, n in components(red):
        dx, dy = (x+u)/2-32, (y+v)/2-32
        if not (2 <= u-x <= 7 and v-y <= 5 and 3 <= n <= 20 and 30 <= y <= 53):
            continue
        spot = np.s_[y:v, x:u]
        # Very saturated solid red blooms give too many false pickups.
        mid = a[spot][red[spot]].mean(0)
        if mid[1] < 24 or (mid[0] > 180 and mid[1] < 42):
            continue
        roi = np.s_[max(0,y-4):v+4,max(0,x-6):u+6]
        adjacent = int(pale[roi].sum()) >= 3
        if not recent and (dy < 4 or not adjacent or n > 14):
            continue
        if recent and abs(dx) > 13 and not adjacent:
            continue
        if red[roi].sum() > n+12:
            continue
        found.append((abs(dx)+.45*abs(dy-5)-2*adjacent, dx, dy, adjacent))
    return min(found, default=None)


class Food(Specialist):
    def reset(self):
        super().reset()
        self.loot_end = self.loot_cool = -1
        self.loot_heading = self.drop_seen = self.food_stock = None
        self.loot_misses = self.loot_moves = 0
        self.loot_jump = False
        self.last_bank_check = self.bank_yaw = None
        self.last_strike_view = None

    def end_pickup(self, t, delay):
        self.loot_end = self.loot_until = -1
        self.loot_cool = t+delay
        self.loot_heading = self.drop_seen = None
        self.pick_steps = self.loot_moves = self.loot_misses = 0
        self.loot_jump = False

    def _choose_phase1(self, d, obs, s, log):
        t = self.mem.ticks
        if self.food_stock is not None and s['meat'] is not None and s['meat'] > self.food_stock:
            self.end_pickup(t, 8)
            self.sight = None
            log['loot_gain'] = s['meat']-self.food_stock
        self.food_stock = s['meat']
        if (s['air'] < 300 or d.skill_id == 'combat' or
                d.phase_id in ('restore_air','leave_water') or self.brake):
            self.end_pickup(t, 24)
        wet = s['air'] < 300 or d.phase_id in ('restore_air','leave_water')
        if wet and s.get('pos') is not None:
            # Keep jumping to breathe. A blocked bank needs a new course.
            prev = self.last_bank_check
            if prev is None or t-prev[0] >= 40:
                if prev and distance(s['pos'], prev[1]) < .8:
                    self.bank_yaw = (t+32, s['yaw']+78)
                self.last_bank_check = t, tuple(s['pos'])
            if self.bank_yaw and t < self.bank_yaw[0]:
                self.dry = t+24
                self.brake = False
                self.fine = (float(np.clip(-s['pitch']-12,-35,35)),
                             float(np.clip(angle(self.bank_yaw[1]-s['yaw']),-55,55)))
                log['v11'] = 'blocked_bank'
                return self.direct(obs, log, 'forward_jump','recovery/restore_air','swim_out')
        else:
            self.last_bank_check = self.bank_yaw = None
        return super()._choose_phase1(d, obs, s, log)

    def follow_meat_drop(self, s, obs, log):
        t = self.mem.ticks
        if self.loot_end >= 0 and t >= self.loot_end:
            self.end_pickup(t, 64)
        if (t < max(self.dry, self.loot_cool) or s['air'] < 300 or
                water_view(obs['pov']) or s['life'] < 7):
            return None
        recent = 0 < t-self.strike_tick <= 48
        active = self.loot_heading is not None
        dot = loot_candidate(self.native, recent or active)
        if dot is not None:
            _, x, y, pale = dot
            heading = s['yaw']+math.degrees(math.atan(x/14.92))
            log['drop_xy'] = [x, y]
            if active and abs(angle(heading-self.loot_heading)) > 31:
                dot = None
        if dot is not None:
            prev = self.drop_seen
            matched = prev and t-prev[0] <= 32 and abs(angle(heading-prev[1])) < 18
            self.drop_seen = (t, heading)
            if not active:
                # A peripheral drop with a pale neighbour may be wool and meat.
                # Recheck after the turn before advancing on a detached object.
                struck = recent and (self.flash or pale) and abs(x) < 10
                if not (struck or matched):
                    if abs(x) > 8 and pale:
                        if prev and t-prev[0] <= 16:
                            return None
                        log['v11'] = 'inspect_ground'
                        return self.aim_delta(s, angle(heading-s['yaw']), 0, 'hunting/track', 50)
                    return None
                self.loot_end = t+40
                self.sight = self.lock = None
                self.turn_count = self.focus_run = 0
                self.loot_moves = self.loot_misses = 0
                self.loot_jump = False
            self.loot_heading = heading
            self.loot_misses = 0
        elif active:
            self.loot_misses += 1
            if self.loot_misses > 2:
                self.end_pickup(t, 32)
                return None
        else:
            return None
        log['veto'] = 'pickup_priority'
        log['red_feedback'] = bool(self.flash) if self.pending == 'attack' else None
        offset = angle(self.loot_heading-s['yaw'])
        if abs(offset) > 10:
            log['v11'] = 'face_drop'
            return self.aim_delta(s, offset, 0, 'hunting/track', 48)
        jump = self.blocked and self.loot_moves and not self.loot_jump
        if jump:
            self.loot_jump = True
        if self.loot_jump and not jump and self.blocked >= 2:
            self.end_pickup(t, 48)
            return None
        self.loot_moves += 1
        self.fine = (float(np.clip(22-s['pitch'], -14, 14)), offset)
        log['v11'] = 'step_up_drop' if jump else 'walk_to_drop'
        return ('forward_jump' if jump else 'forward'), 'hunting/pickup'

    def hunt(self, s, obs, log):
        # A locked pickup takes precedence over the legacy strike/abandon branches.
        result = self.follow_meat_drop(s, obs, log)
        if result is not None:
            return result
        # A second attack from the same spot at a static patch is unlikely to
        # help. Take a short approach and reacquire instead of hitting bark.
        t = self.mem.ticks
        center = self.native[72:120,72:120].astype(np.int16)
        if (self.pending == 'attack' and not self.flash and t-self.strike_tick <= 24
                and self.last_strike_view is not None and self.strike_positions
                and distance(s['pos'],self.strike_positions[-1][1]) < .35
                and np.abs(center-self.last_strike_view).mean() < 6):
            self.sight = self.lock = None
            log['v11'] = 'static_target_recheck'
            if self.blocked or water_view(obs['pov']):
                return 'turn_right_big','goal:navigation'
            return 'forward','hunting/approach'
        result = super().hunt(s, obs, log)
        if result[0] == 'attack':
            self.last_strike_view = center
        return result


class Dusk(SiteAwareFinal):
    """Prepare once resources are secured, still allow emergency exits at any time."""
    def reset(self):
        super().reset()
        self.ready_at = self.mouth = self.last_health = None
        self.injured_until = -1
        self.local_wall = self.local_seals = self.settle = 0
        self.has_table = False

    def _choose_phase1(self, d, obs, s, log):
        if self.last_health is not None and s['life'] < self.last_health:
            self.injured_until = self.mem.ticks+160
        self.last_health = s['life']
        return super()._choose_phase1(d, obs, s, log)

    def schedule(self, s, obs, log):
        t = self.mem.ticks
        self.has_table |= bool(s['crafting_table'] or s['table_near'])
        ready = self.wood_count >= 3 and self.has_table
        urgent = t >= 9000 or s['life'] <= 10 or (t < self.injured_until and s['life'] <= 14)
        if not (ready or urgent or self.ready_at is not None or self.hut.active):
            return super().schedule(s, obs, log)
        if self.ready_at is None:
            self.ready_at = t
        if s['air'] < 300 or t < max(self.dry, self.wet_until) or s.get('wet') is True:
            log['v11'] = 'dry_ground'
            return self.seek_ground(s)
        if s['food'] <= 17 and s['meat']:
            for name, route in [('equip_meat','food/equip'),('eat','food/consume')]:
                if obs['mask'][MACRO_INDEX[name]]:
                    return name, route
        # Finish the short crafting chain if practical. A pick helps in stone.
        if (ready and not urgent and self.mouth is None and t-self.ready_at < 224
                and not s['wooden_pickaxe']):
            log['v11'] = 'finish_tools'
            return self.craft(s, obs, log)
        if (self.mouth is None and obs['mask'][MACRO_INDEX['equip_pickaxe']]
                and self._same_macro < 2):
            log['v11'] = 'pick_for_rock'
            return 'equip_pickaxe','crafting/make_tools'
        return self.prepare_site(s, obs, log)

    def prepare_site(self, s, obs, log):
        h, t = self.hut, self.mem.ticks
        p = tuple(s['pos'])
        self.mode = 'shelter'
        if not h.active:
            if self.wet_view or s.get('wet') is True:
                log['v11'] = 'avoid_water'
                return self.seek_ground(s)
            self.site_checks += 1
            stable = (self.site_probe is not None and math.dist(self.site_probe, p) < .14
                      and level_ground(p[1]))
            self.site_probe = p
            self.stable = self.stable+1 if stable else 0
            if self.stable < 2:
                if self.site_checks % 6 == 0 and not stable:
                    self.site_checks = 0
                    return self.seek_ground(s)
                log['v11'] = 'settle_on_dry_ground'
                return 'sneak','shelter/site'
            self.site_probe = None
            self.stable = 0
            h.active = True
            h.m.shaft = self.site = p
            if self.mouth is None:
                self.mouth = p
        can = bool(obs['mask'][MACRO_INDEX['seal_above']])
        if self.mouth is not None:
            log['mouth_drift'] = round(distance(p, self.mouth), 3)
        d = depth(h.m, s)
        if d is not None and d >= 2 and not h.replan and h.sealed_at is None:
            # Stay in the original shaft. Allow the last mined block to arrive.
            if not can and self.settle < 3:
                self.settle += 1
                log['v11'] = 'wait_for_material'
                return 'sneak','shelter/verify'
            if not can and self.local_wall < 4:
                a = ('look_level','chop','sneak','sneak')[self.local_wall]
                self.local_wall += 1
                log['v11'] = 'source_local_block'
                return a,'shelter/verify'
            if can and (d >= 2.65 or h.digs >= 3) and self.local_seals < 4:
                self.local_seals += 1
                h.attempts = self.local_seals
                log['v11'] = 'seal_same_shaft'
                return 'seal_above','shelter/seal'
        if h.replan or h.m.rejected_site is not None:
            h.movement_result(s)
            if not h.active:
                self.local_wall = self.local_seals = self.settle = 0
                return 'sneak','shelter/site'
        log['v11'] = 'verify_or_dig'
        return h.choose(s, can, t, self.routes['manager'])


def rock_view(rgb):
    # Central ~18 degrees. Normalize illumination so dark underground faces
    # are comparable with surface stone without brightening the model input.
    n = len(rgb)
    k = n//8
    a = rgb[n//2-k:n//2+k, n//2-k:n//2+k].astype(np.float32)
    gray = a.mean(-1)
    light = float(np.percentile(gray, 75))
    normalized = gray / max(6.,light)
    flecks = normalized < .54
    edges = sum(np.count_nonzero(np.diff(flecks,axis=i)) for i in (0,1))
    rock = (7 <= light < 180 and (np.ptp(a,axis=2) < 16).mean() > .83
            and .045 < flecks.mean() < .42 and edges > k*4)
    return normalized, bool(rock)


class Ore(P0):
    """Keep V6 crafting and tool replacement. Check the face after each chop."""
    def reset(self):
        super().reset()
        self.cut = None
        self.collect_until = self.scan_after = -1
        self.collect_from = None
        self.ore_walks = 0

    def _choose_phase1(self, d, obs, s, log):
        if (s['air'] < 300 or d.skill_id == 'combat' or
                d.phase_id in ('restore_air','leave_water') or s['hand'] != PICK):
            self.cut = self.collect_from = None
            self.collect_until = -1
        if s['coal'] and self.cut is not None:
            log['v11'] = 'coal_in_inventory'
            self.cut = self.aim_ore = None
        return super()._choose_phase1(d, obs, s, log)

    def quarry(self, s, obs, log):
        t = self.mem.ticks
        if s['hand'] != PICK or s['air'] < 300 or t < self.dry or s['coal']:
            self.cut = None
            return super().quarry(s, obs, log)
        self.mine_started = True
        current, speckled = rock_view(self.native)
        if self.cut is not None and self.pending == 'chop':
            prior, stone, xp, n, stamp = self.cut
            self.cut = None
            diff = float(np.abs(current-prior).mean())
            changed = diff > .12
            gained = s['cobblestone'] > stone
            ore_hint = (s.get('xp') or 0) > xp
            log['rock_delta'] = round(diff,4)
            if (t-stamp <= 56 and not gained and not ore_hint and not changed
                    and n < 2 and speckled and abs(s['pitch']) < 62):
                self.cut = current,stone,xp,n+1,t
                log['v11'] = 'finish_face'
                return 'chop','gathering/harvest'
            if ore_hint or (not gained and changed and (speckled or self.aim_ore is not None)):
                self.collect_until = t+16
                self.collect_from = tuple(s['pos'])
                self.ore_walks = 0
            if self.aim_ore is not None:
                self.aim_ore = None
                self.mine_plan.clear()
                self.ore_pause = t+72
                if not gained and not changed and not ore_hint:
                    # Do not start a new cycle against a static shadow.
                    self.scan_after = t+96
                    log['v11'] = 'change_face'
                    return 'turn_right_big','gathering/locate'
                if gained:
                    # Retain the original advance into cleared stone.
                    self.collect_until = t+8
                    self.collect_from = tuple(s['pos'])
                    self.ore_walks = 0
        if t < self.collect_until and self.collect_from is not None:
            p = self.collect_from
            if (not water_view(obs['pov']) and s['y'] >= p[1]-.65
                    and (not self.ore_walks or .18 < distance(p,s['pos']) < 1.25)):
                self.ore_walks += 1
                log['v11'] = 'recover_drop'
                return 'forward','gathering/pickup'
            self.collect_until = -1
        if (speckled and self.aim_ore is None and t >= max(self.scan_after,self.ore_pause)
                and abs(s['pitch']) <= 47 and s['cobblestone'] and not self.guard.recovery
                and self.pending in ('look_level','turn_right_big','turn_left_big','look_down')):
            self.scan_after = t+220
            log['v11'] = 'dark_face'
            result = 'chop','gathering/harvest'
        else:
            result = super().quarry(s, obs, log)
        if result[0] == 'chop':
            self.cut = current,s['cobblestone'],s.get('xp') or 0,1,t
        return result

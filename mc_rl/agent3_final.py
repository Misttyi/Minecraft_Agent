"""Agent 3 final controller. Frozen DAgger1.4 weights and M1.3 safety logic."""
from copy import deepcopy
import math

import numpy as np

from mc_rl.dagger14 import Agent14, Progress, ROOT14, SHA, wrap
from mc_rl.dagger14_memory import Temporal, encoder
import torch
from mc_rl.agent3_actions import resolve
from mc_rl.phase32 import LOCATE, file_sha
from mc_rl.macros import MACRO_INDEX, MACROS
from mc_rl.survival_manager import (Memory, CONFIG, depth, three_deep, distance,
                                    start_recovery, recovery_step)
from mc_rl.tasks import TASK_NAMES
from scripts.dagger12_eval import load_dagger12

ROOT = ROOT14.parent / "agent3_final"
TURNS = ("turn_left", "turn_right", "look_up", "look_down")


class Target:
    """A short-lived public visual hypothesis, never an entity identity."""
    def __init__(self):
        self.previous = None
        self.confirmed = False

    def observe(self, pov, state, tick, grid):
        value, x, y, _, _, route = grid[:6]
        if value < (.25, 1.55, .5)[route]:
            self.previous = None
            self.confirmed = False
            return
        px, py = round(31.5+2*x), round(31.5+2*y)
        patch = pov[max(0,py-3):py+4,max(0,px-3):px+4].astype(float)
        desc = np.r_[patch.mean((0,1)), patch.std((0,1))]
        yaw = state["yaw"] + math.degrees(math.atan(x/7.46))
        pitch = state["pitch"] + math.degrees(math.atan(y/7.46))
        self.confirmed = False
        if self.previous:
            r,t,p,a,b,f = self.previous
            self.confirmed = bool(route == r and 0 < tick-t <= 56 and
                math.dist(state["pos"],p) < 2.6 and abs(wrap(yaw-a)) < 22 and
                abs(pitch-b) < 25 and abs(desc-f).mean() < 30)
        self.previous = (route,tick,state["pos"],yaw,pitch,desc)


def opening(grid, pitch, confirmed):
    """Only evaluates a proposed *first* chop. Never cancel the second swing."""
    peak, x, y, advice, center, _, contact = grid[:7]
    if advice in TURNS and contact <= 0:
        if advice == "look_up" and pitch <= -75 or advice == "look_down" and pitch >= 60:
            return "look_level"
        return advice
    if contact > 0:
        return "chop"
    # A negative logit cannot be bypassed by a single high spatial response.
    if confirmed and advice == "chop" and center > .7 and abs(x) < 2 and abs(y) < 2:
        return "chop"
    if abs(x)>1 and abs(x)>=abs(y):
        return "turn_right" if x>0 else "turn_left"
    if abs(y)>1 and -75<pitch<60:
        return "look_down" if y>0 else "look_up"
    return "forward" if abs(pitch)<28 else "look_level"


class Shelter:
    """Local shaft origin and a per-site retry budget spanning seal and verify."""
    def __init__(self):
        self.m = Memory("agent3", "measured")
        self.last_dig_start = None
        self.local_rechecks = 0
        self.local_candidate = None
        self.digs = self.attempts = 0
        self.verified = False
        self.finished = False
        self.sealed_at = None

    def observe(self, s, pending, consumed, count):
        if not s.get("pos"):
            return
        if self.m.shaft and depth(self.m,s) is None:
            self.m.shaft = None
            self.sealed_at = None
        self.local_candidate = self.last_dig_start if pending=="dig_down" else None
        self.last_dig_start = None
        if pending=="seal_above" and consumed and count and not s["sky"] and three_deep(self.m,s):
            self.sealed_at = s["pos"]

    def digging(self, s):
        self.last_dig_start = tuple(s["pos"])
        if self.m.shaft is None or depth(self.m,s) is None:
            self.m.shaft = tuple(s["pos"])

    def relocate(self, s, limits):
        self.m.rejected_site = s["pos"]
        self.m.shaft = None
        self.attempts = self.digs = 0
        self.verified = False
        step = start_recovery(self.m,"shelter","shelter_relocate",limits)
        if step is None:
            self.finished = self.m.shelter_relocate_exhausted = True
            return "sneak","survival/hold_night"
        return self.move(s,limits)

    def move(self,s,limits):
        i = limits["recovery_macros"] - self.m.recovery_remaining - 1
        turn = "turn_right_big" if self.m.recovery_attempts["shelter"]==1 else "turn_left_big"
        first = "look_level" if abs(s["pitch"] or 0)>CONFIG["level_pitch"] else turn
        return (first,"forward_jump",turn,"forward")[i],"recovery/reorient"

    def choose(self,s,can_seal,tick,limits):
        self.m.tick = tick
        # A second dig can cross the upper depth bound from the original
        # mouth but be exactly three blocks from the final local dig.
        if self.local_candidate is not None:
            total = depth(self.m,s)
            if total is not None and total>CONFIG["depth_max"]:
                original = self.m.shaft
                self.m.shaft = self.local_candidate
                if three_deep(self.m,s):
                    self.local_rechecks += 1
                else:
                    self.m.shaft = original
        self.local_candidate = None
        if self.finished or (self.sealed_at is not None and not s["sky"] and
                             math.dist(self.sealed_at,s["pos"]) <= CONFIG["shaft_radius"]):
            return "sneak","survival/hold_night"
        if self.m.recovery_goal=="shelter" and recovery_step(self.m):
            return self.move(s,limits)
        if self.m.rejected_site:
            if distance(self.m.rejected_site,s["pos"]) < CONFIG["shaft_radius"]:
                return self.relocate(s,limits)
            self.m.rejected_site = None
        current = depth(self.m,s)
        if (self.attempts >= 4 or self.digs >= 6 or
                (current is not None and current>CONFIG["depth_max"])):
            return self.relocate(s,limits)
        if three_deep(self.m,s):
            if not can_seal:
                return self.relocate(s,limits)
            if self.attempts == 2 and not self.verified:
                self.verified = True
                return "sneak","shelter/verify"
            self.attempts += 1
            return "seal_above","shelter/seal"
        self.digging(s)
        self.digs += 1
        return "dig_down","shelter/dig"


class Feedback(Progress):
    """Stop a surface escape at measured displacement, then use live sensing."""
    def __init__(self):
        super().__init__()
        self.origin = None
        self.commit = False
        self.reopened = 0

    def step(self,s,previous,route):
        if self.commit and previous=="chop" and route==0:
            return None
        if (self.recovery and route!=2 and self.origin is not None and
                distance(self.origin,s["pos"]) >= 3.5):
            self.recovery.clear()
            self.reopened += 1
        result = super().step(s,previous,route)
        if result=="look_level":
            self.origin = tuple(s["pos"])
        return result


class Final(Agent14):
    def reset(self):
        super().reset()
        self.hut = Shelter()
        self.guard = Feedback()
        self.target = Target()
        self.last_transition = None
        self.stock = None
        self.mode = "search"
        self.aim_retries = 0

    def __call__(self,obs,env,*,tick=None,terminal=False):
        self.last_transition = None
        cmd = super().__call__(obs,env,tick=tick,terminal=terminal)
        if self.last_transition is not None:
            if self.pending != MACROS[self.last_transition.action]:
                raise RuntimeError("post-sampling action mismatch")
        return cmd

    def _choose_phase1(self,d,obs,s,log):
        self.hut.observe(s,self.pending,log["evidence"]["placement_consumed"],self.mem.sealed)
        danger = d.skill_id=="combat" or d.phase_id in ("restore_air","leave_water") or s["air"]<290
        stock = (s["log"],s["meat"],s["coal"])
        gain = self.stock is not None and any(a>b for a,b in zip(stock,self.stock))
        self.stock = stock
        if gain or danger:
            self.target = Target()
            self.lock = None
            self.aim_retries = 0
            self.finish = False
        self.mode = "verified" if gain else "safety" if danger else "schedule"
        action,source = super()._choose_phase1(d,obs,s,log)
        if action=="dig_down" and s["pos"] is not None:
            self.hut.digging(s)
        log.update(stage=self.mode,resource_gain=gain,site_attempts=self.hut.attempts,
                   paired_view=self.target.confirmed)
        final = resolve(self,obs,log,action)
        if log["actor_eligible"]:
            source = "sampled"
        elif log.get("veto"):
            source = "controller"
        return final,source

    def shelter(self,s,obs):
        # M1.3 may temporarily back off a water recovery. Never interpret a
        # single intervening dispatch as proof the agent can safely dig.
        recent_water = any(
            0 < self.mem.ticks-b["tick"] <= 120 and
            b["requested"].phase_id in ("leave_water","restore_air")
            for b in self.boundaries[-17:])
        if recent_water and self.hut.sealed_at is None:
            self.mode = "dry_site"
            self.hut.m.shaft = None
            self.hut.local_candidate = None
            if self.blocked:
                self.blocked = 0
                return "turn_right_big","recovery/leave_water"
            return "forward_jump","recovery/leave_water"
        # Discard any synthetic anchor constructed from remote quarry altitude.
        self.site = self.hut.m.shaft or s["pos"]
        self.mode = "shelter"
        return self.hut.choose(s,bool(obs["mask"][MACRO_INDEX["seal_above"]]),
                               self.mem.ticks,self.routes["manager"])

    def enter(self,s,obs,log,route):
        if self.frames and (self.frames[-1][0]+1!=self.mem.decisions or self.frames[-1][1]!=route):
            self.target = Target()
        self.guard.commit = self.finish and self.mem.ticks!=self.last_gain
        forced = super().enter(s,obs,log,route)
        if forced:
            self.mode = "relocate"
            self.target = Target()
            self.aim_retries = 0
        return forced

    def infer(self,obs,log,route):
        fresh = self.trace is None
        result = super().infer(obs,log,route)
        if fresh:
            self.target.observe(obs["pov"],self.state14,self.mem.ticks,log["grid"])
            if not self.target.confirmed and log["grid"][8]:
                # Expire an uncorroborated directional prior for the next frame.
                self.lock = None
        return result

    def wood(self,s,obs,log):
        continuation = self.finish and self.pending=="chop" and self.mem.ticks!=self.last_gain
        action,route = super().wood(s,obs,log)
        if action=="chop" and not continuation and "grid" in log:
            allowed = opening(log["grid"],s["pitch"] or 0,self.target.confirmed)
            if allowed!="chop":
                self.finish = False
                self.aim_retries += 1
                log["veto"] = "reacquire_before_chop"
                if self.aim_retries>=5:
                    self.aim_retries = 0
                    self.lock = None
                    self.target = Target()
                    self.exit_plan = ["turn_right_big","forward_jump","forward_jump"]
                    allowed = "look_level"
                action,route = allowed,LOCATE
        if action=="chop":
            self.aim_retries = 0
            self.mode = "continue" if continuation else "contact"
        elif route=="gathering/pickup":
            self.mode = "pickup"
        elif route==LOCATE:
            self.mode = "align" if action in TURNS else "approach"
        elif self.mode!="relocate":
            self.mode = "search"
        return action,route

    def hunt(self,s,obs,log):
        result = super().hunt(s,obs,log)
        if self.mode!="relocate":
            self.mode = result[1]
        return result

    def quarry(self,s,obs,log):
        result = super().quarry(s,obs,log)
        if self.mode!="relocate":
            self.mode = result[1]
        return result


def load_agent(task="survive_day", *, sample_moves=False):
    """Default is deterministic. Optional actor controls eligible movement only."""
    if task not in TASK_NAMES:
        raise ValueError(task)
    path = ROOT14/"bc.pt"
    if file_sha(path)!=SHA:
        raise ValueError("wrong frozen DAgger1.4 checkpoint")
    base = load_dagger12()
    agent = Final(base.policy,task=task,dispatch=base.dispatch,routes=base.routes)
    agent.spatial = encoder()
    agent.temporal = Temporal()
    agent.temporal.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    agent.temporal.eval().requires_grad_(False)
    agent.sample_moves = sample_moves
    agent.actor = deepcopy(agent.temporal).requires_grad_(True).eval() if sample_moves else None
    agent.decision_limit = 4000
    return agent

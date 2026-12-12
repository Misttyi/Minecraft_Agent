"""Phase 3 skill scheduling on top of the pinned DAgger1.2 agent."""
import math
import torch

from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import MACRO_INDEX, MACRO_TABLE
from mc_rl.phase3_bc import ActionBC
from mc_rl.skill_bc import route_mask
from mc_rl.phase2_dagger.evaluate import file_sha, read_json
from scripts.dagger12_eval import load_dagger12, PATHS
from scripts.phase1_1_bc import RecordedAgent


class Skills(RecordedAgent):
    def reset(self):
        super().reset()
        self.anchor = self.site = self.last_pos = None
        self.blocked = self.seeks = self.turns = self.strikes = 0
        self.wood_count = self.last_log = self.swings = 0
        self.mine_stage = self.mine_steps = 0
        self.placed = self.evade = self.build = 0
        self.plan = []

    def _choose_phase1(self, decision, obs, state, log):
        s = state
        if s["pos"] is None or decision.skill_id == "combat" or decision.phase_id in (
                "restore_air", "leave_water"):
            return super()._choose_phase1(decision, obs, s, log)
        x, y, z = s["pos"]
        if self.last_pos and self.pending in ("forward", "forward_jump", "sprint_jump"):
            dx, dz = x-self.last_pos[0], z-self.last_pos[2]
            self.blocked = self.blocked+1 if math.hypot(dx,dz)<.35 else 0
        self.last_pos = s["pos"]
        if s["log"] > self.last_log:
            self.wood_count += s["log"]-self.last_log
            self.swings = self.seeks = 0
        self.last_log = s["log"]
        result = self.schedule(s, obs, log)
        if result is None:
            return super()._choose_phase1(decision, obs, s, log)
        action, route = result
        effective = route_mask(route, obs["mask"], self.routes)
        if not effective[MACRO_INDEX[action]]:
            raise ValueError((action, route, self.mem.ticks))
        learned = "grid" in log or "prior" in log
        log.update(course_mask=obs["mask"].tolist(), effective_mask=effective.tolist(),
                   actual_condition=route, candidate_condition=route, phase3=route,
                   bc_called=learned, bc_selected=learned, dispatch_status="phase3")
        return action, "bc" if learned else "controller"

    def schedule(self, s, obs, log):
        t = self.mem.ticks
        task = self.task
        day = task in ("survive_day", "nightfall")
        if task == "explore":
            return self.move(), "goal:navigation"
        if s["meat"] and (task == "eat" or (day and s["food"] <= 18)):
            if obs["mask"][MACRO_INDEX["equip_meat"]]:
                return "equip_meat", "food/equip"
            if obs["mask"][MACRO_INDEX["eat"]]:
                return "eat", "food/consume"
            if task == "eat":
                return self.move(), "goal:navigation"
        if task == "shelter" or (day and t>=10200):
            return self.shelter(s, obs)
        if task == "torch" or day:
            if s["torch"] and not self._torch_placed:
                if self.pending == "place_torch":
                    return "turn_right_big", "crafting/make_supplies"
                return "place_torch", "crafting/make_supplies"
            if s["coal"] and s["stick"] and not self._torch_placed:
                return "craft_torch", "crafting/make_supplies"
        prey_task = task in ("hunt","eat")
        # Reserve a contiguous pursuit window even if no trees were found.
        hunt = (prey_task and (s["wooden_sword"] or t>=1350)) or (
            day and not s["meat"] and (s["food"]<=16 or
            (s["wooden_sword"] and s["wooden_pickaxe"] and t<6800) or 6800<=t<8550))
        if hunt:
            if obs["mask"][MACRO_INDEX["equip_sword"]]:
                return "equip_sword", "crafting/make_tools"
            return self.local(s, obs, log, True)
        if (task == "torch" or (day and 8550<=t<9670 and s["life"]>=16 and s["food"]>=16
                and not self._torch_placed)) and s["wooden_pickaxe"]:
            if obs["mask"][MACRO_INDEX["equip_pickaxe"]]:
                return "equip_pickaxe", "crafting/make_tools"
            return self.mine(s)
        if day and s["wooden_sword"] and s["wooden_pickaxe"]:
            return None
        required = 5 if task=="wood" else 2 if prey_task else 3
        if self.wood_count < required:
            return self.local(s, obs, log, False)
        if task == "wood":
            return self.local(s, obs, log, False)
        return self.craft(s, obs, log)

    def craft(self, s, obs, log):
        task = self.task
        self.build += 1
        if self.build % 18 == 0:
            self.mem.table_pos = None
        if s["log"]:
            return "craft_planks", "crafting/process_materials"
        if not s["stick"] and s["planks"]>=2:
            return "craft_stick", "crafting/process_materials"
        if s["crafting_table"]:
            if self.pending == "place_table":
                self.placed += 1
                return ("back" if self.placed%3==1 else "turn_right_big"), "crafting/place_table"
            return "place_table", "crafting/place_table"
        if not s["table_near"] and s["planks"]>=4:
            return "craft_table", "crafting/make_table"
        for action in ("craft_sword","craft_pickaxe","equip_sword"):
            if (action=="craft_sword" and (task=="torch" or s["wooden_sword"])) or (
                    action=="craft_pickaxe" and s["wooden_pickaxe"]):
                continue
            if obs["mask"][MACRO_INDEX[action]]:
                if action == self.pending and self._same_macro >= 2:
                    return "back", "crafting/return_table"
                return action, "crafting/make_tools"
        return self.local(s,obs,log,False)

    def move(self):
        if self.blocked:
            self.blocked = 0
            return "turn_right_big"
        return "sprint_jump"

    def shelter(self,s,obs):
        if self.mem.sealed and not s["sky"]:
            return "sneak", "survival/hold_night"
        if self.site is None:
            self.site = s["pos"]
        self.evade += 1
        depth = self.site[1]-s["y"]
        if depth >= 2.75 and obs["mask"][MACRO_INDEX["seal_above"]]:
            if self.pending == "seal_above" and self._same_macro>=4:
                return "sneak", "shelter/verify"
            return "seal_above", "shelter/seal"
        if self.evade > 10 or depth>5:
            return None
        return "dig_down", "shelter/dig"

    def mine(self,s):
        # Fixed-depth pilot, then alternate head and foot height sweeps.
        if self.anchor is None:
            self.anchor = s["pos"]
        self.mine_steps += 1
        pitch = s["pitch"] or 0
        if self.anchor[1]-s["y"]<9 and self.mine_steps<=9:
            return "dig_down", "gathering/harvest"
        if self.blocked>=3:
            self.blocked = 0
            self.mine_stage = 0
            return "turn_right_big", "gathering/locate"
        if self.mine_stage==0 and abs(pitch)>5:
            return "look_level", "gathering/locate"
        seq = ("chop", "look_down", "look_down", "chop", "forward")
        action = seq[self.mine_stage]
        self.mine_stage = (self.mine_stage+1)%len(seq)
        return action, "gathering/harvest"

    @torch.inference_mode()
    def local(self,s,obs,log,hunt):
        route = "goal:hunting" if hunt else "goal:gathering"
        if self.plan:
            return self.plan.pop(0), route
        if self.blocked>=2 or self.seeks>=12 or self.swings>=4:
            self.blocked = self.swings = self.seeks = self.turns = self.strikes = 0
            self.plan = ["turn_right_big","sprint_jump","sprint_jump"]
            return "look_level", route
        self.seeks += 1
        mask = route_mask(route, obs["mask"], self.routes)
        logits, fields = self.skills(torch.from_numpy(obs["pov"].copy())[None],
                         torch.tensor([int(hunt)]),torch.from_numpy(mask)[None])
        score = fields[0,int(hunt)].clone()
        # Avoid the first-person hand and HUD. Prefer a reachable, central action.
        score[11:,10:] = -99
        score[14:] = -99
        v = torch.arange(16)-8
        score -= .095*(v.abs()[None,:]+v.abs()[:,None])
        val, k = score.flatten().max(0)
        dx, dy = int(k)%16-8, int(k)//16-8
        pred = MACRO_TABLE[int(logits.argmax())][0]
        log["grid"] = [float(val),dx,dy,pred]
        pitch = s.get("pitch") or 0
        if self.pending == "chop" and not hunt and self._same_macro>=2:
            return "forward", "gathering/pickup"
        if hunt and self.strikes>=3:
            self.strikes = 0
            return "forward", "hunting/pickup"
        if abs(pitch)>50 and self.pending not in ("chop","attack"):
            return "look_level", route
        if val < (2.05 if hunt else .85):
            if abs(pitch)>19:
                return "look_level", route
            if hunt:
                return self.move(), route
            if self.blocked:
                return "turn_right_big", route
            if self.seeks%3==0:
                return "sprint_jump", route
            masked = dict(obs,mask=mask)
            prior = self.policy(masked,route)
            log["prior"] = True
            options = ("forward_jump","forward","turn_right","turn_left","turn_left_big",
                       "turn_right_big","chop")
            action = max(options,key=lambda name: prior[MACRO_INDEX[name]])
            return action,route
        if self.turns>=3:
            self.turns = 0
            return "forward_jump", route
        if abs(dx)>=2 and abs(dx)>=abs(dy)-1:
            self.turns += 1
            return ("turn_right" if dx>0 else "turn_left"),route
        if abs(dy)>=2 and abs(pitch)<46:
            self.turns += 1
            return ("look_down" if dy>0 else "look_up"),route
        self.turns = 0
        if hunt:
            if pred in ("forward", "forward_jump","sprint_jump") or self.pending=="attack":
                return "forward", "hunting/approach"
            self.strikes += 1
            return "attack", "hunting/strike"
        self.swings += 1
        return "chop", "gathering/harvest"


class Followup(Skills):
    """One bounded follow-up on fresh worlds. Same checkpoint and masks."""
    def reset(self):
        super().reset()
        self.dry_at = 0
        self.last_gain = 0
        self.stump = []
        self.heading_steps = 0
        self.prey_window = 0

    def _choose_phase1(self, decision, obs, state, log):
        if (state["air"] or 0) < 300 or decision.phase_id in ("restore_air","leave_water"):
            self.dry_at = self.mem.ticks+160
            self.stump.clear()
        if decision.skill_id == "combat":
            self.stump.clear()
        return super()._choose_phase1(decision,obs,state,log)

    def schedule(self,s,obs,log):
        day = self.task in ("nightfall","survive_day")
        t = self.mem.ticks
        if self.wood_count>self.last_gain:
            self.last_gain = self.wood_count
            # Work the adjacent trunk blocks while yaw and position are stable.
            if self.pending in ("chop","forward") and abs(s["pitch"] or 0)<12:
                self.stump = (["look_up"]*3+["chop","look_up","look_up","chop","look_level",
                              "look_level"]+["look_down"]*3+["chop","forward","look_level"])
                self.plan.clear()
        if self.task in ("hunt","eat") and not s["meat"] and not s["wooden_sword"]:
            if self.wood_count<2 and t>=1350 and t<2450 and self.wood_count==1:
                return self.local(s,obs,log,False)
            if (self.wood_count>=2 and t>=1350 and t<2800
                    and (s["log"] or s["crafting_table"] or s["planks"]>=2)):
                return self.craft(s,obs,log)
        if day and t>=8350 and not (s["meat"] and s["food"]<=18):
            if t<self.dry_at and self.site is None and t<11750:
                return self.move(),"recovery/leave_water"
            return self.shelter(s,obs)
        if day and s["wooden_sword"] and s["wooden_pickaxe"] and not s["meat"]:
            # End discretionary pursuit after a short outing, prefer dry ground.
            if not self.prey_window:
                self.prey_window = t+1400
            if t>self.prey_window and t>=6000 and t>=self.dry_at:
                return self.shelter(s,obs)
        return super().schedule(s,obs,log)

    def local(self,s,obs,log,hunt):
        if self.mem.ticks < self.dry_at:
            return self.move(),"recovery/leave_water"
        if not hunt and self.stump:
            return self.stump.pop(0),"gathering/harvest"
        if hunt:
            self.stump.clear()
            self.plan.clear()
            # In open terrain keep walking in the same direction instead of
            # completing a hexagon. Turn out only when movement fails.
            self.seeks = 0
            self.heading_steps += 1
            if self.blocked or self.heading_steps%21==0:
                return (self.move() if self.blocked else "turn_right"), "goal:hunting"
        return super().local(s,obs,log,hunt)


def load_phase3(task="survive_day", *, followup=False):
    root = PATHS["dagger12"].parents[1]/"phase3_skills"
    assert file_sha(root/"bc.pt")==read_json(root/"training.json")["sha256"]
    cp = torch.load(root/"bc.pt", map_location="cpu", weights_only=True)
    if cp["frozen"] != file_sha(PATHS["dagger12"]):
        raise ValueError("Base weights changed")
    base = load_dagger12()
    agent = (Followup if followup else Skills)(base.policy, task=task, dispatch=base.dispatch, routes=base.routes)
    agent.skills = ActionBC()
    agent.skills.load_state_dict(cp["model"])
    agent.skills.eval()
    agent.decision_limit = 4000
    return agent

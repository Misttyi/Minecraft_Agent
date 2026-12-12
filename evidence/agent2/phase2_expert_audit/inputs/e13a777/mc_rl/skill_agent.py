"""No-training SkillAgent adapter for the official 1/8-repeat evaluator."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from mc_rl.agents import MacroAgent, TRAIN_REPEAT
from mc_rl.features import MEAT_ITEMS, pov_array, snapshot, vectorize
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask, expand
from mc_rl.phase0_v2_data import ANIMAL_MEAT, VERSION, mask_logits
from mc_rl.survival_manager import CONFIG, PHASES, Decision, decide
from mc_rl.task_env import merge_action


DEFAULT_DISPATCH = Path(__file__).resolve().parents[1] / "runs/bc/phase0_manager_v2/dispatch.json"
CONTROL_ONLY = frozenset({
    ("navigation", "avoid"), ("navigation", "reacquire"), ("gathering", "locate"),
    ("recovery", "reorient"), ("combat", "assess"),
    ("survival", "plan_dusk"), ("survival", "resume_day"),
})
VISION_FLAGS = ("prey", "prey_aimed", "prey_drop", "same_target", "threat", "wet",
                "safe_site", "route_blocked", "resource_drop")
PROJECTION = {
    "life_stats": {"life": "life", "food": "food", "air": "air", "alive": "is_alive"},
    "location_stats": {"sky": "can_see_sky", "sun": "sun_brightness", "light": "light_level",
                       "pitch": "pitch"},
}


@dataclass(frozen=True)
class Dispatch:
    supported: frozenset
    hunt_windows: tuple
    strike_species: frozenset
    conditions: dict = None

    @classmethod
    def load(cls, path=DEFAULT_DISPATCH, *, condition_map=None):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["schema_version"] == "phase1.v2":
            from mc_rl.phase0_v2_data import file_sha

            path = Path(path)
            vocab_path = Path(condition_map) if condition_map is not None else path.with_name("condition_map.json")
            if file_sha(vocab_path) != data["condition_map_sha256"]:
                raise ValueError("dispatch condition mapping fingerprint mismatch")
            mapping = json.loads(vocab_path.read_text(encoding="utf-8"))["conditions"]
            entries = data["conditions"]
            if entries.keys() != mapping.keys():
                raise ValueError("dispatch condition vocabulary mismatch")
            for name, entry in entries.items():
                info = mapping[name]
                if (entry["status"] not in ("eligible", "limited", "rules")
                        or info["id"] != entry["id"]
                        or sum(info["train"].values()) != entry["train_rows"]
                        or sum(info["validation"].values()) != entry["validation_rows"]
                        or (entry["status"] == "rules") != (entry["train_rows"] == 0)
                        or (entry["status"] == "eligible" and entry["validation_rows"] == 0)):
                    raise ValueError("invalid phase 1 dispatch condition: " + name)
            supported = frozenset(tuple(name.split("/")) for name, entry in entries.items()
                                  if "/" in name and entry["status"] != "rules")
            return cls(supported, (), frozenset(), entries)
        if data["schema_version"] != VERSION or data["status"] not in ("blocked", "ready", "ready_with_gaps"):
            raise ValueError("wrong dispatch schema")
        supported = set()
        for entry in data["bc_pairs"]:
            pair = entry["skill_id"], entry["phase_id"]
            if pair in CONTROL_ONLY or pair[1] not in PHASES.get(pair[0], ()):
                raise ValueError("invalid BC phase")
            if min(entry["train_rows"], entry["validation_rows"]) <= 0:
                raise ValueError("BC phase lacks dual-side coverage")
            supported.add(pair)
        windows, species = [], set()
        for entry in data["hunt_windows"]:
            animal = entry["species"]
            lo, hi = entry["start_tick"], entry["stop_tick"]
            if (animal not in ANIMAL_MEAT or not 0 <= lo < hi <= CONFIG["hunt_until"]
                    or entry["train_worlds"] < 2 or entry["validation_worlds"] < 1
                    or entry["verified_front_pov"] is not True):
                raise ValueError("unverified hunt support")
            windows.append((animal, lo, hi))
            if entry["strike_supported"] is True:
                species.add(animal)
        if data["status"] == "blocked" and (supported or windows):
            raise ValueError("blocked release cannot dispatch learned phases")
        return cls(frozenset(supported), tuple(windows), frozenset(species))

    def hunt_support(self, tick):
        tick %= CONFIG["day_ticks"]
        animals = {species for species, start, stop in self.hunt_windows if start <= tick < stop}
        return bool(animals), animals & self.strike_species


def plain_state(raw, state):
    """Project only standard fields and keep unknowns distinct from snapshot defaults."""
    out = dict(state)
    for group, fields in PROJECTION.items():
        supplied = raw.get(group) or {}
        for output, key in fields.items():
            if supplied.get(key) is None:
                out[output] = None
    for key in ("sky", "alive", "table_near"):
        if out[key] is not None:
            out[key] = bool(out[key])
    loc = raw.get("location_stats") or {}
    out["pos"] = tuple(state[key] for key in ("x", "y", "z")) if all(
        loc.get(key) is not None for key in ("xpos", "ypos", "zpos")
    ) else None
    hand = (raw.get("equipped_items") or {}).get("mainhand") or {}
    out["hand"] = state["hand"] if hand.get("type") is not None else None
    inventory = raw.get("inventory") or {}
    for key in MEAT_ITEMS:
        if inventory.get(key) is None:
            out[key] = None
    for key, meats in (("meat", MEAT_ITEMS), ("raw_meat", ANIMAL_MEAT.values()),
                       ("cooked", tuple("cooked_" + item for item in ANIMAL_MEAT.values()))):
        out[key] = sum(out[item] for item in meats) if all(out[item] is not None for item in meats) else None
    return out


def pov_signals(detector, current, previous):
    """A detector receives RGB only; no replay metadata is passed across this boundary."""
    if detector is None:
        return {}
    detection = detector(current.copy(), None if previous is None else previous.copy())
    result = {}
    for key in VISION_FLAGS:
        value = detection.get(key)
        if isinstance(value, (bool, np.bool_)):
            result[key] = bool(value)
    species = detection.get("prey_species")
    if isinstance(species, str) and species in ANIMAL_MEAT:
        result["prey_species"] = species
    for key in ("target_range", "combat_range"):
        value = detection.get(key)
        if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value) and value >= 0:
            result[key] = float(value)
    if detection.get("resource") in ("far", "reachable", "absent"):
        result["resource"] = detection["resource"]
    return result


def fallback(decision, state, obs, memory):
    skill, phase, reason = decision.skill_id, decision.phase_id, decision.reason
    attempt = memory.decisions
    sweep = ("turn_right_big", "forward", "forward_jump", "turn_left_big")
    action = sweep[attempt % len(sweep)]
    if phase in ("reorient", "reacquire", "locate", "search") and abs(state.get("pitch") or 0) > 25:
        action = "look_level"
    if skill == "crafting" and reason.startswith("recipe_"):
        action = reason[len("recipe_"):]
    if skill == "food":
        action = {"consume": "eat", "equip": "equip_meat"}.get(phase, "sneak")
    if skill == "shelter":
        action = {"dig": "dig_down", "seal": "seal_above", "verify": "sneak"}.get(phase, action)
    if skill == "combat":
        action = "back" if attempt % 3 else "turn_right_big"
    if skill == "recovery" and phase != "reorient":
        action = "forward_jump" if attempt % 3 else "turn_right_big"
    if phase == "hold_night":
        action = "sneak"
    if not obs["mask"][MACRO_INDEX[action]]:
        action = "noop"
    if not obs["mask"][MACRO_INDEX[action]]:
        raise ValueError("no legal fallback")
    return action


class SkillAgent(MacroAgent):
    """Track each completed macro once, including only actions actually emitted."""

    def __init__(self, policy=None, *, task="survive_day", detector=None, dispatch=None, routes=None):
        self.task = task
        self.policy = policy
        self.detector = detector
        self.dispatch = Dispatch.load() if dispatch is None else dispatch
        self.routes = routes
        if (self.dispatch.conditions is None) != (routes is None):
            raise ValueError("Phase 1 requires its dispatch and route configuration together")
        super().__init__(task, pov_size=64)

    def reset(self):
        super().reset()
        self.rule_memory = None
        self.boundaries = []
        self._episode = getattr(self, "_episode", 0) + 1
        self._clock = None
        self._repeat = None
        self._awaiting = False
        self._ended = False
        self._decision = None
        self._previous_pov = None
        self._dig_origin = None
        self._placed = None
        self._placement_before = None
        self._trial_calls = Counter()
        self._torch_placed = False
        self._last_phase1 = None
        self._same_macro = 0
        self._last_life = None

    def _emit_next(self, raw, env):
        override = self.queue.pop(0)
        state = snapshot(raw, self.mem)
        item = override.get("place")
        if item and item != "none":
            self._placement_before = item, state
            self._placed = False
        if self.pending == "dig_down" and override.get("attack") and self._dig_origin is None:
            self._dig_origin = plain_state(raw, state)["pos"]
        self._awaiting = True
        if self.routes is not None:
            self.boundaries[-1]["emitted_steps"] += 1
        return merge_action(env.action_space.no_op(), override)

    def _receive_tick(self, raw, tick):
        if self._clock == "measured":
            if type(tick) is not int or tick < 0 or (self._awaiting and tick <= self.mem.ticks):
                raise ValueError("measured clock needs increasing integer ticks")
            self.mem.ticks = tick
        elif tick is not None:
            raise ValueError("cannot mix clock sources")
        elif self._awaiting:
            self.mem.ticks += self._repeat
        self._awaiting = False
        if self._placement_before:
            item, before = self._placement_before
            after = snapshot(raw, self.mem)
            inv = raw.get("inventory") or {}
            if inv.get(item) is not None and after[item] < before[item]:
                self._placed = True
                if item == "crafting_table":
                    self.mem.place_table(before)
                elif item == "furnace":
                    self.mem.place_furnace(before)
                elif self.pending == "seal_above":
                    self.mem.sealed += 1
                elif self.pending == "place_torch":
                    self._torch_placed = True
                self._placement_before = None

    def _shaft_depth(self, state):
        """Depth below the shaft mouth from standard position observations."""
        origin = self._dig_origin
        pos = state.get("pos")
        if origin is None or pos is None:
            return None
        drift = math.hypot(origin[0] - pos[0], origin[2] - pos[2])
        if drift > CONFIG["shaft_radius"]:
            return None
        return origin[1] - pos[1]

    def _choose_macro(self, decision, obs, state):
        pair = decision.skill_id, decision.phase_id
        if self.policy is not None and pair in self.dispatch.supported and pair not in CONTROL_ONLY:
            if pair not in (("hunting", "strike"), ("combat", "engage")):
                selection = obs["mask"].copy()
                selection[MACRO_INDEX["attack"]] = False
            else:
                selection = obs["mask"]
            model_obs = {key: value.copy() for key, value in obs.items()}
            logits = np.asarray(self.policy(model_obs, pair[0], pair[1]))
            return MACROS[int(np.argmax(mask_logits(logits, selection)))], "bc"
        return fallback(decision, state, obs, self.rule_memory), "controller"

    def _choose_phase1(self, decision, obs, state, log):
        from mc_rl.skill_bc import route_mask

        skill, phase = decision.skill_id, decision.phase_id
        fine = skill + "/" + phase
        coarse = {("navigation", "search"): "goal:navigation",
                  ("navigation", "approach"): "goal:navigation",
                  ("gathering", "locate"): "goal:gathering",
                  ("hunting", "find"): "goal:hunting",
                  ("shelter", "site"): "goal:shelter"}.get((skill, phase))
        if decision.reason == "gather_relocate":
            coarse = "goal:navigation"
        entries = self.dispatch.conditions
        name = coarse if coarse and entries.get(coarse, {}).get("train_rows") else fine
        status = entries.get(name, {}).get("status", "rules")
        effective = route_mask(name, obs["mask"], self.routes)
        # Attack availability also requires that the Manager selected this specific goal.
        if skill == "hunting" and not self.routes["hunt"]["enabled"]:
            effective[MACRO_INDEX["attack"]] = False
        # Site selection is BC-visible; digging and sealing stay Manager rules. Never
        # let the BC dig during site selection, especially right after an overshoot.
        if skill == "shelter" and phase == "site":
            effective[MACRO_INDEX["dig_down"]] = False
            effective[MACRO_INDEX["seal_above"]] = False
        log.update(candidate_condition=name, dispatch_status=status, actual_condition=None,
                   course_mask=obs["mask"].tolist(), effective_mask=effective.tolist(),
                   bc_selected=None, bc_called=False)

        recipe = decision.reason[7:] if decision.reason.startswith("recipe_") else None
        intended = recipe or {"dig": "dig_down", "seal": "seal_above", "consume": "eat",
                              "equip": "equip_meat"}.get(phase)
        last = self._last_phase1
        stalled = (last is not None and last["executed"] == decision and self.pending != intended
                   and intended is not None and effective[MACRO_INDEX[intended]])
        repeated = ((self._same_macro >= 5 and self.pending not in ("chop", "forward", "forward_jump"))
                    or decision.reason == "gather_stalled")
        limits = self.routes["trial"]
        exhausted = status == "limited" and (
            self._trial_calls[name] >= limits["max_macros_per_condition"] or
            sum(self._trial_calls.values()) >= limits["max_macros_per_episode"])
        revised = self.routes.get("manager")
        forced = None
        if revised:
            memory = self.rule_memory
            stalled = (recipe is not None and memory.expected_macro == recipe
                       and memory.expected_failures >= revised["recipe_attempts"])
            repeated = False
            if stalled:
                forced = intended, "recipe_attempt_limit"
            elif decision.reason in ("air_critical", "air_escape_retry"):
                forced = "forward_jump", "emergency"
            elif decision.reason == "seal_stabilize":
                forced = "sneak", "seal_stabilize"
            elif skill == "shelter" and phase in ("dig", "seal"):
                forced = intended, "shelter_build_rule"
            elif phase == "return_table" and state.get("table_offset") is not None:
                dx, _, dz = state["table_offset"]
                heading = (math.degrees(math.atan2(-dx, dz)) - state["yaw"] + 180) % 360 - 180
                action = "turn_right" if heading > 15 else "turn_left" if heading < -15 else "forward_jump"
                forced = action, "table_anchor_navigation"
            elif decision.reason == "shelter_site_rule":
                forced = "forward_jump", "site_wait_limit"
            elif decision.reason == "shelter_retry_cooldown":
                forced = "sneak", "shelter_retry_cooldown"
            elif memory.recovery_goal is not None and decision.reason == memory.recovery_reason:
                step = revised["recovery_macros"] - memory.recovery_remaining - 1
                attempt = memory.recovery_attempts[memory.recovery_goal]
                turn = "turn_right_big" if attempt == 1 else "turn_left_big"
                first = "look_level" if abs(state.get("pitch") or 0) > CONFIG["level_pitch"] else turn
                action = (first, "forward_jump", turn, "forward")[step]
                forced = action, decision.reason
            if forced is not None and effective[MACRO_INDEX[forced[0]]]:
                log["fallback_reason"] = forced[1]
                return forced[0], "controller"
        if self.policy is not None and status != "rules" and not (stalled or repeated or exhausted):
            if status == "limited":
                self._trial_calls[name] += 1
            log.update(actual_condition=name, bc_called=True)
            model_obs = {key: value.copy() for key, value in obs.items()}
            model_obs["mask"] = effective.copy()
            try:
                logits = np.asarray(self.policy(model_obs, name))
                action = MACROS[int(np.argmax(mask_logits(logits, effective)))]
            except ValueError as err:
                log["fallback_reason"] = "invalid_policy_output: " + str(err)
            else:
                log["bc_selected"] = action
                return action, "bc"
        else:
            log["fallback_reason"] = ("trial_limit" if exhausted else "no_recipe_progress" if stalled
                                      else "reposition" if repeated else "no_eligible_policy")
        if decision.reason == "gather_stalled":
            action = ("look_level" if abs(state.get("pitch") or 0) > CONFIG["level_pitch"]
                      else "turn_right_big")
            if effective[MACRO_INDEX[action]]:
                return action, "controller"
        if phase == "return_table" and state.get("table_offset") is not None:
            dx, _, dz = state["table_offset"]
            heading = (math.degrees(math.atan2(-dx, dz)) - state["yaw"] + 180) % 360 - 180
            action = ("turn_right" if heading > 15 else "turn_left" if heading < -15
                      else "forward_jump")
            if effective[MACRO_INDEX[action]]:
                return action, "controller"
        if intended is not None and effective[MACRO_INDEX[intended]]:
            return intended, "controller"
        return fallback(decision, state, {**obs, "mask": effective}, self.rule_memory), "controller"

    def __call__(self, observation, env, *, tick=None, terminal=False):
        if env is not self._env:
            self.reset()
            self._env = env
        if self._ended:
            return None
        repeat = env.action_repeat
        if repeat not in (1, 8) or self._repeat not in (None, repeat):
            raise ValueError("expected fixed action_repeat=1 or 8")
        self._repeat = repeat
        if self._clock is None:
            self._clock = "measured" if tick is not None else "accumulated"
        self._receive_tick(observation, tick)
        basic = snapshot(observation, self.mem)
        projected = plain_state(observation, basic)
        died = projected["alive"] is False or projected["life"] == 0
        terminal = terminal or died
        if self.routes is not None:
            air, life = projected["air"], projected["life"]
            danger = (air is not None and air <= CONFIG["air_critical"]) or (
                life is not None and self._last_life is not None and
                self._last_life - life >= CONFIG["damage_drop"])
            self._last_life = life
            if self.queue and danger and self._decision.skill_id not in ("recovery", "combat"):
                self.boundaries[-1]["interrupted"] = "danger_preempted"
                self.queue.clear()
        if (self.routes is not None and self.queue and self.pending == "dig_down"
                and self._dig_origin is not None):
            # dig_down expands to several low-level swings; check the new observation
            # after each one so the macro stops as soon as the shaft reaches the legal
            # sealing depth instead of running all remaining swings past depth_max.
            dig_depth = self._shaft_depth(projected)
            if dig_depth is not None and dig_depth >= CONFIG["depth_min"]:
                self.boundaries[-1]["interrupted"] = ("dig_overshot" if dig_depth > CONFIG["depth_max"]
                                                       else "dig_target_reached")
                self.boundaries[-1]["dig_depth"] = dig_depth
                self.queue.clear()
        if self.queue and not terminal:
            return self._emit_next(observation, env)
        if self.queue and terminal:
            if self.routes is None:
                self.boundaries.append({"tick": self.mem.ticks, "interrupted": self.pending})
                self.queue.clear()
                self._ended = True
                return None
            self.boundaries[-1]["interrupted"] = "episode_ended"
            self.queue.clear()
        self.mem.observe(basic)
        state = snapshot(observation, self.mem)
        obs = {"pov": pov_array(observation), "vec": vectorize(state, self.task_index), "mask": action_mask(state)}
        projected = plain_state(observation, state)
        if died:
            projected["alive"] = False
        projected.update(pov_signals(self.detector, obs["pov"], self._previous_pov))
        hunt, species = self.dispatch.hunt_support(self.mem.ticks)
        phase1_context = {}
        if self.routes is not None:
            projected.update(furnace_known=self.mem.furnace_pos is not None,
                             torch_placed=self._torch_placed)
            phase1_context = {"phase1_routes": self.routes,
                              "goal_hunting_supported": bool(
                                  self.dispatch.conditions.get("goal:hunting", {}).get("train_rows"))}
        revised = self.routes is not None and self.routes.get("manager")
        if revised and self.boundaries:
            phase1_context["macro_start"] = self.boundaries[-1]["tick"]
            phase1_context["macro_source"] = self.boundaries[-1].get("source")
            phase1_context["macro_interrupted"] = self.boundaries[-1].get("interrupted") == "danger_preempted"
        request, self.rule_memory = decide({
            "tick": self.mem.ticks, "clock": self._clock, "episode": self._episode,
            "state": projected, "obs": obs, "task": self.task, "last_macro": self.pending,
            "dig_origin": self._dig_origin, "placement_consumed": self._placed,
            "hunt_window_supported": hunt, "hunt_strike_species": species,
            **phase1_context,
        }, self.rule_memory)
        if self.rule_memory.table_recalled:
            self.mem.table_pos = None
        log = {"tick": self.mem.ticks, "clock": self._clock, "previous_macro": self.pending,
               "previous_result": deepcopy(self.rule_memory.outcome), "requested": request}
        if self.routes is not None:
            keys = ("life", "food", "air", "sky", "pos", "pitch", "yaw", "hand", "log", "planks", "stick",
                    "crafting_table", "wooden_pickaxe", "wooden_sword", "coal", "torch",
                    "cobblestone", "furnace", "cooked", "meat", "dirt", *MEAT_ITEMS)
            log.update(state={key: projected.get(key) for key in keys},
                       evidence={"placement_consumed": self._placed,
                                 "three_deep": self.rule_memory.seal_proxy,
                                 "target_range": None, "reported_hit": None},
                       diagnostics=dict(self.rule_memory.diagnostics), emitted_steps=0)
            if revised:
                log["state"].update({key: projected.get(key) for key in (
                    "sun", "light", "alive", "saturation", "table_near", "table_offset", "raw_meat",
                    "furnace_known", "furnace_near", "torch_placed")})
                log["evidence"].update(table_pos=self.mem.table_pos,
                                       shaft_origin=self.rule_memory.shaft,
                                       shade_count=self.rule_memory.shade_count)
                log["recipe_opportunity"] = self.rule_memory.before.get("recipe_opportunity")
                log["food_observation"] = {"raw": projected["food"], "snapshot": basic["food"],
                                           "manager": projected["food"]}
        self.boundaries.append(log)
        self._placement_before = self._dig_origin = self._placed = None
        if terminal:
            self._ended = True
            return None
        executed = request
        if request.phase_id in ("plan_dusk", "resume_day"):
            executed = (Decision("shelter", "site", "dispatch_dusk") if request.phase_id == "plan_dusk"
                        else Decision("navigation", "search", "dispatch_dawn"))
        elif request.phase_id == "assess":
            executed = Decision("combat", "retreat", "dispatch_assess")
        # Same-boundary transitions stay under controller ownership even if the downstream pair has BC.
        if self.routes is not None:
            if not revised and executed.phase_id in ("retreat", "restore_air") and request.reason == "air_critical":
                action, source = fallback(executed, projected, obs, self.rule_memory), "controller"
                log.update(course_mask=obs["mask"].tolist(), effective_mask=obs["mask"].tolist(),
                           fallback_reason="emergency", bc_called=False)
            else:
                action, source = self._choose_phase1(executed, obs, projected, log)
            if executed != request:
                self.rule_memory.last = executed
            self._last_phase1 = log
            self._decision = executed
            self._same_macro = (self._same_macro + 1 if action == self.pending else 1)
        elif executed == request:
            action, source = self._choose_macro(executed, obs, projected)
        else:
            action, source = fallback(executed, projected, obs, self.rule_memory), "controller_transition"
            self.rule_memory.last = executed
            self.rule_memory.entered_reason = executed.reason
            self.rule_memory.phase_tick = self.rule_memory.skill_tick = self.mem.ticks
            self.rule_memory.progress_tick = self.mem.ticks
        log.update(executed=executed, action=action, source=source)
        self.pending = action
        self.mem.last_macro = action
        self.mem.decisions += 1
        self.macros.append(action)
        self._previous_pov = obs["pov"].copy()
        self.queue = self._emit(expand(action, state, TRAIN_REPEAT), repeat)
        return self._emit_next(observation, env)

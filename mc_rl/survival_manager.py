"""Phase 0 V2 boundary rules adapted from ae1911d."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path


from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import MACRO_INDEX
from mc_rl.phase0_v2_data import ANIMAL_MEAT

CONFIG_PATH = Path(__file__).resolve().parents[1] / "runs/bc/phase0_manager_v2/config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
PHASES = {
    "navigation": ("search", "approach", "avoid", "reacquire"),
    "gathering": ("locate", "harvest", "pickup"),
    "hunting": ("find", "track", "approach", "strike", "pickup"),
    "food": ("prepare", "equip", "consume"),
    "combat": ("assess", "engage", "retreat"),
    "crafting": ("process_materials", "make_table", "place_table", "return_table",
                 "make_tools", "make_supplies"),
    "shelter": ("site", "dig", "seal", "verify"),
    "recovery": ("leave_water", "restore_air", "unstick", "reorient"),
    "survival": ("plan_dusk", "hold_night", "resume_day"),
}
MOVEMENT = {"forward", "forward_jump", "back", "sprint_jump"}
OUTPUT_ITEM = {
    "craft_planks": "planks", "craft_stick": "stick", "craft_table": "crafting_table",
    "craft_pickaxe": "wooden_pickaxe", "craft_sword": "wooden_sword", "craft_torch": "torch",
    "craft_furnace": "furnace",
}


@dataclass(frozen=True)
class Decision:
    skill_id: str
    phase_id: str
    reason: str

    def __post_init__(self):
        if self.phase_id not in PHASES.get(self.skill_id, ()):
            raise ValueError("Illegal skill/phase: " + self.skill_id + "/" + self.phase_id)


@dataclass
class Memory:
    episode: str
    clock: str
    tick: int = -1
    decisions: int = 0
    last: Decision = None
    previous_skill: str = None
    entered_reason: str = None
    phase_tick: int = 0
    skill_tick: int = 0
    progress_tick: int = 0
    before: dict = field(default_factory=dict)
    outcome: dict = field(default_factory=dict)
    suspended: Decision = None
    cooldown: dict = field(default_factory=dict)
    retries: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    damage_tick: int = None
    small_drop_tick: int = None
    retreat_start: tuple = None
    contact_clear_tick: int = None
    low_life: bool = False
    hungry: bool = False
    water_alert: bool = False
    air_count: int = 0
    water_backoff: int = 0
    stuck_moves: int = 0
    seen_prey: str = None
    seen_resource: bool = False
    table_anchor: tuple = None
    table_recalled: bool = False
    rejected_table: tuple = None
    shaft: tuple = None
    rejected_site: tuple = None
    seal_proxy: bool = False
    shade_count: int = 0
    planned_day: int = -1
    resumed_day: int = -1
    night_seen: bool = False
    skill_started_decision: int = 0
    gather_anchor: tuple = None
    gather_empty_chops: int = 0
    gather_relocate: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=8))
    recovery_goal: str = None
    recovery_reason: str = None
    recovery_attempts: dict = field(default_factory=dict)
    recovery_remaining: int = 0
    expected_macro: str = None
    expected_failures: int = 0
    placement_misses: int = 0
    controller_misses: int = 0
    site_waits: int = 0
    site_anchor: tuple = None
    site_move_failures: int = 0
    shelter_relocate_exhausted: bool = False


def can(context, macro):
    return bool(context["obs"]["mask"][MACRO_INDEX[macro]])


def count(state, item):
    return state.get(item) or 0


def change(state, before, item):
    after_value, before_value = state.get(item), before.get(item)
    if after_value is not None and before_value is not None:
        return after_value - before_value
    return None


def rose(state, before, item):
    delta = change(state, before, item)
    return delta is not None and delta > 0


def positive(delta):
    return None if delta is None else delta > 0


def fell(state, before, item):
    delta = change(state, before, item)
    return delta is not None and delta < 0


def distance(left, right):
    if left is None or right is None:
        return None
    return math.hypot(left[0] - right[0], left[2] - right[2])


def depth(memory, state):
    pos = state.get("pos")
    drift = distance(memory.shaft, pos)
    if drift is not None and drift <= CONFIG["shaft_radius"]:
        return memory.shaft[1] - pos[1]
    return None


def three_deep(memory, state):
    current = depth(memory, state)
    return current is not None and CONFIG["depth_min"] <= current <= CONFIG["depth_max"]


def sheltered(memory):
    return memory.shade_count >= CONFIG["seal_confirm_boundaries"]


def report(memory, name):
    memory.diagnostics[name] = memory.diagnostics.get(name, 0) + 1


def cool(memory, key, duration):
    memory.cooldown[key] = memory.tick + duration


def cooling(memory, key):
    return memory.tick < memory.cooldown.get(key, 0)


def settle(context, state, memory):
    before = memory.before
    action = context.get("last_macro")
    last = memory.last
    cfg = CONFIG
    outcome = {"progress": None, "success": None, "failure": None}
    memory.outcome = outcome
    memory.table_recalled = False
    if last is None:
        return

    moved = distance(before.get("pos"), state.get("pos"))
    old_depth = depth(memory, before)
    if fell(state, before, "life"):
        recent = memory.damage_tick is not None and memory.tick - memory.damage_tick <= cfg["safe_ticks"]
        if before["life"] - state["life"] >= cfg["damage_drop"] or recent:
            memory.damage_tick = memory.tick
        else:
            # A first small drop can accumulate with a second closely spaced drop.
            if memory.small_drop_tick is not None and memory.tick - memory.small_drop_tick <= cfg["safe_ticks"]:
                memory.damage_tick = memory.tick
            memory.small_drop_tick = memory.tick

    if action in MOVEMENT and last.phase_id not in ("hold_night", "prepare", "verify"):
        if moved is not None:
            memory.stuck_moves = memory.stuck_moves + 1 if moved < cfg["move_min"] else 0
    else:
        memory.stuck_moves = 0

    if memory.shaft is not None and depth(memory, state) is None and state.get("pos") is not None:
        memory.shaft = None
        memory.seal_proxy = False
    if last.skill_id == "shelter" and last.phase_id == "dig" and action == "dig_down":
        if memory.shaft is None:
            memory.shaft = context.get("dig_origin") or before.get("pos")
        new_depth = depth(memory, state)
        if new_depth is not None:
            outcome["progress"] = new_depth - (old_depth or 0) >= cfg["move_min"]

    if last.phase_id == "seal" and action == "seal_above":
        placed = context.get("placement_consumed")
        memory.seal_proxy = placed is True and three_deep(memory, state) and state.get("sky") is False
        outcome["progress"] = None if placed is None else memory.seal_proxy

    if not three_deep(memory, state) or state.get("sky") is not False:
        memory.seal_proxy = False
    life_delta = change(state, before, "life")
    steady = memory.seal_proxy and life_delta is not None and life_delta >= 0 and state.get("air") is not None
    steady = steady and state["air"] >= cfg["air_exit"] and state.get("wet") is not True
    memory.shade_count = memory.shade_count + 1 if steady else 0
    if last.phase_id == "verify" and sheltered(memory):
        outcome["progress"] = True

    if action == "place_table" and fell(state, before, "crafting_table"):
        memory.table_anchor = before.get("pos")
    # A placed crafting table is only broken and picked back up when its inventory
    # count rises without a matching craft_table action. Crafting a fresh table is
    # the one legitimate same-boundary increase and must not invalidate the anchor.
    recalled = rose(state, before, "crafting_table") and not (
        last.skill_id == "crafting" and last.phase_id == "make_table" and action == "craft_table")
    if recalled:
        memory.table_recalled = True
        memory.rejected_table = memory.table_anchor or before.get("pos")
        memory.table_anchor = None
        state["table_near"] = False
        state["table_offset"] = None
        report(memory, "table_recall")
    if last.skill_id == "crafting":
        if action in OUTPUT_ITEM:
            outcome["progress"] = positive(change(state, before, OUTPUT_ITEM[action]))
            if outcome["progress"] and last.phase_id in ("make_tools", "make_supplies"):
                outcome["success"] = True
        if last.phase_id == "place_table" and action == "place_table":
            delta = change(state, before, "crafting_table")
            outcome["progress"] = None if delta is None else delta < 0
        if last.phase_id == "return_table" and state.get("table_near") is True:
            outcome["progress"] = True
        if before.get("recipe_opportunity") and last.phase_id != "return_table":
            expected = before["recipe_opportunity"]
            if action != expected:
                report(memory, "recipe_action_not_selected")
            elif outcome["progress"] is False:
                report(memory, "recipe_action_no_effect")

    if last.skill_id == "food":
        hand = before.get("hand")
        if action == "eat" and hand in MEAT_ITEMS and change(state, before, hand) is not None and change(state, before, "food") is not None:
            ate = fell(state, before, hand) and rose(state, before, "food")
            outcome["progress"] = ate
            if ate:
                outcome["success"] = True
                memory.hungry = False
                cool(memory, "meal", cfg["retry_cooldown"])
        elif action == "equip_meat" and "hand" in state:
            outcome["progress"] = state["hand"] in MEAT_ITEMS and count(state, state["hand"]) > 0

    if last.skill_id == "gathering" and rose(state, before, "log"):
        outcome.update(progress=True, success=True)
    if context.get("phase1_routes"):
        if last.skill_id != "gathering" or outcome["success"]:
            memory.gather_empty_chops = 0
            memory.gather_relocate = 0
        elif action == "chop":
            memory.gather_empty_chops += 1
    if context.get("phase1_routes") and last.skill_id == "hunting":
        if any(rose(state, before, item) for item in MEAT_ITEMS):
            outcome.update(progress=True, success=True)
    if context.get("phase1_routes") and action in ("place_furnace", "place_torch"):
        placed = context.get("placement_consumed")
        if placed is not None:
            outcome.update(progress=placed, success=placed)
    if context.get("phase1_routes") and action == "smelt_meat" and rose(state, before, "cooked"):
        outcome.update(progress=True, success=True)
    if context.get("phase1_routes") and action in ("equip_pickaxe", "equip_sword"):
        equipped = state.get("hand") == "wooden_" + action[len("equip_"):]
        outcome.update(progress=equipped, success=equipped)
    expected_meat = ANIMAL_MEAT.get(memory.seen_prey)
    if last.skill_id == "hunting" and expected_meat and rose(state, before, expected_meat):
        outcome.update(progress=True, success=True)
    if last.skill_id == "hunting" and state.get("prey") is True and before.get("prey") is not True:
        outcome["progress"] = True
    if last.skill_id in ("navigation", "gathering") and state.get("resource") in ("reachable", "far"):
        if before.get("resource") != state["resource"]:
            outcome["progress"] = True
    if last.skill_id in ("hunting", "navigation", "gathering"):
        target_range = state.get("target_range")
        old_range = before.get("target_range")
        # The POV adapter must establish continuity across adjacent frames.
        if state.get("same_target") is True and target_range is not None and old_range is not None:
            if old_range - target_range >= cfg["move_min"]:
                outcome["progress"] = True

    if last.skill_id == "recovery":
        if last.phase_id == "restore_air" and rose(state, before, "air"):
            outcome["progress"] = True
        if last.phase_id == "leave_water" and state.get("wet") is False:
            outcome.update(progress=True, success=True)
        if last.phase_id == "unstick" and action in MOVEMENT and moved is not None and moved >= cfg["move_min"]:
            outcome.update(progress=True, success=True)
        if last.phase_id == "reorient":
            pitch, old_pitch = state.get("pitch"), before.get("pitch")
            if pitch is not None and old_pitch is not None and abs(pitch) <= cfg["level_pitch"] < abs(old_pitch):
                outcome.update(progress=True, success=True)
            if last.reason == "table_reposition" and action in MOVEMENT and moved is not None:
                if moved >= cfg["move_min"]:
                    outcome.update(progress=True, success=True)

    if last.phase_id == "hold_night" and last.reason == "night_sheltered" and sheltered(memory):
        outcome["progress"] = True
    if last.phase_id == "resume_day" and action in MOVEMENT and moved is not None and moved >= cfg["move_min"]:
        outcome.update(progress=True, success=True)

    if last.phase_id in ("search", "avoid", "site", "retreat") and action in MOVEMENT:
        if moved is not None and moved >= cfg["move_min"]:
            outcome["progress"] = True
    if last.phase_id == "retreat" and state.get("threat") is False:
        if change(state, before, "life") is not None and not fell(state, before, "life"):
            if memory.contact_clear_tick is None:
                memory.contact_clear_tick = memory.tick
            escaped = distance(memory.retreat_start, state.get("pos"))
            if escaped is not None and escaped >= cfg["retreat_distance"]:
                if memory.tick - memory.contact_clear_tick >= cfg["safe_ticks"]:
                    outcome.update(progress=True, success=True)
        else:
            memory.contact_clear_tick = None
    else:
        memory.contact_clear_tick = None

    failed_action = {
        "place_table": "place_table", "seal": "seal_above", "consume": "eat",
        "equip": "equip_meat", "dig": "dig_down",
    }.get(last.phase_id)
    if action == failed_action and action is not None:
        if outcome["progress"] is False:
            memory.retries[last.phase_id] = memory.retries.get(last.phase_id, 0) + 1
        elif outcome["progress"] is True:
            memory.retries.pop(last.phase_id, None)

    if context.get("phase1_routes", {}).get("manager"):
        settle_revised(context, state, memory, moved)
    if outcome["progress"] is True:
        memory.progress_tick = memory.tick
    if state.get("alive") is False:
        outcome.update(success=False, failure=True)


def update_latches(state, memory):
    cfg = CONFIG
    life, food, air = (state.get(key) for key in ("life", "food", "air"))
    if life is not None:
        memory.low_life = life < cfg["life_exit"] if memory.low_life else life <= cfg["life_enter"]
    if food is not None:
        if food <= cfg["food_enter"] and (not cooling(memory, "meal") or food <= cfg["food_urgent"]):
            memory.hungry = True
        elif food >= cfg["food_exit"]:
            memory.hungry = False
    if air is not None and air >= cfg["air_exit"]:
        memory.air_count += 1
    else:
        memory.air_count = 0
    if state.get("wet") is True or (air is not None and air <= cfg["air_enter"]):
        memory.water_alert = True
    elif state.get("wet") is False and memory.air_count >= cfg["air_confirm_boundaries"]:
        memory.water_alert = False
        memory.water_backoff = 0


def air_rule(state, memory):
    if not memory.water_alert:
        return None
    air = state.get("air")
    critical = air is not None and air <= CONFIG["air_critical"]
    if memory.tick < memory.water_backoff and not critical:
        return None
    if air is None:
        return Decision("recovery", "leave_water", "water_evidence_pending")
    if memory.air_count < CONFIG["air_confirm_boundaries"]:
        return Decision("recovery", "restore_air", "air_critical" if critical else "air_recover")
    if state.get("wet") is False:
        return None
    return Decision("recovery", "leave_water", "water_visible" if state.get("wet") is True
                  else "water_evidence_pending")


def threat_rule(context, state, memory):
    cfg = CONFIG
    threat = state.get("threat")
    damage = memory.damage_tick is not None and memory.tick - memory.damage_tick < cfg["safe_ticks"]
    if not (threat is True or damage or (memory.low_life and not sheltered(memory))):
        if (memory.contact_clear_tick is not None and not cooling(memory, "combat")
                and memory.outcome["success"] is not True):
            return Decision("combat", "retreat", "contact_clear_wait")
        memory.retreat_start = None
        memory.contact_clear_tick = None
        return None
    food = state.get("food")
    if threat is not True and not damage and food is not None and food <= cfg["food_urgent"]:
        if count(state, "meat") and (can(context, "eat") or can(context, "equip_meat")):
            return None
    if not cooling(memory, "combat") and threat is True and cfg["enable_hostile_engagement"]:
        if not memory.low_life and not damage and state.get("hand") == "wooden_sword":
            if (state.get("combat_range") is not None and state["combat_range"] <= cfg["strike_range"]
                    and can(context, "attack")):
                return Decision("combat", "engage", "armed_visible_contact")
            return Decision("combat", "assess", "visual_threat_assess")
    if not cooling(memory, "combat"):
        if memory.retreat_start is None:
            memory.retreat_start = state.get("pos")
        return Decision("combat", "retreat", "visual_threat" if threat is True else
                      "recent_damage" if damage else "low_life")
    return None


def shelter_rule(context, state, memory, dusk, day):
    revised = context.get("phase1_routes", {}).get("manager")
    if (sheltered(memory) and (not revised or memory.last.phase_id in ("verify", "hold_night"))) or not (
            dusk or cooling(memory, "combat")):
        return None
    if revised:
        if memory.recovery_goal == "shelter":
            step = recovery_step(memory)
            if step:
                return step
        if cooling(memory, "shelter"):
            return Decision("survival", "hold_night", "shelter_retry_cooldown")
        if memory.shelter_relocate_exhausted:
            # Bounded safe fallback: do not re-enter the same failed site relocation
            # loop once the limited attempts have been used up.
            return Decision("survival", "hold_night", "shelter_retry_cooldown")
        if memory.last and memory.last.skill_id == "shelter":
            phase = memory.last.phase_id
            expired = memory.tick - max(memory.phase_tick, memory.progress_tick) >= revised["shelter_idle_ticks"]
            if ((phase in ("dig", "seal", "site") and expired)
                    or memory.retries.get("seal", 0) >= revised["placement_misses"]
                    or (three_deep(memory, state) and not memory.seal_proxy and not can(context, "seal_above"))):
                memory.rejected_site = memory.shaft or state.get("pos")
                memory.shaft = None
                memory.seal_proxy = False
                memory.shade_count = memory.site_waits = memory.site_move_failures = 0
                memory.site_anchor = None
                memory.retries.pop("seal", None)
                step = start_recovery(memory, "shelter", "shelter_relocate", revised)
                if step is None:
                    memory.shelter_relocate_exhausted = True
                return step or Decision("survival", "hold_night", "shelter_retry_cooldown")
    if cooling(memory, "shelter"):
        return None
    if memory.planned_day != day and dusk:
        memory.planned_day = day
        return Decision("survival", "plan_dusk", "dusk_commit")
    if three_deep(memory, state):
        if memory.seal_proxy:
            if context.get("phase1_routes", {}).get("manager") and not sheltered(memory):
                return Decision("shelter", "seal", "seal_stabilize")
            return Decision("shelter", "verify", "shade_confirm")
        if can(context, "seal_above") and not cooling(memory, "seal"):
            return Decision("shelter", "seal", "shaft_three_deep")
        return Decision("shelter", "site", "seal_unavailable")
    current_depth = depth(memory, state)
    if current_depth is not None and current_depth > CONFIG["depth_max"]:
        memory.rejected_site = memory.shaft
        memory.shaft = None
        return Decision("shelter", "site", "shaft_overshot")
    if current_depth is not None and can(context, "dig_down"):
        return Decision("shelter", "dig", "shaft_continue")
    site_stuck = revised and (
        memory.site_waits >= revised["site_waits"]
        or memory.site_move_failures >= CONFIG["retry_limit"]
    )
    if site_stuck:
        if memory.shelter_relocate_exhausted:
            return Decision("survival", "hold_night", "shelter_retry_cooldown")
        memory.rejected_site = memory.shaft or memory.site_anchor or state.get("pos")
        step = start_recovery(memory, "shelter", "shelter_relocate", revised)
        if step is None:
            memory.shelter_relocate_exhausted = True
            return Decision("survival", "hold_night", "shelter_retry_cooldown")
        return step
    drift = distance(memory.rejected_site, state.get("pos"))
    if (memory.last and memory.last.phase_id == "site" and can(context, "dig_down")
            and not memory.water_alert and state.get("pos") is not None
            and (drift is None or drift > CONFIG["shaft_radius"])
            and (state.get("sky") is True or state.get("safe_site") is True
                 or (context.get("phase1_routes") and state.get("air") is not None
                     and state["air"] >= CONFIG["air_exit"] and not memory.low_life))):
        return Decision("shelter", "dig", "shaft_begin")
    return Decision("shelter", "site", "shelter_site")


def food_rule(context, state, memory, dusk):
    value = state.get("food")
    if value is None or value >= 20 or not count(state, "meat") or cooling(memory, "food"):
        return None
    if dusk and value > CONFIG["food_urgent"]:
        return None
    if not memory.hungry:
        return None
    if can(context, "eat"):
        return Decision("food", "consume", "meal_legal")
    if can(context, "equip_meat"):
        return Decision("food", "equip", "meal_equip")
    return Decision("food", "prepare", "meal_mask_wait")


def hunting_rule(context, state, memory):
    visible = state.get("prey")
    species = state.get("prey_species")
    distance_to_prey = state.get("target_range")
    known = memory.seen_prey
    if state.get("prey_drop") is True and known and species == known:
        return Decision("hunting", "pickup", "visible_drop")
    if visible is True and species in ANIMAL_MEAT:
        memory.seen_prey = species
        if known != species or state.get("same_target") is not True or distance_to_prey is None:
            return Decision("hunting", "track", "prey_seen")
        if (distance_to_prey <= CONFIG["strike_range"] and state.get("prey_aimed") is True
                and CONFIG["enable_hunt_strike"] and species in context.get("hunt_strike_species", ())
                and can(context, "attack")):
            return Decision("hunting", "strike", "prey_in_range")
        return Decision("hunting", "approach", "prey_approach")
    if known:
        return Decision("hunting", "track", "prey_lost" if visible is False else "prey_visibility_unknown")
    return Decision("hunting", "find", "prey_search" if visible is False else "prey_unknown")


def recipe_rule(context, state, memory):
    if context.get("phase1_routes", {}).get("manager"):
        return production_step(context, state, memory)
    need_pick = count(state, "wooden_pickaxe") == 0
    need_sword = count(state, "wooden_sword") == 0
    if not (need_pick or need_sword):
        if context.get("task") == "torch" and not count(state, "torch") and can(context, "craft_torch"):
            return "make_supplies", "craft_torch"
        return None, None

    known_table = memory.table_anchor is not None or state.get("table_near") is True
    carry_table = count(state, "crafting_table") >= 1
    sticks_needed = 2 * need_pick + need_sword
    board_goal = (3 * need_pick + 2 * need_sword + 2 * (count(state, "stick") < sticks_needed)
                  + 4 * (not known_table and not carry_table))
    if state.get("table_near") is True:
        for tool, needed in (("craft_pickaxe", need_pick), ("craft_sword", need_sword)):
            if needed and can(context, tool):
                return "make_tools", tool

    if count(state, "planks") < board_goal:
        if can(context, "craft_planks") and count(state, "log") > CONFIG["reserve_logs"]:
            return "process_materials", "craft_planks"
        return "gather", None
    if count(state, "stick") < sticks_needed and can(context, "craft_stick"):
        return "process_materials", "craft_stick"
    if count(state, "stick") < sticks_needed:
        return "gather", None
    if known_table:
        if state.get("table_near") is not True:
            return "return_table", None
        return "gather", None
    if carry_table:
        return ("place_table", "place_table") if can(context, "place_table") else ("gather", None)
    return ("make_table", "craft_table") if can(context, "craft_table") else ("gather", None)


def production_step(context, state, memory):
    """Choose one feasible production step before reserving resources for later work."""
    table_near = state.get("table_near") is True
    table_known = table_near or memory.table_anchor is not None or state.get("table_offset") is not None
    if can(context, "place_table"):
        return "place_table", "place_table"

    missing = [recipe for recipe in (("pickaxe", 3, 2), ("sword", 2, 1))
               if not count(state, "wooden_" + recipe[0])]
    if not missing:
        return None, None
    if not table_known:
        if can(context, "craft_table"):
            return "make_table", "craft_table"
        if can(context, "craft_planks"):
            return "process_materials", "craft_planks"
        return "gather", None

    if table_near:
        for tool, _, _ in missing:
            macro = "craft_" + tool
            if can(context, macro):
                return "make_tools", macro
    else:
        for _, boards, sticks in missing:
            if count(state, "planks") >= boards and count(state, "stick") >= sticks:
                return "return_table", None

    _, boards, sticks = missing[0]
    short_sticks = count(state, "stick") < sticks
    boards_required = boards + 2 * short_sticks
    if count(state, "planks") < boards_required and can(context, "craft_planks"):
        return "process_materials", "craft_planks"
    if short_sticks and can(context, "craft_stick"):
        return "process_materials", "craft_stick"
    return "gather", None


def recovery_step(memory):
    if not memory.recovery_remaining:
        memory.recovery_goal = memory.recovery_reason = None
        return None
    memory.recovery_remaining -= 1
    return Decision("recovery", "reorient", memory.recovery_reason)


def start_recovery(memory, goal, reason, limits):
    attempts = memory.recovery_attempts.get(goal, 0)
    memory.history.clear()
    memory.stuck_moves = 0
    if attempts >= limits["recovery_attempts"]:
        cool(memory, goal, limits["cooldown_ticks"])
        memory.recovery_attempts.pop(goal, None)
        memory.expected_failures = memory.placement_misses = memory.controller_misses = memory.site_waits = 0
        memory.outcome.update(failure=True, failure_reason=reason + "_exhausted")
        report(memory, reason + "_exhausted")
        return None
    memory.recovery_attempts[goal] = attempts + 1
    memory.recovery_goal, memory.recovery_reason = goal, reason
    memory.recovery_remaining = limits["recovery_macros"]
    report(memory, reason)
    return recovery_step(memory)


def settle_revised(context, state, memory, moved):
    last, before, outcome = memory.last, memory.before, memory.outcome
    action = context.get("last_macro")
    if action is None or context.get("macro_interrupted"):
        memory.history.clear()
        return
    if last.skill_id == "shelter":
        if last.phase_id == "site":
            pos = state.get("pos")
            if memory.site_anchor is None:
                memory.site_anchor = before.get("pos") or pos
            net = distance(memory.site_anchor, pos)
            if action in MOVEMENT:
                # Only an actual horizontal relocation away from the site anchor
                # counts as progress. Executing a move that wiggles or bounces in
                # place (no net horizontal displacement) is a failed attempt.
                if net is not None and net >= CONFIG["shaft_radius"]:
                    memory.site_move_failures = 0
                    memory.site_waits = 0
                    memory.shelter_relocate_exhausted = False
                    memory.site_anchor = pos
                else:
                    memory.site_move_failures += 1
            elif action in ("noop", "sneak"):
                memory.site_waits += 1
            # Turning or looking neither advances nor clears the no-progress history.
        else:
            memory.site_waits = 0
            memory.site_move_failures = 0
            memory.site_anchor = None

    expected = before.get("recipe_opportunity")
    if last.skill_id == "crafting" and expected:
        if memory.expected_macro != expected:
            memory.expected_macro = expected
            memory.expected_failures = memory.placement_misses = memory.controller_misses = 0
        if outcome["progress"] is True and action == expected:
            memory.expected_failures = memory.placement_misses = memory.controller_misses = 0
            memory.recovery_attempts.pop("crafting", None)
        else:
            memory.expected_failures += 1
            if expected == action == "place_table" and outcome["progress"] is False:
                memory.placement_misses += 1
            if expected == action and context.get("macro_source") == "controller":
                memory.controller_misses += 1
            outcome.update(failure=True, failure_reason=(
                "expected_action_not_selected" if action != expected else "expected_action_no_effect"
                if outcome["progress"] is False else "expected_result_unknown"))

    goal = last.skill_id
    tracked = goal in ("gathering", "navigation") or last.phase_id == "return_table"
    if not tracked:
        memory.history.clear()
        return
    if memory.history and memory.history[-1][0] != goal:
        memory.history.clear()
    progress = outcome["progress"] is True and goal != "navigation"
    if goal == "navigation" and action in MOVEMENT and moved is not None and moved >= CONFIG["move_min"]:
        outcome["progress"] = True
        if not memory.history or distance(memory.history[0][2], state.get("pos")) is None:
            memory.recovery_attempts.pop(goal, None)
        elif distance(memory.history[0][2], state.get("pos")) >= 2 * CONFIG["move_min"]:
            memory.recovery_attempts.pop(goal, None)
    if progress:
        memory.history.clear()
        memory.recovery_attempts.pop(goal, None)
    else:
        memory.history.append((goal, action, before.get("pos"), state.get("pos"),
                               memory.tick - context.get("macro_start", memory.phase_tick),
                               before.get("pitch"), state.get("pitch"), before.get("yaw"), state.get("yaw"),
                               change(state, before, "log")))


def stalled_goal(memory, limits):
    history = list(memory.history)
    if not history:
        return None
    goal = history[-1][0]
    chop = [entry for entry in history if entry[1] == "chop"]
    if goal == "gathering" and len(chop) >= limits["chops"]:
        span = history[history.index(chop[0]):]
        moved = distance(span[0][2], span[-1][3])
        if (sum(row[4] for row in chop) >= limits["chop_ticks"]
                and all(row[9] is not None and row[9] <= 0 for row in span)
                and moved is not None and moved < limits["chop_displacement"]):
            return "gather_stalled"
    actions = [entry[1] for entry in history]
    for size in range(1, 5):
        if len(actions) < 2 * size or (size == 1 and len(actions) < limits["single_repeat"]):
            continue
        pattern = actions[-size:]
        if set(pattern) == {"chop"} or actions[-2 * size:-size] != pattern:
            continue
        # Repeated movement only counts when movement itself stalled. Turning in place
        # may never meet a displacement-based test, so compare actions and view history.
        tail = history[-2 * size:]
        moved = distance(tail[0][2], tail[-1][3])
        if any(action in MOVEMENT for action in pattern):
            if moved is None or moved >= limits["chop_displacement"]:
                continue
        camera = {"look_up", "look_down", "look_level"}
        if len(set(pattern)) > 1 and set(pattern) <= camera:
            start_pitch, end_pitch = tail[0][5], tail[-1][6]
            if start_pitch is not None and end_pitch is not None and abs(end_pitch - start_pitch) > 15:
                continue
        return "macro_loop"
    if memory.stuck_moves >= limits["stuck_moves"]:
        return "movement_stalled"
    return None


def phase1_day_rule(context, state, memory, cycle_tick, routes):
    hunt = routes["hunt"]
    continuing = memory.last is not None and memory.last.skill_id == "hunting"
    if continuing and (memory.outcome["success"] or
                       memory.decisions - memory.skill_started_decision > hunt["max_macros"] or
                       memory.tick - memory.skill_tick >= hunt["max_ticks"] or
                       cycle_tick >= hunt["continue_until"]):
        reason = "hunt_inventory_gain" if memory.outcome["success"] else "hunt_timeout"
        if reason == "hunt_timeout":
            memory.outcome.update(failure=True)
        cool(memory, "hunting", hunt["cooldown"])
        report(memory, reason)
        continuing = False
    revised = routes.get("manager")
    cutoff = hunt["continue_until"] if continuing else hunt["start_until"]
    food = state.get("food")
    if (hunt["enabled"] and context["goal_hunting_supported"] and not cooling(memory, "hunting")
            and food is not None and food <= CONFIG["food_enter"] and state.get("meat") == 0
            and cycle_tick < cutoff and state.get("sun") is not None
            and state["sun"] >= CONFIG["sun_day"] and not memory.low_life):
        if revised and can(context, "equip_sword") and not cooling(memory, "crafting"):
            state["recipe_opportunity"] = "equip_sword"
            return Decision("crafting", "make_supplies", "recipe_equip_sword")
        return Decision("hunting", "find", "hunt_continue" if continuing else "hunt_start")

    phase, recipe = recipe_rule(context, state, memory)
    if revised:
        if memory.table_recalled:
            # Do not immediately re-place at the recalled spot. Reposition away from
            # the stale anchor with the bounded recovery sequence, then either carry
            # the table while gathering or re-place at a fresh location afterwards.
            if not cooling(memory, "crafting"):
                step = start_recovery(memory, "crafting", "table_recall", revised)
                return step or Decision("navigation", "avoid", "production_cooldown")
            return Decision("navigation", "avoid", "production_cooldown")
        if memory.recovery_goal and memory.recovery_goal != "shelter":
            # A newly feasible recipe supersedes a wood/navigation recovery.
            if phase not in (None, "gather") and memory.recovery_goal in ("gathering", "navigation"):
                memory.recovery_goal = memory.recovery_reason = None
                memory.recovery_remaining = 0
            else:
                step = recovery_step(memory)
                if step:
                    return step
        if (recipe is not None and recipe != "place_table" and memory.expected_macro == recipe
                and memory.controller_misses >= revised["recipe_attempts"]):
            cool(memory, "crafting", revised["cooldown_ticks"])
            memory.controller_misses = 0
            report(memory, "production_rule_no_effect")
        if (recipe == "place_table" and memory.placement_misses >= revised["placement_misses"]
                and not cooling(memory, "crafting")):
            memory.placement_misses = 0
            step = start_recovery(memory, "crafting", "table_reposition", revised)
            if step:
                return step
        if (memory.last and memory.last.phase_id == "make_tools"
                and memory.outcome["success"] and can(context, "equip_pickaxe")):
            phase, recipe = "make_supplies", "equip_pickaxe"
        elif phase in (None, "gather") and can(context, "equip_pickaxe") and state.get("hand") != "wooden_sword":
            phase, recipe = "make_supplies", "equip_pickaxe"
    if phase not in (None, "gather") and not cooling(memory, "crafting"):
        state["recipe_opportunity"] = recipe
        if revised and phase == "return_table" and memory.last and memory.last.phase_id == "return_table":
            if stalled_goal(memory, revised) or memory.tick - memory.phase_tick >= revised["table_return_ticks"]:
                step = start_recovery(memory, "crafting", "table_reposition", revised)
                return step or Decision("navigation", "avoid", "production_cooldown")
        return Decision("crafting", phase, "recipe_" + recipe if recipe else "table_return")

    if phase is None and not cooling(memory, "crafting"):
        options = []
        if routes["resources"]["furnace"] and count(state, "raw_meat"):
            if not state.get("furnace_known"):
                options.append("place_furnace")
                if not count(state, "furnace"):
                    options.append("craft_furnace")
            options.append("smelt_meat")
        if routes["resources"]["coal_torch"]:
            if not count(state, "torch") and not state.get("torch_placed"):
                options.append("craft_torch")
            if not state.get("torch_placed"):
                options.append("place_torch")
        if state.get("hand") not in ("wooden_pickaxe", "wooden_sword"):
            options.append("equip_pickaxe")
        for macro in options:
            if can(context, macro):
                state["recipe_opportunity"] = macro
                return Decision("crafting", "make_supplies", "recipe_" + macro)

    if revised:
        goal = "gathering" if phase == "gather" and not cooling(memory, "gathering") else "navigation"
        if not cooling(memory, goal):
            trigger = stalled_goal(memory, revised) if memory.history and memory.history[-1][0] == goal else None
            if trigger:
                step = start_recovery(memory, goal, trigger, revised)
                if step:
                    return step
        if goal == "gathering" and not cooling(memory, goal):
            # Chopping next to a valid table risks breaking it. Move away before
            # gathering wood, so the BC never swings at the placed crafting table.
            if state.get("table_near") is True and not cooling(memory, "crafting"):
                step = start_recovery(memory, "crafting", "table_clear", revised)
                return step or Decision("navigation", "avoid", "production_cooldown")
            return Decision("gathering", "locate", "wood_needed")
        if cooling(memory, "navigation"):
            return Decision("navigation", "avoid", "navigation_cooldown")
        return Decision("navigation", "search", "day_explore")

    if phase == "gather" and not cooling(memory, "gathering"):
        gather = routes["gather"]
        active = memory.last is not None and memory.last.skill_id == "gathering"
        if not active or memory.outcome["success"]:
            memory.gather_anchor = state.get("pos")
            if active:
                memory.skill_started_decision = memory.decisions
        attempts = memory.decisions - memory.skill_started_decision if active else 0
        if attempts >= gather["max_macros"]:
            cool(memory, "gathering", CONFIG["retry_cooldown"])
            memory.outcome["failure"] = True
            report(memory, "gather_timeout")
            return Decision("navigation", "avoid", "gather_reposition")
        if memory.gather_relocate:
            memory.gather_relocate -= 1
            return Decision("gathering", "locate", "gather_relocate")
        stalled = False
        if attempts and attempts % gather["move_window"] == 0:
            moved = distance(memory.gather_anchor, state.get("pos"))
            memory.gather_anchor = state.get("pos")
            stalled = moved is not None and moved < gather["min_displacement"]
        if stalled or memory.gather_empty_chops >= CONFIG["retry_limit"]:
            memory.gather_empty_chops = 0
            memory.gather_relocate = CONFIG["retry_limit"]
            report(memory, "gather_stalled")
            return Decision("gathering", "locate", "gather_stalled")
        return Decision("gathering", "locate", "wood_needed")
    return Decision("navigation", "search", "day_explore")


def day_rule(context, state, memory, cycle_tick):
    if context.get("phase1_routes"):
        return phase1_day_rule(context, state, memory, cycle_tick, context["phase1_routes"])
    cfg = CONFIG
    food = state.get("food")
    completed_hunt = memory.last and memory.last.skill_id == "hunting" and memory.outcome["success"] is True
    if completed_hunt:
        memory.seen_prey = None
    if (cfg["enable_hunt_find"] and context.get("hunt_window_supported") is True
            and food is not None and food <= cfg["food_enter"] and state.get("meat") == 0
            and cycle_tick < cfg["hunt_until"]
            and not cooling(memory, "hunting")):
        return hunting_rule(context, state, memory)
    phase, recipe = recipe_rule(context, state, memory)
    if phase not in (None, "gather") and not cooling(memory, "crafting"):
        state["recipe_opportunity"] = recipe
        return Decision("crafting", phase, "recipe_" + recipe if recipe else "table_return")
    if recipe is not None:
        report(memory, "recipe_deferred")
    if state.get("route_blocked") is True:
        return Decision("navigation", "avoid", "visible_obstacle")
    if phase == "gather" and not cooling(memory, "gathering"):
        if state.get("resource_drop") is True:
            return Decision("gathering", "pickup", "resource_drop")
        if state.get("resource") == "reachable":
            return Decision("gathering", "harvest", "resource_reachable")
        if state.get("resource") == "far":
            memory.seen_resource = True
            return Decision("navigation", "approach", "resource_approach")
        if memory.seen_resource and state.get("resource") == "absent":
            return Decision("navigation", "reacquire", "resource_lost")
        searching_wood = memory.last is not None and memory.last.phase_id in ("search", "locate", "harvest")
        if count(state, "log") or searching_wood:
            return Decision("gathering", "locate", "wood_needed")
    if memory.seen_resource and state.get("resource") == "absent":
        return Decision("navigation", "reacquire", "resource_lost")
    if cooling(memory, "navigation"):
        return Decision("navigation", "avoid", "search_reset_route")
    return Decision("navigation", "search", "day_explore")


def check_expiry(state, memory, phase1=False):
    if memory.last is None:
        return None
    cfg = CONFIG
    skill, phase = memory.last.skill_id, memory.last.phase_id
    if phase1 and skill == "hunting":
        return None
    since_progress = memory.tick - max(memory.phase_tick, memory.progress_tick)
    since_entry = memory.tick - memory.skill_tick
    idle_limit = cfg["timeouts"][skill]
    attempt_limit = cfg["attempt_ticks"][skill]
    retries = memory.retries.get(phase, 0)
    if retries < cfg["retry_limit"] and (not idle_limit or since_progress < idle_limit):
        if not attempt_limit or since_entry < attempt_limit or memory.outcome["success"] is True:
            return None
    if memory.outcome["success"] is True:
        return None
    if skill == "shelter" and sheltered(memory):
        return None

    memory.outcome["failure"] = True
    report(memory, "retry_limit" if retries >= cfg["retry_limit"] else "phase_timeout")
    memory.retries.pop(phase, None)
    if phase in ("restore_air", "leave_water"):
        memory.water_backoff = memory.tick + cfg["retry_cooldown"]
        if state.get("air") is not None and state["air"] <= cfg["air_critical"]:
            # Critical air bypasses backoff. Renew its window and change escape tactic.
            memory.phase_tick = memory.skill_tick = memory.tick
            return Decision("recovery", "leave_water", "air_escape_retry")
        if memory.air_count >= cfg["air_confirm_boundaries"] and state.get("wet") is not True:
            memory.water_alert = False
        return Decision("recovery", "reorient", "water_timeout_unknown")

    if phase == "place_table" and not memory.retries.get("place_table_reposition"):
        memory.retries["place_table_reposition"] = 1
        cool(memory, skill, cfg["retry_cooldown"])
        return Decision("recovery", "reorient", "table_reposition")
    if phase == "seal":
        cool(memory, "seal", cfg["skill_cooldown"])
    if skill == "shelter":
        memory.rejected_site = memory.shaft or state.get("pos")
        memory.shaft = None
        memory.seal_proxy = False
    cool(memory, skill, cfg["skill_cooldown"])
    if skill == "hunting":
        memory.seen_prey = None
    if skill in ("navigation", "gathering"):
        memory.seen_resource = False
    if skill == "recovery":
        memory.stuck_moves = 0
        return None
    return Decision("recovery", "reorient", "bounded_fallback")


def decide(context, memory):
    """Return Decision and independent Memory. Result fields describe the preceding action."""
    tick = context["tick"]
    if type(tick) is not int or tick < 0:
        raise ValueError("tick must be a nonnegative game tick")
    mask = context["obs"]["mask"]
    if len(mask) != 33 or not any(mask):
        raise ValueError("expected a nonempty 33-action mask")
    clock = context["clock"]
    if clock not in ("measured", "accumulated"):
        raise ValueError("clock must be measured or accumulated")
    if memory is None or memory.episode != context["episode"]:
        memory = Memory(context["episode"], clock)
    elif tick > memory.tick and clock == memory.clock:
        memory = deepcopy(memory)
    else:
        raise ValueError("each completed macro needs a later boundary on the same clock")

    state = deepcopy(context["state"])
    state.pop("recipe_opportunity", None)
    first = memory.last is None
    memory.tick = tick
    memory.decisions += 1
    settle(context, state, memory)
    update_latches(state, memory)
    # A real terminal boundary is settled for diagnostics and the caller emits no action there.
    revised = context.get("phase1_routes", {}).get("manager")
    managed = revised and memory.last and (memory.last.skill_id in ("navigation", "gathering", "crafting", "shelter")
                                           or memory.last.phase_id == "reorient")
    fallback = (None if state.get("alive") is False or managed
                else check_expiry(state, memory, bool(context.get("phase1_routes"))))

    cfg = CONFIG
    day, cycle_tick = divmod(tick, cfg["day_ticks"])
    sun = state.get("sun")
    dark = state.get("light") is not None and state["light"] < cfg["light_exposed"]
    early_dark = (cycle_tick >= cfg["dusk"] - cfg["dusk_light_lead"] and sun is not None and sun <= cfg["sun_dusk"]
                  and state.get("sky") is True and dark)
    predawn = cycle_tick >= cfg["dawn"]
    daylight = sun is not None and sun >= cfg["sun_day"]
    dusk = early_dark or (cfg["dusk"] <= cycle_tick or memory.planned_day == day) and not (predawn and daylight)
    night = cfg["night"] <= cycle_tick and dusk
    dawn = memory.night_seen and (predawn and daylight or not dusk and cycle_tick < cfg["dusk"])
    memory.night_seen = memory.night_seen or night

    decision = None
    for rule in cfg["priority"]:
        if rule == "terminal" and state.get("alive") is False:
            decision = Decision("survival", "hold_night", "episode_terminal")
        elif rule == "air":
            if fallback is not None and fallback.reason == "air_escape_retry":
                decision = fallback
            elif fallback is not None and fallback.reason == "water_timeout_unknown":
                # Reorient as the next water-recovery tactic even if other needs are pending.
                decision = fallback
            else:
                decision = air_rule(state, memory)
        elif rule == "threat":
            decision = threat_rule(context, state, memory)
        elif rule == "shelter":
            decision = shelter_rule(context, state, memory, dusk, day)
        elif rule == "food" and (not dusk or sheltered(memory)):
            decision = food_rule(context, state, memory, dusk)
        elif rule == "night" and (dusk or cooling(memory, "combat")):
            reason = "night_sheltered" if sheltered(memory) else "low_exposure_wait"
            decision = Decision("survival", "hold_night", reason)
        elif rule == "dawn" and dawn and memory.resumed_day != day:
            memory.resumed_day = day
            memory.night_seen = False
            memory.seal_proxy = False
            memory.shade_count = 0
            memory.shaft = None
            memory.site_anchor = None
            memory.site_move_failures = 0
            memory.shelter_relocate_exhausted = False
            decision = Decision("survival", "resume_day", "dawn_resumed")
        elif rule == "recovery":
            decision = fallback
            if fallback is None and not revised and not cooling(memory, "recovery"):
                if memory.stuck_moves >= cfg["stuck_moves"]:
                    decision = Decision("recovery", "unstick", "movement_stalled")
                elif memory.last and memory.last.phase_id == "unstick" and memory.outcome["success"] is not True:
                    decision = memory.last
                elif memory.last and memory.last.phase_id == "reorient" and memory.outcome["success"] is not True:
                    if memory.tick - memory.phase_tick < cfg["retry_cooldown"]:
                        decision = memory.last
        elif rule == "day":
            decision = day_rule(context, state, memory, cycle_tick)
        if decision is not None:
            if rule in ("air", "threat", "shelter", "food") and memory.last:
                if memory.last.skill_id in ("navigation", "gathering", "hunting", "crafting"):
                    if decision.skill_id != memory.last.skill_id:
                        memory.suspended = memory.last
            if rule == "day" and memory.suspended is not None:
                # Recompute eligibility from current state and masks, including new damage or inventory.
                memory.suspended = None
            break

    if memory.last and memory.last.skill_id != "crafting":
        if recipe_rule(context, state, memory)[1] is not None and decision.skill_id != "crafting":
            if not cooling(memory, "crafting") and not dusk:
                report(memory, "recipe_opportunity_not_entered")
    if memory.last and memory.last.phase_id == "plan_dusk" and decision.skill_id == "shelter":
        memory.outcome["progress"] = True
    if revised and memory.recovery_goal is not None and decision.skill_id in ("combat", "food"):
        memory.recovery_goal = memory.recovery_reason = None
        memory.recovery_remaining = 0
    if first or (decision.skill_id, decision.phase_id) != (memory.last.skill_id, memory.last.phase_id):
        memory.phase_tick = memory.tick
    if context.get("phase1_routes") and memory.last and memory.last.skill_id == "hunting":
        if decision.skill_id != "hunting" and not memory.outcome["success"]:
            cool(memory, "hunting", context["phase1_routes"]["hunt"]["cooldown"])
            report(memory, "hunt_preempted")
    if first or decision.skill_id != memory.last.skill_id:
        memory.skill_started_decision = memory.decisions
        memory.previous_skill = memory.last.skill_id if memory.last else None
        memory.entered_reason = decision.reason
        memory.skill_tick = memory.tick
        memory.progress_tick = memory.tick
    if memory.last and memory.last.phase_id == "place_table" and memory.outcome["progress"] is True:
        memory.retries.pop("place_table_reposition", None)
    memory.last = decision
    memory.before = state
    return decision, memory

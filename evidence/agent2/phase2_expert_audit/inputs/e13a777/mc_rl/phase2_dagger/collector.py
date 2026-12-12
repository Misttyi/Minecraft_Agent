"""Targeted DAgger collector: one student/teacher query on the same pre-state.

DaggerCollector wraps the frozen CBC1.1 + M1.2 recording runtime and overrides
only __call__ so the correction hook runs after the frozen route has chosen its
macro but *before* the macro is expanded into the action queue.  The student
input (single-frame POV + 67-d vector + course mask) is never augmented with
privileged geometry; the teacher runs in a sidecar with its own memory/tracker.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from time import monotonic

import numpy as np

from mc_rl.agents import TRAIN_REPEAT
from mc_rl.features import pov_array, snapshot, vectorize
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask, expand
from mc_rl.skill_agent import Decision, plain_state, pov_signals
from mc_rl.survival_manager import CONFIG, decide
from mc_rl.phase2_dagger.constants import (
    COLLECTION_BUDGET,
    OPTIONAL_CONDITIONS,
    PRIMARY_CONDITIONS,
)
from mc_rl.phase2_dagger.teacher import TeacherSidecar

STANDARD_FIELDS = ("life_stats", "location_stats", "inventory", "equipped_items")
EYE = 1.62
GATHERING_ACTIONS = frozenset({
    "forward", "forward_jump", "turn_left", "turn_right", "turn_left_big",
    "turn_right_big", "look_up", "look_down", "look_level", "chop",
})


def _wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _target_angles(state, point):
    # point is already relative to the player (as produced by privileged.extract).
    dx, dy, dz = point
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = math.hypot(dx, dz)
    pitch = math.degrees(math.atan2(EYE - dy, max(horiz, 1e-3)))
    return yaw, pitch, horiz


def _nearest_log(state, priv):
    if not priv:
        return None
    points = priv.get("logs") or []
    # extract() returns log positions relative to the player's feet; the teacher's
    # chop_toward uses the same -0.5..3.6 relative-height filter.
    reachable = [p for p in points if -0.5 <= p[1] <= 3.6]
    if not reachable:
        return None
    return min(reachable, key=lambda p: math.hypot(p[0], p[2])
               + 0.6 * abs(p[1] - 1.0))


class DaggerCollector:
    """Collector runtime built directly on the frozen CBC1.1 + M1.2 SkillAgent."""

    def __init__(self, agent, *, teacher_seed=0, max_expert_per_world=None,
                 max_expert_total=None, target_conditions=None, config_sha="00000000"):
        self.agent = agent
        self.teacher = TeacherSidecar(seed=teacher_seed)
        self.max_expert_per_world = (max_expert_per_world
                                     or COLLECTION_BUDGET["max_expert_macros_per_world"])
        self.max_expert_total = (max_expert_total
                                 or COLLECTION_BUDGET["max_expert_macros"])
        self.target_conditions = (
            set(target_conditions) if target_conditions is not None
            else set([*PRIMARY_CONDITIONS, *OPTIONAL_CONDITIONS]))
        self.config_sha = config_sha
        self.seed = 0
        self.episode_id = 0
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.agent.reset()
        self.teacher.reset()
        self.records = []
        self.interventions = []
        self._pending = None
        self._t_prev_macro = None
        self._t_prev_tick = 0
        self._cooldown = 0
        self._expert_episode = 0
        self._expert_total = 0
        self._has_intervened = False
        self._last_intervention_id = None
        self._bc_boundaries = 0
        self._in_scope_boundaries = 0
        self._rejected = Counter()

    @property
    def macros(self):
        return self.agent.macros

    @property
    def boundaries(self):
        return self.agent.boundaries

    @property
    def observations(self):
        return self.agent.observations

    @property
    def decision_limit(self):
        return self.agent.decision_limit

    @decision_limit.setter
    def decision_limit(self, value):
        self.agent.decision_limit = value

    @property
    def _env(self):
        return self.agent._env

    @_env.setter
    def _env(self, value):
        self.agent._env = value

    # ------------------------------------------------------------------ hook
    def __call__(self, observation, env, *, tick=None, terminal=False):
        agent = self.agent
        if env is not agent._env:
            agent.reset()
            agent._env = env
        if agent._ended:
            return None
        if (not terminal and agent._env is env
                and len(agent.macros) >= agent.decision_limit):
            return None
        last = len(agent.boundaries) if agent._env is env else 0
        repeat = env.action_repeat
        if repeat not in (1, 8) or agent._repeat not in (None, repeat):
            raise ValueError("expected fixed action_repeat=1 or 8")
        agent._repeat = repeat
        if agent._clock is None:
            agent._clock = "measured" if tick is not None else "accumulated"
        agent._receive_tick(observation, tick)
        basic = snapshot(observation, agent.mem)
        projected = plain_state(observation, basic)
        died = projected["alive"] is False or projected["life"] == 0
        terminal = terminal or died
        if agent.routes is not None:
            air, life = projected["air"], projected["life"]
            danger = (air is not None and air <= CONFIG["air_critical"]) or (
                life is not None and agent._last_life is not None
                and agent._last_life - life >= CONFIG["damage_drop"])
            agent._last_life = life
            if agent.queue and danger and agent._decision.skill_id not in ("recovery", "combat"):
                agent.boundaries[-1]["interrupted"] = "danger_preempted"
                agent.queue.clear()
        if (agent.routes is not None and agent.queue and agent.pending == "dig_down"
                and agent._dig_origin is not None):
            dig_depth = agent._shaft_depth(projected)
            if dig_depth is not None and dig_depth >= CONFIG["depth_min"]:
                agent.boundaries[-1]["interrupted"] = (
                    "dig_overshot" if dig_depth > CONFIG["depth_max"]
                    else "dig_target_reached")
                agent.boundaries[-1]["dig_depth"] = dig_depth
                agent.queue.clear()
        if agent.queue and not terminal:
            return agent._emit_next(observation, env)
        if agent.queue and terminal:
            if agent.routes is None:
                agent.boundaries.append({"tick": agent.mem.ticks, "interrupted": agent.pending})
                agent.queue.clear()
                agent._ended = True
                return None
            agent.boundaries[-1]["interrupted"] = "episode_ended"
            agent.queue.clear()
        agent.mem.observe(basic)
        state = snapshot(observation, agent.mem)
        obs = {"pov": pov_array(observation), "vec": vectorize(state, agent.task_index),
               "mask": action_mask(state)}
        projected = plain_state(observation, state)
        if died:
            projected["alive"] = False
        projected.update(pov_signals(agent.detector, obs["pov"], agent._previous_pov))
        hunt, species = agent.dispatch.hunt_support(agent.mem.ticks)
        phase1_context = {}
        if agent.routes is not None:
            projected.update(furnace_known=agent.mem.furnace_pos is not None,
                             torch_placed=agent._torch_placed)
            phase1_context = {
                "phase1_routes": agent.routes,
                "goal_hunting_supported": bool(
                    agent.dispatch.conditions.get("goal:hunting", {}).get("train_rows"))}
        revised = agent.routes is not None and agent.routes.get("manager")
        if revised and agent.boundaries:
            phase1_context["macro_start"] = agent.boundaries[-1]["tick"]
            phase1_context["macro_source"] = agent.boundaries[-1].get("source")
            phase1_context["macro_interrupted"] = (
                agent.boundaries[-1].get("interrupted") == "danger_preempted")
        # Finalize the previous expert intervention and settle the teacher tracker.
        self._finalize_boundary(observation, state, terminal)
        request, agent.rule_memory = decide({
            "tick": agent.mem.ticks, "clock": agent._clock, "episode": agent._episode,
            "state": projected, "obs": obs, "task": agent.task, "last_macro": agent.pending,
            "dig_origin": agent._dig_origin, "placement_consumed": agent._placed,
            "hunt_window_supported": hunt, "hunt_strike_species": species,
            **phase1_context,
        }, agent.rule_memory)
        if agent.rule_memory.table_recalled:
            agent.mem.table_pos = None
        log = {"tick": agent.mem.ticks, "clock": agent._clock,
               "previous_macro": agent.pending,
               "previous_result": deepcopy(agent.rule_memory.outcome),
               "requested": request}
        if agent.routes is not None:
            keys = ("life", "food", "air", "sky", "pos", "pitch", "yaw", "hand", "log",
                    "planks", "stick", "crafting_table", "wooden_pickaxe", "wooden_sword",
                    "coal", "torch", "cobblestone", "furnace", "cooked", "meat", "dirt")
            log.update(state={key: projected.get(key) for key in keys},
                       evidence={"placement_consumed": agent._placed,
                                 "three_deep": agent.rule_memory.seal_proxy,
                                 "target_range": None, "reported_hit": None},
                       diagnostics=dict(agent.rule_memory.diagnostics), emitted_steps=0)
            if revised:
                log["state"].update({key: projected.get(key) for key in (
                    "sun", "light", "alive", "saturation", "table_near", "table_offset",
                    "raw_meat", "furnace_known", "furnace_near", "torch_placed")})
                log["evidence"].update(table_pos=agent.mem.table_pos,
                                       shaft_origin=agent.rule_memory.shaft,
                                       shade_count=agent.rule_memory.shade_count)
                log["recipe_opportunity"] = agent.rule_memory.before.get("recipe_opportunity")
                log["food_observation"] = {"raw": projected["food"],
                                           "snapshot": basic["food"],
                                           "manager": projected["food"]}
        agent.boundaries.append(log)
        agent._placement_before = agent._dig_origin = agent._placed = None
        if terminal:
            agent._ended = True
            return None
        executed = request
        if request.phase_id in ("plan_dusk", "resume_day"):
            executed = (Decision("shelter", "site", "dispatch_dusk")
                        if request.phase_id == "plan_dusk"
                        else Decision("navigation", "search", "dispatch_dawn"))
        elif request.phase_id == "assess":
            executed = Decision("combat", "retreat", "dispatch_assess")
        if agent.routes is not None:
            if not revised and executed.phase_id in ("retreat", "restore_air") \
                    and request.reason == "air_critical":
                action, source = "forward_jump", "controller"
                log.update(course_mask=obs["mask"].tolist(),
                           effective_mask=obs["mask"].tolist(),
                           fallback_reason="emergency", bc_called=False)
            else:
                action, source = agent._choose_phase1(executed, obs, projected, log)
            if executed != request:
                agent.rule_memory.last = executed
            agent._last_phase1 = log
            agent._decision = executed
            agent._same_macro = (agent._same_macro + 1 if action == agent.pending else 1)
        else:
            if executed == request:
                action, source = agent._choose_macro(executed, obs, projected)
            else:
                action, source = None, "controller_transition"
        log.update(executed=executed, action=action, source=source)
        # -------- DAgger interception: expert may replace the student macro --------
        action, source = self._intercept(observation, obs, projected, state, log,
                                         executed, action, source)
        log.update(action=action, source=source)
        agent.pending = action
        agent.mem.last_macro = action
        agent.mem.decisions += 1
        agent.macros.append(action)
        agent._previous_pov = obs["pov"].copy()
        agent.queue = agent._emit(expand(action, state, TRAIN_REPEAT), repeat)
        if len(agent.boundaries) > last:
            agent.observations.append(dict(
                tick=agent.mem.ticks,
                raw={k: observation[k] for k in STANDARD_FIELDS if k in observation},
                actual_model_input=agent.model_input))
        return agent._emit_next(observation, env)

    # ------------------------------------------------------------ interception
    def _intercept(self, observation, obs, projected, state, log, executed,
                   action, source):
        if source != "bc":
            return action, source
        condition = log.get("actual_condition")
        self._bc_boundaries += 1
        if condition is None or condition not in self.target_conditions:
            return action, source
        self._in_scope_boundaries += 1
        if self._cooldown > 0:
            self._cooldown -= 1
            return action, source
        if (self._expert_episode >= self.max_expert_per_world
                or self._expert_total >= self.max_expert_total):
            return action, source
        tick = int(log["tick"])
        last_macro = self.agent.pending or "noop"
        tstate, priv, expert_name, intent = self.teacher.query(
            observation, tick, last_macro)
        student_idx = MACRO_INDEX.get(action)
        row = self._new_record(observation, log, student_idx, tick)
        row["query"] = dict(method="SupplementTeacher.act", expert_action_name=expert_name,
                            intent=intent)
        row["priv_before"] = _priv_summary(priv)
        ok, reason = self._validate(condition, priv, state, expert_name, intent,
                                    student_idx, row)
        if not ok:
            self._rejected[reason] += 1
            row["eligibility"] = "diagnostic"
            row["rejection_reason"] = reason
            self.records.append(row)
            return action, source
        expert_idx = MACRO_INDEX[expert_name]
        row.update(expert_action=expert_idx, executed_action=expert_idx,
                   executed_source="expert", label_basis=(intent or {}).get("basis"),
                   eligibility="pending", rejection_reason=None)
        nearest_before = _nearest_log(state, priv)
        row["nearest_log_before"] = (list(nearest_before)
                                     if nearest_before is not None else None)
        self._expert_episode += 1
        self._expert_total += 1
        self._cooldown = COLLECTION_BUDGET["intervention_gap_bc_boundaries"]
        self._has_intervened = True
        self._last_intervention_id = row["row_id"]
        self._pending = row
        self.records.append(row)
        return expert_name, "expert"

    def _validate(self, condition, priv, state, expert_name, intent, student_idx, row):
        if expert_name not in MACRO_INDEX:
            return False, "expert_unsupported"
        expert_idx = MACRO_INDEX[expert_name]
        course = np.asarray(row["course_mask"], dtype=bool)
        effective = np.asarray(row["effective_mask"], dtype=bool)
        if not course[expert_idx] or not effective[expert_idx]:
            return False, "mask"
        if student_idx == expert_idx:
            return False, "no_disagreement"
        if priv is None:
            return False, "public_evidence_missing"
        if condition in PRIMARY_CONDITIONS:
            return self._validate_gathering(state, priv, expert_name)
        return False, "expert_unsupported"

    def _validate_gathering(self, state, priv, expert_name):
        if expert_name not in GATHERING_ACTIONS:
            return False, "condition"
        nearest = _nearest_log(state, priv)
        if nearest is None:
            return False, "expert_unsupported"
        yaw, pitch, horiz = _target_angles(state, nearest)
        dyaw = _wrap(yaw - state["yaw"])
        dpitch = pitch - state["pitch"]
        ray = priv.get("ray") or {}
        on_target = (ray.get("hit") == "block"
                     and ray.get("type") in ("log", "leaves")
                     and ray.get("distance", 1e9) <= 4.0)
        if expert_name == "chop":
            return on_target or horiz <= 2.4, "condition"
        if expert_name in ("turn_left", "turn_left_big"):
            return dyaw < -5, "condition"
        if expert_name in ("turn_right", "turn_right_big"):
            return dyaw > 5, "condition"
        if expert_name == "look_up":
            return dpitch > 5, "condition"
        if expert_name == "look_down":
            return dpitch < -5, "condition"
        if expert_name == "look_level":
            return abs(state["pitch"]) > 25, "condition"
        if expert_name in ("forward", "forward_jump"):
            return horiz > 2.4 and abs(dyaw) < 45, "condition"
        return False, "condition"

    # ------------------------------------------------------------- records
    def _new_record(self, observation, log, student_idx, tick):
        course = np.asarray(log.get("course_mask") or [], dtype=bool)
        effective = np.asarray(log.get("effective_mask") or course, dtype=bool)
        pov = pov_array(observation).astype(np.uint8)
        vec = np.asarray(self.agent.model_input["vec"], dtype=np.float32)
        condition = log.get("actual_condition")
        req = log.get("requested")
        executed = log.get("executed")
        pre_sha = hashlib.sha256(pov.tobytes() + vec.tobytes()).hexdigest()
        return dict(
            row_id="{}_{}_{}_{}".format(self.config_sha[:8], self.seed,
                                        self.episode_id, tick),
            world_id=str(self.seed), episode_id=str(self.episode_id), seed=self.seed,
            step=len(self.agent.boundaries) - 1, tick_before=tick, tick_after=None,
            pov_index=len(self.agent.boundaries) - 1, pre_sha256=pre_sha,
            pov=pov, vec=vec, course_mask=course, effective_mask=effective,
            requested_skill=getattr(req, "skill_id", None),
            requested_phase=getattr(req, "phase_id", None),
            executed_skill=getattr(executed, "skill_id", None),
            executed_phase=getattr(executed, "phase_id", None),
            actual_condition=condition, student_action=student_idx,
            expert_action=None, executed_action=None, bc_called=bool(log.get("bc_called")),
            action_source=log.get("source"), executed_source=None,
            rollin=("mixed" if self._has_intervened else "student_only"),
            last_intervention_id=self._last_intervention_id, label_basis=None,
            eligibility="diagnostic", rejection_reason=None,
            state_before=self._state_projection(observation), progress=None,
            success=False, failure_reason=None, terminated=None,
        )

    def _state_projection(self, observation):
        state = snapshot(observation, self.agent.mem)
        keys = ("x", "y", "z", "yaw", "pitch", "log", "planks", "stick",
                "crafting_table", "wooden_pickaxe", "wooden_sword", "life", "air",
                "food", "meat", "stuck", "dist")
        return {k: (None if k not in state else float(state[k])) for k in keys}

    def _finalize_boundary(self, observation, state, terminal):
        prev_macro = self._t_prev_macro
        if prev_macro is not None:
            self.teacher.mem.ticks = int(self.agent.mem.ticks)
            self.teacher.settle_previous(observation, prev_macro,
                                         int(self.agent.mem.ticks) - self._t_prev_tick)
        if self._pending is not None:
            row = self._pending
            self._pending = None
            row["tick_after"] = int(self.agent.mem.ticks)
            row["state_after"] = self._state_projection(observation)
            row["terminated"] = bool(terminal)
            priv = self._priv(observation)
            row["priv_after"] = _priv_summary(priv)
            success, failure = self._verify(row, state, priv)
            row["success"] = success
            row["failure_reason"] = failure
            row["eligibility"] = "eligible" if success else "diagnostic"
            if not success:
                self._rejected[failure or "outcome_unverified"] += 1
            self.interventions.append(row)
        self._t_prev_macro = self.agent.pending
        self._t_prev_tick = int(self.agent.mem.ticks)

    def _verify(self, row, state_after, priv_after):
        if row["actual_condition"] not in PRIMARY_CONDITIONS:
            return False, "optional_skill_not_verifiable"
        name = MACROS[row["executed_action"]]
        before = row["state_before"]
        nearest_before = row.get("nearest_log_before")
        if name == "chop":
            gain = state_after["log"] - before["log"]
            return bool(gain > 0), None if gain > 0 else "outcome_unverified"
        nearest = _nearest_log(state_after, priv_after)
        if nearest is None or nearest_before is None:
            return False, "outcome_unverified"
        yaw_before, pitch_before, _ = _target_angles(state_after, nearest_before)
        yaw_after, pitch_after, _ = _target_angles(state_after, nearest)
        if name in ("turn_left", "turn_left_big", "turn_right", "turn_right_big"):
            dyaw_before = _wrap(yaw_before - before["yaw"])
            dyaw_after = _wrap(yaw_after - state_after["yaw"])
            improved = abs(dyaw_after) < abs(dyaw_before) - 1
            aligned = abs(dyaw_after) < 8
            return improved or aligned, None if (improved or aligned) else "outcome_unverified"
        if name in ("look_up", "look_down", "look_level"):
            dpitch_before = abs(pitch_before - before["pitch"])
            dpitch_after = abs(pitch_after - state_after["pitch"])
            improved = dpitch_after < dpitch_before - 1
            aligned = dpitch_after < 10
            return improved or aligned, None if (improved or aligned) else "outcome_unverified"
        if name in ("forward", "forward_jump"):
            dist_before = math.hypot(nearest_before[0], nearest_before[2])
            dist_after = math.hypot(nearest[0], nearest[2])
            approached = dist_after < dist_before - 0.1
            return approached, None if approached else "outcome_unverified"
        return False, "outcome_unverified"

    def _priv(self, observation):
        from mc_rl.privileged import extract

        return extract(observation)


def _priv_summary(priv):
    if not priv:
        return None
    return dict(logs=[[float(v) for v in p] for p in priv.get("logs", [])],
                ray=priv.get("ray"), n_entities=len(priv.get("entities", []) or []),
                nearest_log=priv.get("nearest_log"))


def _serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(type(value).__name__)


def _dump_jsonl_gz(path, rows, full_arrays=False):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            if full_arrays:
                slim = dict(row)
            else:
                slim = {k: v for k, v in row.items()
                        if k not in ("pov", "vec", "course_mask", "effective_mask")}
            stream.write(json.dumps(slim, default=_serial, allow_nan=False,
                                    separators=(",", ":")) + "\n")


def collect_episode(output, seed, tick_cap, macro_cap, collector, env_kind="minerl",
                    ledger=None, launch_id=None, config_sha="00000000"):
    """Run one privileged collection episode and write per-episode evidence."""
    from mc_rl.phase2_dagger.aggregate import write_json
    from survive_day.eval import AgentEnvView

    collector.seed = seed
    collector.episode_id = seed
    collector.config_sha = config_sha
    collector.reset()
    base = output / ("seed_%s" % seed)
    receipt = dict(seed=seed, status="running", ticks=0, macros=0, wall_seconds=0,
                   expert_macros=0, queries=0, error=None)
    start = monotonic()
    env = None
    tick = 0
    frames, ticks = [], []
    raw = None
    try:
        if env_kind == "mock":
            from mc_rl.mock_env import MockSurviveEnv

            env = MockSurviveEnv(seed=seed, action_repeat=1, privileged=True)
        else:
            from mc_rl.privileged import make_privileged_env

            env = make_privileged_env(seed, action_repeat=1, strip_reward=True,
                                      resolution=(64, 64))
        view = AgentEnvView(env)
        collector._env = view
        raw = env.reset()
        if raw["pov"].shape != (64, 64, 3):
            raise ValueError("unexpected course POV resolution")
        done = False
        while tick < tick_cap and not done:
            before = len(collector.agent.macros)
            if before >= macro_cap and not collector.agent.queue:
                break
            action = collector(raw, view, tick=tick)
            after = len(collector.agent.macros)
            if after > before:
                frames.append(raw["pov"].copy())
                ticks.append(tick)
            if action is None:
                break
            raw, _, done, info = env.step(action)
            tick_after = int(info["survival_steps"])
            if tick_after != tick + 1:
                raise ValueError("repeat=1 must advance exactly one game tick")
            tick = tick_after
        if (not done and collector.agent.boundaries
                and tick > collector.agent.boundaries[-1]["tick"]):
            collector(raw, view, tick=tick, terminal=True)
            frames.append(raw["pov"].copy())
            ticks.append(tick)
        receipt.update(status="completed", ticks=tick,
                       macros=len(collector.agent.macros),
                       wall_seconds=monotonic() - start)
    except Exception as exc:  # noqa: BLE001
        receipt.update(status="failed", error=repr(exc),
                       wall_seconds=monotonic() - start)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                receipt["cleanup_error"] = repr(exc)
    receipt.update(expert_macros=collector._expert_episode,
                   queries=len(collector.records),
                   rejected=dict(collector._rejected),
                   bc_boundaries=collector._bc_boundaries,
                   in_scope_boundaries=collector._in_scope_boundaries)
    _dump_jsonl_gz(base.with_suffix(".queries.jsonl.gz"), collector.records)
    _dump_jsonl_gz(base.with_suffix(".interventions.jsonl.gz"),
                   collector.interventions, full_arrays=True)
    diag_dir = output.parent / "teacher_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_rows = [{k: r.get(k) for k in ("row_id", "tick_before", "tick_after",
                                        "actual_condition", "executed_action",
                                        "success", "priv_before", "priv_after")}
                 for r in collector.interventions]
    _dump_jsonl_gz(diag_dir / (base.name + ".diagnostics.jsonl.gz"), diag_rows,
                   full_arrays=True)
    if raw is not None:
        np.savez_compressed(base.with_suffix(".pov.npz"), ticks=np.asarray(ticks),
                            pov=np.asarray(frames))
    write_json(base.with_suffix(".json"), receipt)
    if ledger is not None and launch_id is not None:
        ledger.settle(launch_id, ticks=receipt["ticks"], macros=receipt["macros"],
                      wall_seconds=receipt["wall_seconds"], error=receipt["error"],
                      status=receipt["status"])
    return receipt

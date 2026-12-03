"""Collect targeted recovery demonstrations in unchanged natural MineRL tasks."""

import argparse
import math
from collections import deque
from pathlib import Path

from mc_rl.expert import target_angles
from scripts import collect_agent2_repair as collector
from scripts.agent2_foraging import ForagingEnv
from scripts.agent2_livestock import make_livestock_factory
from scripts.agent2_recovery import RecoveryExpert
from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/demo/recovery_v4"
EVIDENCE = ROOT / "evidence/agent2/recovery_v4"
SEEDS = tuple(range(2600, 2612))
LESSON_SEEDS = tuple(range(2700, 2712))


class HandoffExpert(RecoveryExpert):
    def reset(self, task):
        super().reset(task)
        self.last_seen = {}
        self.missing_id = None
        self.search_phase = None
        self.bench_attempts = 0

    def hunt(self, state, priv):
        tick = state["ticks"]
        animals = [e for e in priv.get("entities", []) if e.get("id") and e["name"] in ("Pig", "Cow")]
        drops = any(e["name"] in ("beef", "porkchop") for e in priv.get("entities", []))
        for e in animals:
            self.last_seen[e["id"]] = (
                state["x"] + e["dx"],
                state["y"] + e["dy"],
                state["z"] + e["dz"],
                tick,
                e["life"],
            )
        live = {e["id"] for e in animals if e["life"] > 0}
        self.search_phase = None
        if drops or live:
            self.missing_id = None
        elif state["hand"] == "wooden_sword" and self.last_seen:
            candidates = [(k, v) for k, v in self.last_seen.items() if v[4] > 0 and tick - v[3] <= 720]
            if candidates:
                k, (x, y, z, when, _) = max(candidates, key=lambda v: v[1][3])
                self.missing_id = k
                dx, dz = x - state["x"], z - state["z"]
                if math.hypot(dx, dz) > 3.2:
                    self.search_phase = "return_to_sighting"
                    return self.walk_bearing(
                        state, priv, math.degrees(math.atan2(-dx, dz)), math.hypot(dx, dz)
                    )
                self.search_phase = "sweep_last_sighting"
                self.last_seen.pop(k, None)
                self.destination = None
        return super().hunt(state, priv)

    def tools(self, state, priv, mem, tracker):
        if not tracker.events.get("table_placed"):
            if state["crafting_table"]:
                return self.craft_chain(state, tracker=tracker)
            if state["planks"] >= 4:
                return "craft_table"
            if state["log"]:
                return "craft_planks"
            return self.chop_toward(state, priv)
        need_planks = 2 * int(not state["wooden_sword"]) + 3 * int(not state["wooden_pickaxe"])
        need_sticks = int(not state["wooden_sword"]) + 2 * int(not state["wooden_pickaxe"])
        wood_budget = need_planks + 2 * math.ceil(max(0, need_sticks - state["stick"]) / 4)
        if state["planks"] < wood_budget:
            if state["log"]:
                return "craft_planks"
            if mem.table_pos:
                bx, _, bz = mem.table_pos
                logs = [
                    p
                    for p in priv["logs"]
                    if math.hypot(state["x"] + p[0] - bx, state["z"] + p[2] - bz) > 5.6
                    and -1 <= p[1] <= 3.6
                ]
                if logs and state["table_near"]:
                    p = min(logs, key=lambda p: math.hypot(p[0], p[2]))
                    yaw, _, dist = target_angles(*p)
                    return self.walk_bearing(state, priv, yaw, dist)
            return self.chop_toward(state, priv)
        if state["stick"] < need_sticks:
            return "craft_stick"
        if not need_planks:
            return "equip_sword" if state["hand"] != "wooden_sword" else "noop"
        offset = state["table_offset"]
        heading, _, dist = target_angles(*offset)
        if not state["table_near"] or (self.bench_attempts >= 2 and dist > 1.9):
            self.bench_attempts = 0
            return self.walk_bearing(state, priv, heading, dist)
        self.bench_attempts += 1
        return "craft_sword" if not state["wooden_sword"] else "craft_pickaxe"

    def act(self, state, priv, mem, tracker):
        self.mem = mem
        if self.task.name == "tools" and state["air"] >= 290:
            return self.tools(state, priv, mem, tracker)
        if self.task.name in ("hunt", "eat") and state["hand"] != "wooden_sword":
            for e in priv["entities"]:
                if e.get("id") and e["name"] in ("Cow", "Pig"):
                    self.last_seen[e["id"]] = (
                        state["x"] + e["dx"],
                        state["y"] + e["dy"],
                        state["z"] + e["dz"],
                        state["ticks"],
                        e["life"],
                    )
        return super().act(state, priv, mem, tracker)


class RecoveryEnv(ForagingEnv):
    def observation(self, raw):
        obs = super().observation(raw)
        if self.trace:
            self.trace[-1].update(
                table_near=bool(self.state["table_near"]),
                table_pos=self.mem.table_pos,
                lesson_stage=getattr(self.expert, "lesson_stage", None),
                lesson_id=getattr(self.expert, "lesson_id", None),
                search_phase=self.expert.search_phase,
                missing_id=self.expert.missing_id,
                escapes=list(self.expert.recovery_counts),
            )
        return obs


def run(seed, tasks):
    if seed not in SEEDS + LESSON_SEEDS or seed in EVAL_SEEDS:
        raise ValueError("Use a reserved fresh training seed")
    collector.DATA, collector.EVIDENCE = DATA, EVIDENCE
    DATA.mkdir(parents=True, exist_ok=True)
    packet, view = {}, deque(maxlen=64)
    teacher = HandoffExpert
    if seed in LESSON_SEEDS:
        from scripts.agent2_reacquisition import ReacquisitionLesson

        if list(tasks) != ["hunt"]:
            raise ValueError("Loss-of-contact lessons use the hunt task")
        teacher = ReacquisitionLesson
    env = RecoveryEnv(
        make_livestock_factory(packet, view),
        expert=teacher(seed),
        record=True,
        livestock_packet=packet,
        view_buffer=view,
    )
    try:
        for task in tasks:
            collector.collect(env, task, seed)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("tasks", nargs="+", choices=["hunt", "eat", "tools"])
    args = p.parse_args()
    run(args.seed, args.tasks)

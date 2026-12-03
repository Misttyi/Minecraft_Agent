"""A separate live lesson for returning to a herd after actual loss of contact.

Only the subsequent recovery is exported for imitation. The outbound setup
and the complete original episode are retained for diagnosis.
"""

import math

from scripts.agent2_collect_v4 import HandoffExpert


class ReacquisitionLesson(HandoffExpert):
    def reset(self, task):
        super().reset(task)
        self.lesson_id = None
        self.lesson_stage = "find"
        self.last_point = None
        self.outbound = None
        self.absent_since = None
        self.phase_start = 0

    def hunt(self, state, priv):
        if state["hand"] != "wooden_sword" or self.lesson_stage in ("done", "timeout"):
            return super().hunt(state, priv)
        tick = state["ticks"]
        animals = [
            e for e in priv["entities"] if e.get("id") and e["name"] in ("Cow", "Pig") and e["life"] > 0
        ]
        if self.lesson_stage == "find":
            if not animals:
                return super().hunt(state, priv)
            target = min(animals, key=lambda e: math.hypot(e["dx"], e["dz"]))
            self.lesson_id = target["id"]
            self.outbound = math.degrees(math.atan2(target["dx"], -target["dz"]))
            self.phase_start = tick
            self.lesson_stage = "setup_departure"
        target = next((e for e in animals if e["id"] == self.lesson_id), None)
        if target:
            self.last_point = (
                state["x"] + target["dx"],
                state["y"] + target["dy"],
                state["z"] + target["dz"],
            )
        if self.lesson_stage == "setup_departure":
            if tick - self.phase_start > 920:
                self.lesson_stage = "timeout"
                return super().hunt(state, priv)
            if target:
                self.absent_since = None
            elif self.absent_since is None:
                self.absent_since = tick
            if self.absent_since is None or tick - self.absent_since < 32:
                if abs(state["pitch"]) > 18:
                    return "look_level"
                return self.walk_bearing(state, priv, self.outbound, 44)
            self.lesson_stage = "return"
            self.phase_start = tick
            self.reset_navigation()
        if target:
            self.lesson_stage = "done"
            self.prey_id = self.lesson_id
            return super().hunt(state, priv)
        if tick - self.phase_start > 640:
            self.lesson_stage = "timeout"
            return super().hunt(state, priv)
        self.missing_id = self.lesson_id
        dx, dz = self.last_point[0] - state["x"], self.last_point[2] - state["z"]
        if math.hypot(dx, dz) > 2.5:
            self.search_phase = "return_to_sighting"
            return self.walk_bearing(state, priv, math.degrees(math.atan2(-dx, dz)), math.hypot(dx, dz))
        self.search_phase = "sweep_last_sighting"
        return self.terrain_search(state, priv, False)

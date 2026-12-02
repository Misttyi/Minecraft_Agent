"""Preserve a productive woodland approach and keep a land search away from ocean."""

import math
import numpy as np

from mc_rl.expert import target_angles
from scripts.agent2_habitat import HabitatExpert


COAST = {0, 10, 16, 24, 25, 26}
LOW_YIELD = COAST | {2, 6, 7, 11, 12, 13, 17, 30, 31, 37, 38, 39, 130}


class InlandExpert(HabitatExpert):
    def reset(self, task):
        super().reset(task)
        self.landmarks = []
        self.seen_ground = {}
        self.seen_trees = {}
        self.wood_check = None
        self.timber_fix_until = 0
        self.trunk = None
        self.failed_trunks = {}
        self.shore_goal = None
        self.animal_motion = {}

    def act(self, state, priv, mem, tracker):
        grid = (priv or {}).get("grid")
        if grid is not None:
            grid = np.asarray(grid).reshape(9, 21, 21)
            biome = priv.get("biome", -1)
            for kind, hx, hy, hz, distance in priv.get("view_hits", []):
                if kind in ("Cow", "Pig"):
                    self.herd[hx, hy, hz] = state["ticks"]
                if kind in ("grass", "log", "log2") and distance >= 6:
                    self.seen_ground[round(hx / 3) * 3, round(hz / 3) * 3] = state["ticks"]
                if kind in ("log", "log2"):
                    self.seen_trees[hx, hy, hz] = state["ticks"]
            if biome not in LOW_YIELD and state["air"] == 300 and grid[3, 10, 10] != 7:
                here = (state["x"], state["z"])
                if not self.landmarks or math.dist(self.landmarks[-1], here) >= 8:
                    self.landmarks.append(here)
                    if len(self.landmarks) > 100:
                        self.landmarks.pop(0)
            if biome in LOW_YIELD and not any(
                e["name"] in ("Cow", "Pig") for e in priv.get("entities", [])
            ):
                cx, cz, cy = (
                    math.floor(state["x"] / 16),
                    math.floor(state["z"] / 16),
                    round(state["y"] / 10),
                )
                for di, dj in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
                    self.covered[cx + di, cz + dj, cy] = state["ticks"]
            # Difference consecutive observed positions of the same animal; do not
            # trust extrapolation once it leaves the sensor window.
            tick = state["ticks"]
            for e in priv.get("entities", []):
                if "id" not in e:
                    continue
                ax, az = state["x"] + e["dx"], state["z"] + e["dz"]
                prev = self.animal_motion.get(e["id"])
                if prev and 0 < tick - prev[2] <= 24:
                    dt = tick - prev[2]
                    e["vx"] = max(-0.32, min(0.32, (ax - prev[0]) / dt))
                    e["vz"] = max(-0.32, min(0.32, (az - prev[1]) / dt))
                self.animal_motion[e["id"]] = ax, az, tick
        return super().act(state, priv, mem, tracker)

    def chop_toward(self, state, priv, kinds=("log",)):
        if kinds != ("log",) or (priv or {}).get("grid") is None:
            return super().chop_toward(state, priv, kinds)
        x, z, tick = state["x"], state["z"], state["ticks"]
        if self.wood_check is None or self.wood_check[3] != state["log"]:
            self.wood_check = x, z, tick, state["log"]
            self.timber_fix_until = 0
            self.trunk = None
        px, pz, then, _ = self.wood_check
        if tick - then >= 128:
            if math.hypot(x - px, z - pz) < 4:
                self.timber_fix_until = tick + 360
            self.wood_check = x, z, tick, state["log"]
        if not priv.get("logs") and self.seen_trees:
            known = [
                p
                for p, when in self.seen_trees.items()
                if tick - when < 480 and 9 < math.hypot(x - p[0], z - p[2]) < 52
            ]
            if known:
                tx, _, tz = min(known, key=lambda p: math.hypot(x - p[0], z - p[2]))
                return self.walk_bearing(
                    state, priv, math.degrees(math.atan2(x - tx, tz - z)), math.hypot(x - tx, z - tz)
                )
        if self.timber_fix_until <= tick:
            return super().chop_toward(state, priv, kinds)
        ray = priv.get("ray")
        if ray and ray["type"] == "log" and ray["distance"] <= 4:
            return super().chop_toward(state, priv, kinds)
        logs = [
            (math.floor(x + dx) + 0.5, math.floor(state["y"] + dy) + 0.5, math.floor(z + dz) + 0.5)
            for dx, dy, dz in priv.get("logs", [])
        ]
        if self.trunk:
            target, until = self.trunk
            if target not in logs or tick >= until:
                self.failed_trunks[target] = tick + 400
                self.trunk = None
        if not self.trunk:
            eligible = [p for p in logs if self.failed_trunks.get(p, 0) <= tick]
            if not eligible:
                return super().chop_toward(state, priv, kinds)
            target = min(
                eligible,
                key=lambda p: math.hypot(p[0] - x, p[2] - z) + 1.5 * abs(p[1] - state["y"] - 1),
            )
            self.trunk = target, tick + 152
            self.reset_navigation()
        tx, ty, tz = self.trunk[0]
        heading, pitch, dist = target_angles(tx - x, ty - state["y"], tz - z)
        if dist <= 3.1 and abs(ty - state["y"] - 1.62) <= 3:
            turn = self._turn_towards(state, heading) or self._pitch_towards(state, pitch)
            if turn:
                return turn
            if (
                ray
                and ray["hit"] == "block"
                and ray["type"] in ("air", "leaves", "dirt", "sand")
                and ray["distance"] < math.hypot(dist, ty - state["y"] - 1.62)
            ):
                return "chop"
        return self.walk_bearing(state, priv, heading, dist)

    def coast_bearing(self, state, priv):
        x, z, tick = state["x"], state["z"], state["ticks"]
        if self.shore_goal:
            gx, gz, end = self.shore_goal
            if tick < end and math.hypot(x - gx, z - gz) > 3:
                return math.degrees(math.atan2(x - gx, gz - z))
        # Walk away from the beach towards a point known to be inland.
        options = [p for p in self.landmarks if math.dist(p, (x, z)) > 7]
        if not options:
            options = [
                p
                for p, when in self.seen_ground.items()
                if tick - when < 480 and 6 < math.dist(p, (x, z)) < 60
            ]
        if options:
            ax, az = min(options, key=lambda p: abs(math.dist(p, (x, z)) - 30))
            bearing = math.degrees(math.atan2(x - ax, az - z))
        else:
            # Trees and land animals actually observed along a coast locate a bank
            # even if the initial spawn has no previous inland waypoint.
            hints = [(dx, dz) for dx, dy, dz in priv.get("logs", []) if math.hypot(dx, dz) > 2]
            hints.extend(
                (e["dx"], e["dz"])
                for e in priv.get("entities", [])
                if e["name"] in ("Sheep", "Chicken", "Pig", "Cow")
            )
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)

            def score(deg):
                dx, dz = -math.sin(math.radians(deg)), math.cos(math.radians(deg))
                line, _ = self.strip(state, grid, deg, 8)
                support = 0
                for d in (3, 5, 7, 9):
                    i = 10 + math.floor(x + d * dx) - math.floor(x)
                    j = 10 + math.floor(z + d * dz) - math.floor(z)
                    col = grid[:, j, i]
                    support += any(col[h] in (2, 3, 4, 5, 9) and col[h + 1] == 1 for h in range(1, 7))
                landmarks = sum(
                    (hx * dx + hz * dz) / max(1, math.hypot(hx, hz)) for hx, hz in hints
                ) / max(1, len(hints))
                return 1.6 * support + 0.2 * line + 3 * landmarks

            bearing = max(range(0, 360, 30), key=score)
        ang = math.radians(bearing)
        self.shore_goal = x - 44 * math.sin(ang), z + 44 * math.cos(ang), tick + 256
        self.reset_navigation()
        return bearing

    def terrain_search(self, state, priv, timber):
        biome = (priv or {}).get("biome", -1)
        if not timber and (biome in COAST or (biome in LOW_YIELD and self.landmarks)):
            heading = self.coast_bearing(state, priv)
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
            if grid[3, 10, 10] == 7 or state["air"] < 300:
                return self._turn_towards(state, heading) or "forward_jump"
            return self.walk_bearing(state, priv, heading, 40)
        self.shore_goal = None
        return super().terrain_search(state, priv, timber)

    def swim_ashore(self, state, priv):
        animals = [
            e for e in (priv or {}).get("entities", []) if e["name"] in ("Pig", "Cow") and e["dy"] >= 0
        ]
        if animals and state["air"] > 190 and state["hand"] == "wooden_sword":
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
            if all(grid[h, 10, 10] in (1, 7) for h in (4, 5, 6)):
                e = min(animals, key=lambda a: math.hypot(a["dx"], a["dz"]))
                heading = math.degrees(math.atan2(-e["dx"], e["dz"]))
                return self._turn_towards(state, heading) or "forward_jump"
        if (priv or {}).get("biome", -1) in COAST and self.landmarks:
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
            if grid[4, 10, 10] != 7 or all(grid[h, 10, 10] in (1, 7) for h in (5, 6, 7)):
                heading = self.coast_bearing(state, priv)
                return self._turn_towards(state, heading) or "forward_jump"
        return super().swim_ashore(state, priv)

    def hunt(self, state, priv):
        if state["hand"] != "wooden_sword" or not priv:
            return super().hunt(state, priv)
        # Approach the expected position a few ticks ahead of a fleeing target.
        # Geometry/ray and all strikes still use the actual current observation.
        moving = next((e for e in priv["entities"] if e.get("id") and e["id"] == self.prey_id), None)
        if (
            moving
            and not self.carcass
            and not any(e["name"] in ("beef", "porkchop") for e in priv["entities"])
        ):
            dx, dz = moving["dx"], moving["dz"]
            dist = math.hypot(dx, dz)
            vx, vz = moving.get("vx", 0), moving.get("vz", 0)
            ray = priv.get("ray")
            if (
                3.4 < dist < 16
                and abs(moving["dy"]) < 2.4
                and (dx * vx + dz * vz) / dist > 0.10
                and not (ray and ray["hit"] == "entity" and ray["distance"] <= 3.2)
            ):
                heading = math.degrees(math.atan2(-(dx + 5 * vx), dz + 5 * vz))
                return self.walk_bearing(state, priv, heading, max(5, dist))
        return super().hunt(state, priv)
